#!/bin/bash
# Run the preregistered four-arm contribution case without overwriting old evidence.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TPI_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SGA_ROOT="${SGA_ROOT:-$(cd "$TPI_ROOT/../.." && pwd)}"
TPI_LOCAL_ROOT="${TPI_LOCAL_ROOT:-$SGA_ROOT}"
TPI_REMOTE_ROOT="${TPI_REMOTE_ROOT:-$SGA_ROOT}"
TPI_HOST="$TPI_LOCAL_ROOT/benchmarks/tpi"
TPI_WS="$TPI_REMOTE_ROOT/benchmarks/tpi"
TPI_DATA_HOST="${TPI_DATA_ROOT:-$TPI_HOST/data}"
TPI_DATA_WS="${TPI_REMOTE_DATA_ROOT:-$TPI_WS/data}"
TPI_FIXTURE_HOST="${TPI_FIXTURE_ROOT:-$TPI_HOST/fixtures}"
TPI_FIXTURE_WS="${TPI_REMOTE_FIXTURE_ROOT:-$TPI_WS/fixtures}"
TPI_PROJECT_ROOT="${TPI_PROJECT_ROOT:-$(cd "$TPI_LOCAL_ROOT/.." && pwd)}"
TPI_SSH_USER="${TPI_SSH_USER:-root}"
TPI_SSH_PORT="${TPI_SSH_PORT:-22}"
TPI_SSH_KEY="${TPI_SSH_KEY:-}"
SSH="ssh -p ${TPI_SSH_PORT}${TPI_SSH_KEY:+ -i $TPI_SSH_KEY} -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15"
ENV_SETUP="${TPI_ENV_PREFIX:-true}; "
NCCL_EXPORT="${NCCL_SOCKET_IFNAME:+NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME}"
run_local_shell() {
  if [ -n "${TPI_CONTAINER:-}" ]; then
    docker exec "$TPI_CONTAINER" bash -c "$1"
  else
    bash -c "$1"
  fi
}
local_exec() {
  if [ -n "${TPI_CONTAINER:-}" ]; then
    docker exec "$TPI_CONTAINER" "$@"
  else
    "$@"
  fi
}
NODES_CSV="${1:?four-node csv}"
IFS=',' read -ra NODES <<< "$NODES_CSV"
[ "${#NODES[@]}" -eq 4 ] || { echo "exactly four A100 nodes are required" >&2; exit 64; }
[ "$(printf '%s\n' "${NODES[@]}" | sort -u | wc -l)" -eq 4 ] || {
  echo "duplicate nodes are not allowed" >&2; exit 64; }
for node in "${NODES[@]}"; do
  [[ "$node" =~ ^[A-Za-z0-9._-]+$ ]] || {
    echo "bad node address: $node" >&2; exit 64; }
done

for peer in "${NODES[@]}"; do
  peer_host=$($SSH ${TPI_SSH_USER}@"$peer" hostname)
  [ -n "$peer_host" ] || { echo "empty hostname for $peer" >&2; exit 65; }
  for node in "${NODES[@]}"; do
    $SSH ${TPI_SSH_USER}@"$node" "getent ahostsv4 '$peer_host' >/dev/null" || {
      echo "missing IPv4 hostname mapping on $node for $peer_host" >&2; exit 65; }
  done
done

MODEL=llama
RATIOS=0.2
BASE_WS=$TPI_DATA_WS/topk_contribution_dp32_llama_r20
BASE_HOST=$TPI_DATA_HOST/topk_contribution_dp32_llama_r20
export PREREG_WS=$TPI_FIXTURE_WS/topk_contribution_case_preregistration.json
export SGA_ROOT="$TPI_REMOTE_ROOT"
PORT_BASE=${PORT_BASE:-32600}
mkdir -p "$BASE_HOST" "$TPI_DATA_HOST/resource"
if [ -f "$BASE_HOST/summary.json" ]; then
  echo "summary already exists; refusing to overwrite: $BASE_HOST/summary.json" >&2
  exit 65
fi

holders=()
release_holders() {
  local pid node
  for pid in "${holders[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${holders[@]}"; do wait "$pid" 2>/dev/null || true; done
  holders=()
  for node in "${NODES[@]}"; do
    if [ -e "$TPI_PROJECT_ROOT/.locks/resource-$node" ]; then
      echo "resource lock did not release: $node" >&2
      return 1
    fi
  done
}
trap release_holders EXIT

acquire_quiet() {
  local tag=$1 attempt tick node label log passed failed
  for attempt in $(seq 1 30); do
    holders=()
    local logs=()
    for node in "${NODES[@]}"; do
      [ ! -e "$TPI_PROJECT_ROOT/.locks/resource-$node" ] || {
        echo "resource lock already exists: $node" >&2; return 3; }
      label=${node##*.}
      log=$TPI_DATA_HOST/resource/contribution_${tag}_${label}_attempt${attempt}_quiet.log
      : > "$log"
      logs+=("$log")
      CHECK_IB=1 PURPOSE="topk-contribution-$tag" \
        bash "$TPI_HOST/scripts/hold_node_quiet.sh" "$node" "$log" \
        "$TPI_PROJECT_ROOT/.locks/resource-$node" &
      holders+=("$!")
    done
    passed=0
    failed=0
    for tick in $(seq 1 90); do
      passed=0
      failed=0
      for log in "${logs[@]}"; do
        if grep -q -E 'QUIET_FAIL|IB_QUIET_FAIL' "$log"; then failed=1; fi
        if grep -q 'QUIET_PASS' "$log" && grep -q 'IB_QUIET_PASS' "$log"; then
          passed=$((passed+1))
        fi
      done
      [ "$failed" -eq 0 ] || break
      [ "$passed" -eq 4 ] && break
      sleep 10
    done
    if [ "$passed" -eq 4 ] && [ "$failed" -eq 0 ]; then
      echo "=== QUIET PASS $tag attempt=$attempt $(date -u +%FT%TZ) ==="
      return 0
    fi
    echo "=== QUIET WAIT $tag attempt=$attempt passed=$passed failed=$failed ==="
    release_holders
    sleep 120
  done
  echo "quiet gate did not pass within the bounded wait: $tag" >&2
  return 4
}

run_job() {
  local mode=$1 tag=$2 run_id=$3 port=$4 out_ws out_host rc
  out_ws=$BASE_WS/$tag
  out_host=$BASE_HOST/$tag
  if [ -f "$out_host/DONE" ] && [ -f "$out_host/harness_result.json" ]; then
    echo "=== $tag already complete; SKIP ==="
    return 0
  fi
  [ ! -e "$out_host" ] || {
    echo "incomplete output must be preserved and inspected: $out_host" >&2; exit 66; }
  acquire_quiet "$tag"
  echo "=== CONTRIBUTION $tag mode=$mode port=$port $(date -u +%FT%TZ) ==="
  set +e
  MODEL="$MODEL" RATIOS="$RATIOS" RUN_ID="$run_id" PORT="$port" \
    bash "$TPI_HOST/scripts/run_aligned_target.sh" "$NODES_CSV" "$mode" "$out_ws"
  rc=$?
  set -e
  release_holders
  if [ "$rc" -ne 0 ]; then
    echo "contribution job failed: $tag rc=$rc" >&2
    exit "$rc"
  fi
}

SELFTEST_OUT=$BASE_WS/cpu_selftests_$(date -u +%Y%m%dT%H%M%SZ).json
run_local_shell \
  "${ENV_SETUP}\
   CUDA_VISIBLE_DEVICES='' SGA_ROOT='$SGA_ROOT' PYTHONDONTWRITEBYTECODE=1 ALIGNED_SELFTEST_OUT='$SELFTEST_OUT' \
   python3 -I -B $TPI_WS/scripts/selftest_aligned_target.py"

run_job numeric numeric 1 "$PORT_BASE"
run_job perf run1 1 "$((PORT_BASE+10))"
run_job perf run2 2 "$((PORT_BASE+20))"
run_job perf run3 3 "$((PORT_BASE+30))"

python3 -I "$TPI_HOST/scripts/summarize_topk_contribution.py" \
  "$BASE_HOST/run1/harness_result.json" \
  "$BASE_HOST/run2/harness_result.json" \
  "$BASE_HOST/run3/harness_result.json" \
  --out "$BASE_HOST/summary.json"
date -u +%FT%TZ > "$BASE_HOST/DONE"
trap - EXIT
echo "=== CONTRIBUTION CASE COMPLETE $BASE_HOST/summary.json $(date -u +%FT%TZ) ==="
