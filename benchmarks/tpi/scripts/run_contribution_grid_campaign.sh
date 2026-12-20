#!/bin/bash
# Run the nine-job, 45-cell contribution grid without overwriting prior evidence.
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
NODES_CSV="${1:-${TPI_NODES:-}}"
[ -n "$NODES_CSV" ] || { echo "usage: NODES_CSV or TPI_NODES must name four nodes" >&2; exit 64; }
IFS=',' read -ra ALL_NODES <<< "$NODES_CSV"
[ "${#ALL_NODES[@]}" -eq 4 ] || { echo "campaign requires four nodes" >&2; exit 64; }
export SGA_ROOT="$TPI_REMOTE_ROOT"
OUT_ROOT=$TPI_DATA_WS/contribution_grid
OUT_HOST=$TPI_DATA_HOST/contribution_grid
PORT_BASE=${PORT_BASE:-33000}
mkdir -p "$OUT_HOST/resource"

holders=()
release_holders() {
  local pid node
  for pid in "${holders[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${holders[@]}"; do wait "$pid" 2>/dev/null || true; done
  holders=()
  for node in "${ALL_NODES[@]}"; do
    if [ -e "$TPI_PROJECT_ROOT/.locks/resource-$node" ]; then
      echo "resource lock did not release: $node" >&2
      return 1
    fi
  done
}
trap release_holders EXIT

acquire_quiet() {
  local tag=$1 require_ib=$2; shift 2
  local nodes=("$@") attempt tick node label log passed failed
  for attempt in $(seq 1 30); do
    holders=()
    local logs=()
    for node in "${nodes[@]}"; do
      [ ! -e "$TPI_PROJECT_ROOT/.locks/resource-$node" ] || {
        echo "resource lock already exists: $node" >&2; return 3; }
      label=${node##*.}
      log=$OUT_HOST/resource/${tag}_${label}_attempt${attempt}_quiet.log
      mkdir -p "$(dirname "$log")"
      : > "$log"
      logs+=("$log")
      CHECK_IB=$require_ib PURPOSE="contribution-grid-$tag" \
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
        if [ "$require_ib" = 1 ]; then
          if grep -q 'QUIET_PASS' "$log" && grep -q 'IB_QUIET_PASS' "$log"; then
            passed=$((passed+1))
          fi
        elif grep -q 'QUIET_PASS' "$log"; then
          passed=$((passed+1))
        fi
      done
      [ "$failed" -eq 0 ] || break
      [ "$passed" -eq "${#nodes[@]}" ] && break
      sleep 10
    done
    if [ "$passed" -eq "${#nodes[@]}" ] && [ "$failed" -eq 0 ]; then
      echo "=== QUIET PASS $tag attempt=$attempt $(date -u +%FT%TZ) ==="
      return 0
    fi
    echo "=== QUIET WAIT $tag attempt=$attempt passed=$passed/${#nodes[@]} failed=$failed ==="
    release_holders
    sleep 120
  done
  echo "quiet gate did not pass within the bounded wait: $tag" >&2
  return 4
}

run_job() {
  local mode=$1 scale=$2 model=$3 tag=$4 ratios=$5 port=$6; shift 6
  local nodes=("$@") node_csv out_ws out_host require_ib rc
  node_csv=$(IFS=','; echo "${nodes[*]}")
  out_ws=$OUT_ROOT/$tag
  out_host=$OUT_HOST/$tag
  if [ -f "$out_host/DONE" ] && [ -f "$out_host/harness_result.json" ]; then
    echo "=== $tag already complete; SKIP ==="
    return 0
  fi
  [ ! -e "$out_host" ] || {
    echo "incomplete output must be preserved and inspected: $out_host" >&2; exit 66; }
  require_ib=1
  [ "$scale" = dp8 ] && require_ib=0
  acquire_quiet "$tag" "$require_ib" "${nodes[@]}"
  echo "=== GRID $tag mode=$mode ratios=$ratios port=$port $(date -u +%FT%TZ) ==="
  set +e
  MODEL="$model" SCALE="$scale" RATIOS="$ratios" RUN_ID=1 PORT="$port" \
    bash "$TPI_HOST/scripts/run_contribution_grid.sh" "$node_csv" "$mode" "$out_ws"
  rc=$?
  set -e
  release_holders
  if [ "$rc" -ne 0 ]; then
    echo "grid job failed: $tag rc=$rc" >&2
    exit "$rc"
  fi
}

if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  run_job numeric dp8 llama smoke/numeric_dp8_llama 0.1,0.2,0.3,0.4,0.5 "$PORT_BASE" "${ALL_NODES[0]}"
  run_job devperf dp8 llama smoke/devperf_dp8_llama_r20 0.2 "$((PORT_BASE+1))" "${ALL_NODES[0]}"
fi

port=$((PORT_BASE+10))
for scale in dp8 dp16 dp32; do
  case "$scale" in
    dp8) nodes=("${ALL_NODES[0]}") ;;
    dp16) nodes=("${ALL_NODES[0]}" "${ALL_NODES[1]}") ;;
    dp32) nodes=("${ALL_NODES[@]}") ;;
  esac
  for model in llama qwen gpt; do
    run_job perf "$scale" "$model" "$scale/$model" 0.1,0.2,0.3,0.4,0.5 "$port" "${nodes[@]}"
    port=$((port+1))
  done
done

trap - EXIT
echo "=== CONTRIBUTION GRID ALL 9 JOBS / 45 CELLS COMPLETE $(date -u +%FT%TZ) ==="
