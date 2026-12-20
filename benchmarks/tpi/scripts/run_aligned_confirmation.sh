#!/bin/bash
# Execute the frozen 3-model x 5-ratio x 3-run aligned confirmation campaign.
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
RATIOS=0.1,0.2,0.3,0.4,0.5
IFS=',' read -ra NODES <<< "$NODES_CSV"
[ "${#NODES[@]}" -eq 4 ] || { echo "confirmation campaign requires four nodes" >&2; exit 64; }
IPS=("${NODES[@]}")
LABELS=()
for node in "${NODES[@]}"; do LABELS+=("${node##*.}"); done
mkdir -p "$TPI_DATA_HOST/resource"
holders=()

release_holders() {
  local pid
  for pid in "${holders[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${holders[@]}"; do wait "$pid" 2>/dev/null || true; done
  holders=()
  for ip in "${IPS[@]}"; do
    if [ -e "$TPI_PROJECT_ROOT/.locks/resource-$ip" ]; then
      echo "lock did not release: $ip" >&2
      return 1
    fi
  done
}
trap release_holders EXIT

for spec in llama:1 qwen:1 gpt:1 gpt:2 llama:2 qwen:2 qwen:3 gpt:3 llama:3; do
  model=${spec%:*}
  run_id=${spec#*:}
  tag=${model}_run${run_id}
  out=$TPI_DATA_WS/aligned_confirmation_dp32_${tag}
  host_out=$TPI_DATA_HOST/aligned_confirmation_dp32_${tag}
  if [ -f "$host_out/DONE" ] && [ -f "$host_out/harness_result.json" ]; then
    echo "=== CONFIRMATION $tag already complete; SKIP ==="
    continue
  fi
  [ ! -e "$host_out" ] || {
    echo "incomplete output must be preserved/quarantined: $host_out" >&2; exit 2; }
  logs=()
  holders=()
  echo "=== CONFIRMATION $tag quiet start $(date -u +%FT%TZ) ==="
  for index in "${!NODES[@]}"; do
    node=${NODES[$index]}
    ip=${IPS[$index]}
    label=${LABELS[$index]}
    [ ! -e "$TPI_PROJECT_ROOT/.locks/resource-$ip" ] || {
      echo "resource lock already exists: $ip" >&2; exit 3; }
    log=$TPI_DATA_HOST/resource/confirmation_${tag}_${label}_quiet.log
    : > "$log"
    logs+=("$log")
    CHECK_IB=1 PURPOSE="aligned-confirmation-$tag" \
      bash "$TPI_HOST/scripts/hold_node_quiet.sh" "$node" "$log" \
      "$TPI_PROJECT_ROOT/.locks/resource-$ip" &
    holders+=("$!")
  done
  passed=0
  for attempt in $(seq 1 90); do
    passed=0
    for log in "${logs[@]}"; do
      if grep -q -E 'QUIET_FAIL|IB_QUIET_FAIL' "$log"; then
        echo "quiet gate failed: $log" >&2
        exit 4
      fi
      if grep -q 'QUIET_PASS' "$log" && grep -q 'IB_QUIET_PASS' "$log"; then
        passed=$((passed+1))
      fi
    done
    [ "$passed" -eq 4 ] && break
    sleep 10
  done
  [ "$passed" -eq 4 ] || { echo "quiet timeout: $tag" >&2; exit 5; }
  port=$((29900 + run_id * 10))
  case "$model" in llama) port=$((port+1)) ;; qwen) port=$((port+2)) ;; gpt) port=$((port+3)) ;; esac
  echo "=== CONFIRMATION $tag launch port=$port $(date -u +%FT%TZ) ==="
  set +e
  MODEL="$model" RATIOS="$RATIOS" RUN_ID="$run_id" PORT="$port" \
    bash "$TPI_HOST/scripts/run_aligned_target.sh" "$NODES_CSV" perf "$out"
  rc=$?
  set -e
  release_holders
  if [ "$rc" -ne 0 ]; then
    echo "confirmation job failed: $tag rc=$rc" >&2
    exit "$rc"
  fi
  echo "=== CONFIRMATION $tag PASS $(date -u +%FT%TZ) ==="
done
trap - EXIT
echo "=== CONFIRMATION CAMPAIGN ALL 9 JOBS PASS $(date -u +%FT%TZ) ==="
