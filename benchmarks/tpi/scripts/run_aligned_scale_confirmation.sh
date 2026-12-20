#!/bin/bash
# Run three independent aligned direct-total jobs per model at dp16 or dp8.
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
SCALE="${1:?dp16|dp8}"
NODES_CSV="${2:?nodes csv}"
case "$SCALE" in
  dp16) EXPECTED_WORLD=16; EXPECTED_NN=2; CHECK_IB=1 ;;
  dp8) EXPECTED_WORLD=8; EXPECTED_NN=1; CHECK_IB=0 ;;
  *) echo "SCALE must be dp16 or dp8" >&2; exit 64 ;;
esac
IFS=',' read -ra NODES <<< "$NODES_CSV"
[ "${#NODES[@]}" -eq "$EXPECTED_NN" ] || { echo "$SCALE requires $EXPECTED_NN nodes" >&2; exit 64; }
export SGA_ROOT="$TPI_REMOTE_ROOT"
export PREREG_WS=$TPI_FIXTURE_WS/aligned_scale_preregistration.json
RATIOS=0.1,0.2,0.3,0.4,0.5
mkdir -p "$TPI_DATA_HOST/resource"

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
      log=$TPI_DATA_HOST/resource/scale_${SCALE}_${tag}_${label}_attempt${attempt}_quiet.log
      mkdir -p "$(dirname "$log")"
      : > "$log"
      logs+=("$log")
      CHECK_IB=$CHECK_IB PURPOSE="aligned-scale-$SCALE-$tag" \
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
        if [ "$CHECK_IB" = 1 ]; then
          if grep -q 'QUIET_PASS' "$log" && grep -q 'IB_QUIET_PASS' "$log"; then
            passed=$((passed+1))
          fi
        elif grep -q 'QUIET_PASS' "$log"; then
          passed=$((passed+1))
        fi
      done
      [ "$failed" -eq 0 ] || break
      [ "$passed" -eq "$EXPECTED_NN" ] && break
      sleep 10
    done
    if [ "$passed" -eq "$EXPECTED_NN" ] && [ "$failed" -eq 0 ]; then
      echo "=== QUIET PASS $SCALE $tag attempt=$attempt $(date -u +%FT%TZ) ==="
      return 0
    fi
    echo "=== QUIET WAIT $SCALE $tag attempt=$attempt passed=$passed/$EXPECTED_NN failed=$failed ==="
    release_holders
    sleep 120
  done
  echo "quiet gate did not pass within the bounded wait: $SCALE $tag" >&2
  return 4
}

for spec in llama:1 qwen:1 gpt:1 gpt:2 llama:2 qwen:2 qwen:3 gpt:3 llama:3; do
  model=${spec%:*}
  run_id=${spec#*:}
  tag=${model}_run${run_id}
  out=$TPI_DATA_WS/aligned_confirmation_${SCALE}_${tag}
  host_out=$TPI_DATA_HOST/aligned_confirmation_${SCALE}_${tag}
  if [ -f "$host_out/DONE" ] && [ -f "$host_out/harness_result.json" ]; then
    python3 -I - "$host_out/harness_result.json" "$model" "$run_id" "$EXPECTED_WORLD" <<'PY'
import json, sys
path, model, run_id, world = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = json.load(open(path))
assert d['schema'] == 'tpi-aligned-contribution-probe-v2'
assert d['status'] == 'PASS' and d['measurement_status'] == 'MEASURED_CUDA_EVENTS'
assert d['model'] == model and d['run_id'] == run_id and d['world'] == world
assert d['warmup'] == 25 and d['iters'] == 120 and not d['smoke']
assert d['ratios'] == [0.1, 0.2, 0.3, 0.4, 0.5]
assert d['numeric_gates']['status'] == 'PASS'
PY
    echo "=== $SCALE $tag already complete and validated; SKIP ==="
    continue
  fi
  [ ! -e "$host_out" ] || {
    echo "incomplete output must be preserved and inspected: $host_out" >&2; exit 66; }
  acquire_quiet "$tag"
  port=$((34000 + EXPECTED_WORLD * 10 + run_id * 10))
  case "$model" in llama) port=$((port+1)) ;; qwen) port=$((port+2)) ;; gpt) port=$((port+3)) ;; esac
  echo "=== SCALE $SCALE $tag launch port=$port $(date -u +%FT%TZ) ==="
  set +e
  MODEL="$model" SCALE="$SCALE" RATIOS="$RATIOS" RUN_ID="$run_id" PORT="$port" \
    bash "$TPI_HOST/scripts/run_aligned_target.sh" "$NODES_CSV" perf "$out"
  rc=$?
  set -e
  release_holders
  if [ "$rc" -ne 0 ]; then
    echo "scale confirmation failed: $SCALE $tag rc=$rc" >&2
    exit "$rc"
  fi
  echo "=== SCALE $SCALE $tag PASS $(date -u +%FT%TZ) ==="
done
trap - EXIT
echo "=== $SCALE ALL 9 JOBS / 45 CELL-RUNS COMPLETE $(date -u +%FT%TZ) ==="
