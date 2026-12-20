#!/bin/bash
# Run one incremental ratio job through the original grid/aligned launcher.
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
FAMILY="${1:?grid|aligned}"
SCALE="${2:?dp8|dp16|dp32}"
NODES_CSV="${3:?explicit node IPs}"
SPEC="${4:?model:run_id}"
MODE="${MODE:-perf}"
RATIOS="${RATIOS:-0.01,0.6,0.7}"
OUT_SUFFIX="${OUT_SUFFIX:-_r1_60_70}"
PREREG_WS=$TPI_FIXTURE_WS/ratio_extension_preregistration.json
export SGA_ROOT="$TPI_REMOTE_ROOT"
MODEL=${SPEC%:*}
RUN_ID=${SPEC#*:}
case "$FAMILY" in grid|aligned) ;; *) echo "bad FAMILY=$FAMILY" >&2; exit 64 ;; esac
case "$MODE" in numeric|devperf|perf) ;; *) echo "bad MODE=$MODE" >&2; exit 64 ;; esac
case "$MODEL" in llama|qwen|gpt) ;; *) echo "bad MODEL=$MODEL" >&2; exit 64 ;; esac
case "$SCALE" in
  dp8) EXPECTED_NN=1; EXPECTED_WORLD=8; CHECK_IB=0 ;;
  dp16) EXPECTED_NN=2; EXPECTED_WORLD=16; CHECK_IB=1 ;;
  dp32) EXPECTED_NN=4; EXPECTED_WORLD=32; CHECK_IB=1 ;;
  *) echo "bad SCALE=$SCALE" >&2; exit 64 ;;
esac
[[ "$RUN_ID" =~ ^[1-9][0-9]*$ ]] || { echo "bad RUN_ID=$RUN_ID" >&2; exit 64; }
[ "$RATIOS" = 0.01,0.6,0.7 ] || { echo "unexpected incremental ratios: $RATIOS" >&2; exit 64; }
IFS=',' read -ra NODES <<< "$NODES_CSV"
[ "${#NODES[@]}" -eq "$EXPECTED_NN" ] || {
  echo "$SCALE requires $EXPECTED_NN nodes, got ${#NODES[@]}" >&2; exit 64; }
for node in "${NODES[@]}"; do
  [[ "$node" =~ ^[A-Za-z0-9._-]+$ ]] || {
    echo "bad node address: $node" >&2; exit 64; }
done

TAG=${MODE}_${FAMILY}_${SCALE}_${MODEL}_run${RUN_ID}
if [ "$FAMILY" = grid ]; then
  if [ "$MODE" = perf ]; then
    OUT_WS=$TPI_DATA_WS/contribution_grid_ratio_extension/$SCALE/$MODEL
  else
    OUT_WS=$TPI_DATA_WS/contribution_grid_ratio_extension_smoke/${MODE}_${SCALE}_${MODEL}
  fi
else
  if [ "$MODE" = perf ]; then
    OUT_WS=$TPI_DATA_WS/aligned_confirmation_${SCALE}_${MODEL}_run${RUN_ID}${OUT_SUFFIX}
  else
    OUT_WS=$TPI_DATA_WS/aligned_${MODE}_${SCALE}_${MODEL}_r1_60_70
  fi
fi
HOST_OUT=${OUT_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
RESOURCE_HOST=$TPI_DATA_HOST/ratio_extension/resource
mkdir -p "$RESOURCE_HOST"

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

validate_existing() {
  python3 -I - "$HOST_OUT/harness_result.json" "$FAMILY" "$MODEL" "$RUN_ID" \
    "$EXPECTED_WORLD" "$MODE" <<'PY'
import json, sys
path, family, model, run_id, world, mode = sys.argv[1:]
d = json.load(open(path))
expected_schema = ('topk-contribution-grid-v1' if family == 'grid'
                   else 'tpi-aligned-contribution-probe-v2')
assert d['schema'] == expected_schema
assert d['status'] == 'PASS'
assert d['model'] == model and d['run_id'] == int(run_id) and d['world'] == int(world)
assert d['ratios'] == [0.01, 0.6, 0.7]
assert d['warmup'] == 25 and d['iters'] == 120
assert d['numeric_gates']['status'] == 'PASS'
expected_rows = 0 if mode == 'numeric' else (12 if family == 'grid' else 32)
assert len(d['rows']) == expected_rows, (path, len(d['rows']), expected_rows)
if mode == 'perf':
    assert d['measurement_status'] == 'MEASURED_CUDA_EVENTS'
    assert not d['numeric_only'] and not d['smoke']
elif mode == 'numeric':
    assert d['measurement_status'] == 'NOT_MEASURED_NUMERIC_ONLY'
    assert d['numeric_only'] and d['smoke']
else:
    assert d['measurement_status'].startswith('DEVELOPMENT_CUDA_EVENTS')
    assert not d['numeric_only'] and d['smoke']
PY
}

if [ -f "$HOST_OUT/DONE" ] && [ -f "$HOST_OUT/harness_result.json" ]; then
  validate_existing
  echo "=== $TAG already complete and validated; SKIP ==="
  trap - EXIT
  exit 0
fi
[ ! -e "$HOST_OUT" ] || {
  echo "incomplete output must be preserved and inspected: $HOST_OUT" >&2; exit 66; }

acquire_quiet() {
  local attempt tick node label log passed failed
  for attempt in $(seq 1 30); do
    holders=()
    local logs=()
    for node in "${NODES[@]}"; do
      [ ! -e "$TPI_PROJECT_ROOT/.locks/resource-$node" ] || {
        echo "resource lock already exists: $node" >&2; return 3; }
      label=${node##*.}
      log=$RESOURCE_HOST/${TAG}_${label}_attempt${attempt}_quiet.log
      : > "$log"
      logs+=("$log")
      CHECK_IB=$CHECK_IB PURPOSE="$TAG" \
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
      echo "=== QUIET PASS $TAG attempt=$attempt $(date -u +%FT%TZ) ==="
      return 0
    fi
    echo "=== QUIET WAIT $TAG attempt=$attempt passed=$passed/$EXPECTED_NN failed=$failed ==="
    release_holders
    sleep 120
  done
  echo "quiet gate did not pass within the bounded wait: $TAG" >&2
  return 4
}

acquire_quiet
case "$MODEL" in llama) MODEL_OFFSET=1 ;; qwen) MODEL_OFFSET=2 ;; gpt) MODEL_OFFSET=3 ;; esac
if [ "$FAMILY" = grid ]; then PORT_BASE=36000; else PORT_BASE=46000; fi
PORT=$((PORT_BASE + EXPECTED_WORLD * 10 + RUN_ID * 10 + MODEL_OFFSET))
echo "=== LAUNCH $TAG ratios=$RATIOS nodes=$NODES_CSV port=$PORT $(date -u +%FT%TZ) ==="
set +e
if [ "$FAMILY" = grid ]; then
  MODEL="$MODEL" SCALE="$SCALE" RATIOS="$RATIOS" RUN_ID="$RUN_ID" PORT="$PORT" \
    PREREG_WS="$PREREG_WS" \
    bash "$TPI_HOST/scripts/run_contribution_grid.sh" "$NODES_CSV" "$MODE" "$OUT_WS"
else
  MODEL="$MODEL" SCALE="$SCALE" RATIOS="$RATIOS" RUN_ID="$RUN_ID" PORT="$PORT" \
    PREREG_WS="$PREREG_WS" \
    bash "$TPI_HOST/scripts/run_aligned_target.sh" "$NODES_CSV" "$MODE" "$OUT_WS"
fi
rc=$?
set -e
release_holders
if [ "$rc" -ne 0 ]; then
  echo "job failed: $TAG rc=$rc" >&2
  exit "$rc"
fi
validate_existing
echo "=== PASS $TAG $(date -u +%FT%TZ) ==="
trap - EXIT
