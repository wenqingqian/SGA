#!/bin/bash
# Smoke, then run the five-node incremental ratio campaign without overwriting old data.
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
JOB=$TPI_HOST/scripts/run_ratio_extension_job.sh
STATE=$TPI_DATA_HOST/ratio_extension/scheduler
CONSOLE=$TPI_DATA_HOST/ratio_extension/console
LOCK=$TPI_PROJECT_ROOT/.locks/ratio-extension-campaign
mkdir -p "$STATE" "$CONSOLE" "$(dirname "$LOCK")"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "ratio extension campaign is already active: $LOCK" >&2
  exit 3
fi
printf 'pid=%s\ncreated_utc=%s\n' "$$" "$(date -u +%FT%TZ)" > "$LOCK/owner"
cleanup() {
  rm -f "$LOCK/owner"
  rmdir "$LOCK" 2>/dev/null || true
}
trap cleanup EXIT
rm -f "$STATE"/{dp8_A,dp8_B,dp8_C,multi,multi_dp16}.{DONE,FAIL} "$STATE/multi.FAIL"

run_smoke() {
  local name=$1; shift
  echo "=== SMOKE START $name $(date -u +%FT%TZ) ==="
  "$@" > "$CONSOLE/smoke_${name}.log" 2>&1
  echo "=== SMOKE PASS $name $(date -u +%FT%TZ) ==="
}

IFS=',' read -ra SMOKE_NODES <<< "${TPI_SMOKE_NODES:?four-node csv for smoke jobs}"
[ "${#SMOKE_NODES[@]}" -eq 4 ] || { echo "TPI_SMOKE_NODES requires four nodes" >&2; exit 64; }
pids=()
run_smoke grid_numeric_dp8 env MODE=numeric bash "$JOB" grid dp8 "${SMOKE_NODES[0]}" llama:1 & pids+=("$!")
run_smoke aligned_numeric_dp8 env MODE=numeric bash "$JOB" aligned dp8 "${SMOKE_NODES[1]}" llama:1 & pids+=("$!")
run_smoke grid_devperf_dp8 env MODE=devperf bash "$JOB" grid dp8 "${SMOKE_NODES[2]}" llama:1 & pids+=("$!")
run_smoke aligned_devperf_dp8 env MODE=devperf bash "$JOB" aligned dp8 "${SMOKE_NODES[3]}" llama:1 & pids+=("$!")
smoke_rc=0
for pid in "${pids[@]}"; do wait "$pid" || smoke_rc=1; done
[ "$smoke_rc" -eq 0 ] || { echo "DP8 smoke failed; formal campaign not launched" >&2; exit 1; }

DP32_SMOKE_NODES="${TPI_SMOKE_NODES}"
run_smoke grid_numeric_dp32 env MODE=numeric bash "$JOB" grid dp32 "$DP32_SMOKE_NODES" llama:1
run_smoke aligned_numeric_dp32 env MODE=numeric bash "$JOB" aligned dp32 "$DP32_SMOKE_NODES" llama:1
echo "=== ALL RATIO EXTENSION SMOKES PASS ==="

pids=()
bash "$TPI_HOST/scripts/run_ratio_extension_multi.sh" > "$CONSOLE/multi.log" 2>&1 & pids+=("$!")
for worker in A B C; do
  bash "$TPI_HOST/scripts/run_ratio_extension_dp8_worker.sh" "$worker" \
    > "$CONSOLE/dp8_${worker}.log" 2>&1 & pids+=("$!")
done
formal_rc=0
for pid in "${pids[@]}"; do wait "$pid" || formal_rc=1; done
[ "$formal_rc" -eq 0 ] || { echo "formal ratio extension campaign failed" >&2; exit 1; }
for marker in "$STATE/dp8_A.DONE" "$STATE/dp8_B.DONE" "$STATE/dp8_C.DONE" "$STATE/multi.DONE"; do
  [ -f "$marker" ] || { echo "missing completion marker: $marker" >&2; exit 1; }
done
echo "=== COMPLETE: 36 FORMAL JOBS / 108 NEW CELL-RUNS $(date -u +%FT%TZ) ==="
