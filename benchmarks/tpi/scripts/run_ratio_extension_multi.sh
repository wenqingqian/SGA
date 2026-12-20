#!/bin/bash
# Serialize all multi-node timing jobs to keep the shared IB window clean.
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
DP16_NODES="${TPI_DP16_NODES:?two-node csv}"
DP32_NODES="${TPI_DP32_NODES:?four-node csv}"
mkdir -p "$STATE"
on_error() {
  rc=$?
  printf 'rc=%s utc=%s\n' "$rc" "$(date -u +%FT%TZ)" > "$STATE/multi.FAIL"
  exit "$rc"
}
trap on_error ERR
for spec in llama:1 qwen:1 gpt:1 gpt:2 llama:2 qwen:2 qwen:3 gpt:3 llama:3; do
  bash "$JOB" aligned dp16 "$DP16_NODES" "$spec"
done
for model in llama qwen gpt; do
  bash "$JOB" grid dp16 "$DP16_NODES" "$model:1"
done
printf 'dp16 complete utc=%s\n' "$(date -u +%FT%TZ)" > "$STATE/multi_dp16.DONE"

start=$SECONDS
for worker in A B C; do
  while [ ! -f "$STATE/dp8_${worker}.DONE" ]; do
    [ ! -f "$STATE/dp8_${worker}.FAIL" ] || {
      echo "DP8 worker $worker failed; stop before DP32" >&2; exit 1; }
    [ $((SECONDS - start)) -lt 21600 ] || {
      echo "bounded wait for DP8 worker $worker expired" >&2; exit 4; }
    echo "=== WAIT DP8 WORKER $worker BEFORE DP32 ==="
    sleep 30
  done
done

for spec in llama:1 qwen:1 gpt:1 gpt:2 llama:2 qwen:2 qwen:3 gpt:3 llama:3; do
  bash "$JOB" aligned dp32 "$DP32_NODES" "$spec"
done
for model in llama qwen gpt; do
  bash "$JOB" grid dp32 "$DP32_NODES" "$model:1"
done
printf 'all multi-node jobs complete utc=%s\n' "$(date -u +%FT%TZ)" > "$STATE/multi.DONE"
trap - ERR
echo "=== ALL MULTI-NODE RATIO EXTENSION JOBS COMPLETE ==="
