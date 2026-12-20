#!/bin/bash
# DP8 worker for the incremental ratios. All jobs use one disjoint node.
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
WORKER="${1:?A|B|C}"
JOB=$TPI_HOST/scripts/run_ratio_extension_job.sh
STATE=$TPI_DATA_HOST/ratio_extension/scheduler
mkdir -p "$STATE"
IFS=',' read -ra WORKER_NODES <<< "${TPI_DP8_NODES:?three-node csv for workers A,B,C}"
[ "${#WORKER_NODES[@]}" -eq 3 ] || { echo "TPI_DP8_NODES requires three nodes" >&2; exit 64; }
case "$WORKER" in
  A) NODE=${WORKER_NODES[0]}; SPECS=(llama:1 gpt:2 qwen:3); GRID_MODEL=llama ;;
  B) NODE=${WORKER_NODES[1]}; SPECS=(qwen:1 llama:2 gpt:3); GRID_MODEL=qwen ;;
  C) NODE=${WORKER_NODES[2]}; SPECS=(gpt:1 qwen:2 llama:3); GRID_MODEL=gpt ;;
  *) echo "bad WORKER=$WORKER" >&2; exit 64 ;;
esac
on_error() {
  rc=$?
  printf 'worker=%s rc=%s utc=%s\n' "$WORKER" "$rc" "$(date -u +%FT%TZ)" > "$STATE/dp8_${WORKER}.FAIL"
  exit "$rc"
}
trap on_error ERR
for spec in "${SPECS[@]}"; do
  bash "$JOB" aligned dp8 "$NODE" "$spec"
done
bash "$JOB" grid dp8 "$NODE" "$GRID_MODEL:1"
printf 'worker=%s node=%s utc=%s\n' "$WORKER" "$NODE" "$(date -u +%FT%TZ)" > "$STATE/dp8_${WORKER}.DONE"
trap - ERR
echo "=== DP8 WORKER $WORKER COMPLETE ==="
