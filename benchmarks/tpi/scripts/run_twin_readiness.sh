#!/bin/bash
# Four-node fail-fast NCCL control-plane gate. No candidate timing.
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
NODES_CSV="${1:?nodes csv}"
OUT_WS="${2:?output dir under $TPI_WS}"
PORT="${PORT:-29843}"
SCRIPT_WS=$TPI_WS/scripts/probe_twin_readiness.py
HOST_OUT=${OUT_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
case "$OUT_WS" in "$TPI_WS"/*) ;; *) exit 64 ;; esac
[ ! -e "$HOST_OUT" ] || { echo "refusing to overwrite $HOST_OUT" >&2; exit 64; }
IFS=',' read -ra NODES <<< "$NODES_CSV"
[ "${#NODES[@]}" -eq 4 ] || { echo "readiness gate requires four nodes" >&2; exit 64; }
mkdir -p "$HOST_OUT"
MASTER="${NODES[0]}"
RDZV_HOST="$MASTER"
[ "$MASTER" = local ] && RDZV_HOST="${TPI_RDZV_HOST:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
RDZV="--rdzv_backend=c10d --rdzv_endpoint=$RDZV_HOST:$PORT --rdzv_conf=timeout=120"
CMD="${NCCL_EXPORT} PYTHONUNBUFFERED=1 timeout --signal=TERM 300 torchrun --nnodes=4 --nproc_per_node=8 --node_rank=NODERANK $RDZV $SCRIPT_WS"
launch_remote() {
  $SSH ${TPI_SSH_USER}@"$1" "${ENV_SETUP}mkdir -p $OUT_WS; ${CMD/NODERANK/$2} > $OUT_WS/console_$1.log 2>&1; echo \$? > $OUT_WS/rc_$1"
}
launch_local() {
  run_local_shell "${ENV_SETUP}mkdir -p $OUT_WS && ${CMD/NODERANK/$2} > $OUT_WS/console_local.log 2>&1; echo \$? > $OUT_WS/rc_local"
}
i=0
for node in "${NODES[@]}"; do
  if [ "$node" = local ]; then launch_local "$node" "$i" & else launch_remote "$node" "$i" & fi
  i=$((i+1))
done
wait
sleep 3
failed=0
for node in "${NODES[@]}"; do
  rc=$(cat "$HOST_OUT/rc_$node" 2>/dev/null || echo MISSING)
  echo "$node rc=$rc"
  [ "$rc" = 0 ] || failed=1
done
grep -hF '[twin-readiness] PASS' "$HOST_OUT"/console_*.log || failed=1
[ "$failed" -eq 0 ] || { date -u +%FT%TZ > "$HOST_OUT/FAIL"; exit 1; }
date -u +%FT%TZ > "$HOST_OUT/DONE"
