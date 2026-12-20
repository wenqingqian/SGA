#!/bin/bash
# Launch one model/scale contribution-grid job on explicit A100 node IPs.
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
MODE="${2:?numeric|devperf|perf}"
OUT_WS="${3:?output dir under $TPI_WS}"
MODEL="${MODEL:?llama|qwen|gpt}"
SCALE="${SCALE:?dp8|dp16|dp32}"
RUN_ID="${RUN_ID:-1}"
RATIOS="${RATIOS:-0.1,0.2,0.3,0.4,0.5}"
WARMUP="${WARMUP:-25}"
ITERS="${ITERS:-120}"
PORT="${PORT:-32800}"
SCRIPT_WS=$TPI_WS/scripts/probe_contribution_grid.py
PREREG_WS=${PREREG_WS:-$TPI_FIXTURE_WS/contribution_grid_preregistration.json}
SGA_ROOT_WS=${SGA_ROOT:-$TPI_REMOTE_ROOT}

case "$MODE" in numeric|devperf|perf) ;; *) echo "MODE must be numeric|devperf|perf" >&2; exit 64 ;; esac
case "$MODEL" in llama|qwen|gpt) ;; *) echo "bad MODEL=$MODEL" >&2; exit 64 ;; esac
case "$SCALE" in dp8) EXPECTED_NN=1 ;; dp16) EXPECTED_NN=2 ;; dp32) EXPECTED_NN=4 ;; *) echo "bad SCALE=$SCALE" >&2; exit 64 ;; esac
case "$OUT_WS" in "$TPI_WS"/*) ;; *) echo "output must stay inside $TPI_WS" >&2; exit 64 ;; esac
[[ "$RUN_ID" =~ ^[1-9][0-9]*$ ]] || { echo "bad RUN_ID=$RUN_ID" >&2; exit 64; }
[ "$WARMUP" -ge 20 ] && [ "$ITERS" -ge 50 ] || { echo "warmup>=20 and loop>=50 required" >&2; exit 64; }
IFS=',' read -ra NODES <<< "$NODES_CSV"
NN=${#NODES[@]}
[ "$NN" -eq "$EXPECTED_NN" ] || { echo "$SCALE requires $EXPECTED_NN nodes, got $NN" >&2; exit 64; }
for node in "${NODES[@]}"; do
  [[ "$node" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad node address: $node" >&2; exit 64; }
done

HOST_OUT=${OUT_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
SCRIPT_HOST=${SCRIPT_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
PREREG_HOST=${PREREG_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
SGA_ROOT_HOST=${SGA_ROOT_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
for path in "$SCRIPT_HOST" "$PREREG_HOST" "$TPI_HOST/scripts/alignedopt.py"; do
  [ -f "$path" ] || { echo "missing asset $path" >&2; exit 64; }
done
[ -d "$SGA_ROOT_HOST" ] || { echo "missing frozen SGA tree $SGA_ROOT_HOST" >&2; exit 64; }
if [ -e "$HOST_OUT" ]; then
  echo "refusing to reuse an existing output directory: $HOST_OUT" >&2
  exit 64
fi
mkdir -p "$HOST_OUT"

for peer in "${NODES[@]}"; do
  peer_host=$($SSH ${TPI_SSH_USER}@"$peer" hostname)
  [ -n "$peer_host" ] || { echo "empty hostname for $peer" >&2; exit 65; }
  for node in "${NODES[@]}"; do
    $SSH ${TPI_SSH_USER}@"$node" "getent ahostsv4 '$peer_host' >/dev/null" || {
      echo "missing IPv4 hostname mapping on $node for $peer_host" >&2; exit 65; }
  done
  busy="$($SSH ${TPI_SSH_USER}@"$peer" "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -rn | head -1" 2>/dev/null || echo 99999)"
  [ -z "$busy" ] && busy=99999
  if [ "$busy" -ge 2000 ]; then
    echo "PREFLIGHT FAIL: $peer has ${busy}MiB on busiest GPU" >&2
    exit 3
  fi
done

{
  printf 'NODES=%s\nMODE=%s\nMODEL=%s\nSCALE=%s\nRUN_ID=%s\nRATIOS=%s\nWARMUP=%s\nITERS=%s\nSGA_ROOT=%s\n' \
    "$NODES_CSV" "$MODE" "$MODEL" "$SCALE" "$RUN_ID" "$RATIOS" "$WARMUP" "$ITERS" "$SGA_ROOT_WS"
  printf 'SCRIPT_SHA256=%s\n' "$(sha256sum "$SCRIPT_HOST" | cut -d' ' -f1)"
  printf 'PREREGISTRATION_SHA256=%s\n' "$(sha256sum "$PREREG_HOST" | cut -d' ' -f1)"
} > "$HOST_OUT/as_run_launcher.env"

EXTRA_ARGS="--model $MODEL --scale $SCALE --ratios $RATIOS --run-id $RUN_ID --warmup $WARMUP --iters $ITERS --out $OUT_WS"
if [ "$MODE" = numeric ]; then
  EXTRA_ARGS="$EXTRA_ARGS --numeric-only --smoke"
elif [ "$MODE" = devperf ]; then
  EXTRA_ARGS="$EXTRA_ARGS --smoke"
fi
MASTER="${NODES[0]}"
RDZV="--rdzv_backend=c10d --rdzv_endpoint=$MASTER:$PORT --rdzv_conf=timeout=600"
[ "$NN" -eq 1 ] && RDZV="--standalone"

launch_remote() {
  $SSH ${TPI_SSH_USER}@"$1" "${ENV_SETUP}\
mkdir -p $OUT_WS; rm -f $OUT_WS/rc_$1 $OUT_WS/console_$1.log; \
SGA_ROOT=$SGA_ROOT_WS PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NCCL_EXPORT} torchrun --nnodes=$NN --nproc_per_node=8 --node_rank=$2 \
  $RDZV $SCRIPT_WS $EXTRA_ARGS > $OUT_WS/console_$1.log 2>&1; \
echo \$? > $OUT_WS/rc_$1"
}

echo "=== contribution-grid mode=$MODE model=$MODEL scale=$SCALE nodes=$NODES_CSV port=$PORT $(date +%T) ==="
i=0
for node in "${NODES[@]}"; do
  launch_remote "$node" "$i" &
  i=$((i+1))
done
wait
sleep 5
rcs=""
for node in "${NODES[@]}"; do
  r="$(cat "$HOST_OUT/rc_$node" 2>/dev/null || echo MISSING)"
  rcs="$rcs ${node}=${r}"
done
echo "=== rc:$rcs $(date +%T) ==="
failed=0
for node in "${NODES[@]}"; do
  [ "$(cat "$HOST_OUT/rc_$node" 2>/dev/null || echo 1)" = 0 ] || failed=1
done
if [ "$failed" -ne 0 ] || [ ! -f "$HOST_OUT/harness_result.json" ]; then
  date -u +%FT%TZ > "$HOST_OUT/FAIL"
  exit 1
fi
date -u +%FT%TZ > "$HOST_OUT/DONE"
