#!/bin/bash
# Launch the multi-bucket AR probe inside the tpi data root.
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
MODE="${2:?numeric|perf}"
OUT_WS="${3:?output dir under $TPI_WS}"
MODEL="${MODEL:?llama|qwen|gpt}"
RUN_ID="${RUN_ID:-1}"
RATIOS="${RATIOS:-0.2,0.5}"
SMOKE="${SMOKE:-0}"
PORT="${PORT:-29831}"
SCRIPT_WS=$TPI_WS/scripts/probe_multibucket_ar.py
GEOMETRY_WS="${GEOMETRY_WS:-$TPI_FIXTURE_WS/multibucket_geometry.json}"
RUNTIME_ECHO_WS="${RUNTIME_ECHO:-}"
PREREG_WS=$TPI_FIXTURE_WS/multibucket_ar_preregistration.json

case "$MODE" in numeric|perf) ;; *) echo "MODE must be numeric|perf" >&2; exit 64 ;; esac
case "$MODEL" in llama|qwen|gpt) ;; *) echo "bad MODEL=$MODEL" >&2; exit 64 ;; esac
case "$OUT_WS" in "$TPI_WS"/*) ;; *) echo "output must stay inside $TPI_WS" >&2; exit 64 ;; esac
case "$GEOMETRY_WS" in "$TPI_WS"/*) ;; *) echo "geometry must stay inside $TPI_WS" >&2; exit 64 ;; esac
if [ -n "$RUNTIME_ECHO_WS" ]; then
  case "$RUNTIME_ECHO_WS" in "$TPI_WS"/*) ;; *) echo "runtime echo must stay inside $TPI_WS" >&2; exit 64 ;; esac
fi
[[ "$RUN_ID" =~ ^[1-9][0-9]*$ ]] || { echo "bad RUN_ID=$RUN_ID" >&2; exit 64; }

IFS=',' read -ra NODES <<< "$NODES_CSV"
NN=${#NODES[@]}
if [ "$MODE" = perf ]; then
  [ "$NN" -eq 4 ] || { echo "formal perf requires four dp32 nodes" >&2; exit 64; }
  [ -n "$RUNTIME_ECHO_WS" ] || { echo "formal perf requires RUNTIME_ECHO" >&2; exit 64; }
  [ "$SMOKE" = 0 ] || { echo "formal perf cannot use SMOKE=1" >&2; exit 64; }
else
  [ "$NN" -eq 1 ] || { echo "numeric smoke requires one dp8 node" >&2; exit 64; }
  [ -n "$RUNTIME_ECHO_WS" ] || { echo "numeric smoke requires RUNTIME_ECHO" >&2; exit 64; }
  [ "$SMOKE" = 1 ] || { echo "numeric mode requires SMOKE=1" >&2; exit 64; }
  [ "$RATIOS" = 0.2 ] || { echo "numeric smoke is fixed at RATIOS=0.2" >&2; exit 64; }
fi

HOST_OUT=${OUT_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
GEOMETRY_HOST=${GEOMETRY_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
SCRIPT_HOST=${SCRIPT_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
PREREG_HOST=${PREREG_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
for path in "$GEOMETRY_HOST" "$SCRIPT_HOST" "$PREREG_HOST"; do
  [ -f "$path" ] || { echo "missing asset $path" >&2; exit 64; }
done
if [ -n "$RUNTIME_ECHO_WS" ]; then
  RUNTIME_ECHO_HOST=${RUNTIME_ECHO_WS/$TPI_REMOTE_ROOT/$TPI_LOCAL_ROOT}
  [ -f "$RUNTIME_ECHO_HOST" ] || { echo "missing runtime echo $RUNTIME_ECHO_HOST" >&2; exit 64; }
fi

mkdir -p "$HOST_OUT"
rm -f "$HOST_OUT"/{DONE,FAIL,rc,status.json} "$HOST_OUT"/.status.tmp

EXTRA_ARGS="--geometry $GEOMETRY_WS --model $MODEL --ratios $RATIOS --run-id $RUN_ID --iters 40 --warmup 10 --out $OUT_WS"
if [ "$MODE" = numeric ]; then
  EXTRA_ARGS="$EXTRA_ARGS --numeric-only --smoke"
fi
if [ -n "$RUNTIME_ECHO_WS" ]; then
  EXTRA_ARGS="$EXTRA_ARGS --runtime-echo $RUNTIME_ECHO_WS"
else
  EXTRA_ARGS="$EXTRA_ARGS --allow-reconstructed-smoke"
fi

# Instantaneous preflight only. The caller owns locks and sustained quietness.
for n in "${NODES[@]}"; do
  if [ "$n" = local ]; then
    busy="$(local_exec nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1 || echo 99999)"
  else
    busy="$($SSH ${TPI_SSH_USER}@"$n" "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -rn | head -1" 2>/dev/null || echo 99999)"
  fi
  [ -z "$busy" ] && busy=99999
  if [ "$busy" -ge 2000 ]; then
    echo "PREFLIGHT FAIL: $n has ${busy}MiB on busiest GPU" >&2
    exit 3
  fi
done

{
  printf 'NODES=%s\nMODE=%s\nMODEL=%s\nRUN_ID=%s\nRATIOS=%s\nSMOKE=%s\n' \
    "$NODES_CSV" "$MODE" "$MODEL" "$RUN_ID" "$RATIOS" "$SMOKE"
  printf 'SCRIPT_SHA256=%s\n' "$(sha256sum "$SCRIPT_HOST" | cut -d' ' -f1)"
  printf 'GEOMETRY_SHA256=%s\n' "$(sha256sum "$GEOMETRY_HOST" | cut -d' ' -f1)"
  printf 'PREREGISTRATION_SHA256=%s\n' "$(sha256sum "$PREREG_HOST" | cut -d' ' -f1)"
  if [ -n "$RUNTIME_ECHO_WS" ]; then
    printf 'RUNTIME_ECHO_SHA256=%s\n' "$(sha256sum "$RUNTIME_ECHO_HOST" | cut -d' ' -f1)"
  else
    printf 'RUNTIME_ECHO_SHA256=NOT_PROVIDED_DEVELOPMENT_ONLY\n'
  fi
} > "$HOST_OUT/as_run_launcher.env"

MASTER="${NODES[0]}"
RDZV_HOST="$MASTER"
[ "$MASTER" = local ] && RDZV_HOST="${TPI_RDZV_HOST:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
RDZV="--rdzv_backend=c10d --rdzv_endpoint=$RDZV_HOST:$PORT --rdzv_conf=timeout=600"
[ "$NN" -eq 1 ] && RDZV="--standalone"

launch_remote() {
  $SSH ${TPI_SSH_USER}@"$1" "${ENV_SETUP}\
mkdir -p $OUT_WS; rm -f $OUT_WS/rc_$1 $OUT_WS/console_$1.log; \
PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nnodes=$NN --nproc_per_node=8 --node_rank=$2 \
  $RDZV $SCRIPT_WS $EXTRA_ARGS > $OUT_WS/console_$1.log 2>&1; \
echo \$? > $OUT_WS/rc_$1"
}

launch_local() {
  run_local_shell "${ENV_SETUP}\
mkdir -p $OUT_WS && rm -f $OUT_WS/rc_local $OUT_WS/console_local.log && \
PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nnodes=$NN --nproc_per_node=8 --node_rank=$2 \
  $RDZV $SCRIPT_WS $EXTRA_ARGS > $OUT_WS/console_local.log 2>&1; \
echo \$? > $OUT_WS/rc_local"
}

echo "=== multibucket-ar mode=$MODE model=$MODEL nodes=$NODES_CSV port=$PORT $(date +%T) ==="
i=0
for n in "${NODES[@]}"; do
  if [ "$n" = local ]; then launch_local "$n" "$i" & else launch_remote "$n" "$i" & fi
  i=$((i+1))
done
wait
sleep 5
rcs=""
for n in "${NODES[@]}"; do
  key="$n"
  r="$(cat "$HOST_OUT/rc_$key" 2>/dev/null || echo MISSING)"
  rcs="$rcs ${key}=${r}"
done
echo "=== rc:$rcs $(date +%T) ==="
for f in "$HOST_OUT"/rc_*; do
  [ "$(cat "$f" 2>/dev/null || echo 1)" = 0 ] || exit 1
done
