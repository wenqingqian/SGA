#!/bin/bash
# Hold one node lock and require three sustained quiet samples before sleeping.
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
NODE="${1:?node ip}"
LOG_HOST="${2:?host log path}"
LOCK_HOST="${3:?host lock dir}"
CHECK_IB="${CHECK_IB:-0}"

mkdir -p "$(dirname "$LOG_HOST")" "$(dirname "$LOCK_HOST")"
if ! mkdir "$LOCK_HOST" 2>/dev/null; then
  echo "resource lock already exists: $LOCK_HOST" >&2
  exit 2
fi
printf 'pid=%s\nnode=%s\npurpose=%s\ncreated_utc=%s\n' \
  "$$" "$NODE" "${PURPOSE:-direct-target-smoke}" "$(date -u +%FT%TZ)" > "$LOCK_HOST/owner"
cleanup() {
  rm -f "$LOCK_HOST/owner"
  rmdir "$LOCK_HOST" 2>/dev/null || true
}
trap cleanup EXIT
: > "$LOG_HOST"

node_gpu() {
  if [ "$NODE" = local ]; then
    local_exec nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits
  else
    $SSH ${TPI_SSH_USER}@"$NODE" 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits'
  fi
}

node_processes() {
  if [ "$NODE" = local ]; then
    local_exec pgrep -af '[t]orchrun|[p]robe_(direct|aligned)_target|[t]rain_gpt.py' || true
  else
    $SSH ${TPI_SSH_USER}@"$NODE" "pgrep -af '[t]orchrun|[p]robe_(direct|aligned)_target|[t]rain_gpt.py' || true"
  fi
}

ib_total() {
  if [ "$NODE" = local ]; then
    local_exec python3 "$SCRIPT_DIR/ib_counter_total.py"
  else
    $SSH ${TPI_SSH_USER}@"$NODE" "python3 $TPI_WS/scripts/ib_counter_total.py"
  fi
}

previous_ib=""
for sample in 1 2 3; do
  {
    printf 'sample=%s utc=%s node=%s\n' "$sample" "$(date -u +%FT%TZ)" "$NODE"
    gpu="$(node_gpu)"
    printf '%s\n' "$gpu"
    count="$(printf '%s\n' "$gpu" | awk 'NF {n++} END {print n+0}')"
    bad="$(printf '%s\n' "$gpu" | awk -F',' '{mem=$2+0; util=$3+0; if (mem > 2000 || util > 5) n++} END {print n+0}')"
    processes="$(node_processes)"
    printf 'trainer_processes=%s\n' "${processes:-none}"
    printf 'gpu_count=%s outside_quiet_threshold=%s\n' "$count" "$bad"
    if [ "$count" -ne 8 ] || [ "$bad" -ne 0 ] || [ -n "$processes" ]; then
      echo 'QUIET_FAIL'
      exit 1
    fi
    if [ "$CHECK_IB" = 1 ]; then
      ib="$(ib_total)"
      printf 'ib_data_counter_total=%s\n' "$ib"
      if [ -n "$previous_ib" ]; then
        delta=$((ib - previous_ib))
        printf 'ib_data_counter_delta=%s\n' "$delta"
        if [ "$delta" -ne 0 ]; then
          echo 'IB_QUIET_FAIL'
          exit 1
        fi
      fi
      previous_ib="$ib"
    fi
  } >> "$LOG_HOST"
  [ "$sample" -eq 3 ] || sleep 120
done
printf 'QUIET_PASS samples=3 interval_s=120 utc=%s\n' "$(date -u +%FT%TZ)" >> "$LOG_HOST"
if [ "$CHECK_IB" = 1 ]; then
  printf 'IB_QUIET_PASS samples=3 nonzero_deltas=0\n' >> "$LOG_HOST"
fi
sleep 3600
