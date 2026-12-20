#!/bin/bash
# Recover an interrupted two-node job, then resume the skip-if-done campaign.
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

NODES_CSV="${TPI_RECOVERY_NODES:?two-node csv}"
OUT_NAME="${TPI_RECOVERY_OUT:?output directory name under data}"
IFS=',' read -ra NODES <<< "$NODES_CSV"
[ "${#NODES[@]}" -eq 2 ] || { echo "recovery requires two nodes" >&2; exit 64; }
OUT_HOST="$TPI_DATA_HOST/$OUT_NAME"
OUT_WS="$TPI_DATA_WS/$OUT_NAME"
RECOVERY_LOCK=$TPI_PROJECT_ROOT/.locks/ratio-extension-recovery
mkdir -p "$(dirname "$RECOVERY_LOCK")"
if ! mkdir "$RECOVERY_LOCK" 2>/dev/null; then
  echo "ratio extension recovery already active" >&2
  exit 3
fi
printf 'pid=%s\ncreated_utc=%s\n' "$$" "$(date -u +%FT%TZ)" > "$RECOVERY_LOCK/owner"
cleanup() {
  rm -f "$RECOVERY_LOCK/owner"
  rmdir "$RECOVERY_LOCK" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for tick in $(seq 1 240); do
  ready=1
  for node in "${NODES[@]}"; do
    $SSH ${TPI_SSH_USER}@"$node" "[ -f '$OUT_WS/rc_$node' ] && [ \"\$(cat '$OUT_WS/rc_$node')\" = 0 ] && [ -f '$OUT_WS/harness_result.json' ]" || ready=0
    [ "$ready" -eq 1 ] || break
  done
  [ "$ready" -eq 1 ] && break
  sleep 30
done
[ "$ready" -eq 1 ] || { echo "interrupted job did not complete within the bounded wait" >&2; exit 4; }
python3 -I - "$OUT_HOST/harness_result.json" <<'PYCODE'
import json,sys
p=sys.argv[1]
d=json.load(open(p))
assert d['schema']=='tpi-aligned-contribution-probe-v2'
assert d['status']=='PASS' and d['measurement_status']=='MEASURED_CUDA_EVENTS'
assert d['warmup']==25 and d['iters']==120
assert d['numeric_gates']['status']=='PASS'
assert not d['numeric_only'] and not d['smoke']
print('ORPHANED_RUN_RESULT_VALID',p)
PYCODE
for node in "${NODES[@]}"; do
  $SSH ${TPI_SSH_USER}@"$node" "! pgrep -af '[t]orchrun|[p]robe_aligned_target' >/dev/null" || {
    echo "remote probe still draining: $node" >&2; exit 5; }
done
date -u +%FT%TZ > "$OUT_HOST/DONE"
for node in "${NODES[@]}"; do
  lock=$TPI_PROJECT_ROOT/.locks/resource-$node
  if [ -d "$lock" ]; then
    rm -f "$lock/owner"
    rmdir "$lock"
  fi
done
mkdir -p "$TPI_DATA_HOST/ratio_extension/scheduler" "$TPI_DATA_HOST/ratio_extension/console"
python3 -I - "$TPI_DATA_HOST/ratio_extension/scheduler/${OUT_NAME}_orphan_recovery.json" "$OUT_NAME" <<'PYCODE'
import datetime,json,sys
p, name = sys.argv[1], sys.argv[2]
d={'schema':'ratio-extension-orphan-recovery-v1','status':'PASS',
   'run':name,
   'evidence':['writer-side rc files are zero','formal harness schema validated','remote probe processes drained'],
   'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
open(p,'w').write(json.dumps(d,indent=1)+'\n')
PYCODE
if [ -f "$TPI_DATA_HOST/ratio_extension/console/multi.log" ]; then
  cp -a "$TPI_DATA_HOST/ratio_extension/console/multi.log" \
        "$TPI_DATA_HOST/ratio_extension/console/multi_interrupted_attempt1.log"
fi
if [ -f "$TPI_DATA_HOST/ratio_extension/campaign_console.log" ]; then
  cp -a "$TPI_DATA_HOST/ratio_extension/campaign_console.log" \
        "$TPI_DATA_HOST/ratio_extension/console/campaign_interrupted_attempt1.log"
fi
echo "=== ORPHANED RUN RECOVERED; RESUMING SKIP-IF-DONE CAMPAIGN $(date -u +%FT%TZ) ==="
bash "$TPI_HOST/scripts/run_ratio_extension_campaign.sh" \
  > "$TPI_DATA_HOST/ratio_extension/campaign_console.log" 2>&1
