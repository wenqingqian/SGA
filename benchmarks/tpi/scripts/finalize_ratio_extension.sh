#!/bin/bash
# Wait for the fixed 36-job denominator, then merge, render and independently verify.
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
TPI_MAIN_PIC_DIR="${TPI_MAIN_PIC_DIR:-$TPI_DATA_HOST/main_pic}"
export TPI_HOST TPI_LOCAL_ROOT TPI_DATA_HOST TPI_PROJECT_ROOT TPI_MAIN_PIC_DIR
STATE=$TPI_DATA_HOST/ratio_extension/scheduler
OUT=$TPI_DATA_HOST/ratio_extension/console/finalize.log
mkdir -p "$STATE" "$(dirname "$OUT")"
exec > "$OUT" 2>&1
ready=0
for tick in $(seq 1 720); do
  [ ! -f "$STATE/multi.FAIL" ] || { echo "multi-node campaign failed" >&2; exit 1; }
  grid_count=$(find "$TPI_DATA_HOST/contribution_grid_ratio_extension" -mindepth 3 -maxdepth 3 -name DONE -type f | wc -l)
  aligned_count=$(find "$TPI_DATA_HOST" -maxdepth 2 -type f -path '*/aligned_confirmation_dp*_r1_60_70/DONE' | wc -l)
  if [ "$grid_count" -eq 9 ] && [ "$aligned_count" -eq 27 ] && [ -f "$STATE/multi.DONE" ]; then
    ready=1
    break
  fi
  sleep 30
done
[ "$ready" -eq 1 ] || { echo "formal ratio extension did not complete within the bounded wait" >&2; exit 4; }
if find "$TPI_DATA_HOST" -maxdepth 4 -type f -path '*_r1_60_70/FAIL' | grep -q .; then
  echo "active formal FAIL marker found" >&2
  exit 1
fi
echo "=== ALL 36 FORMAL JOBS PRESENT; SUMMARIZE $(date -u +%FT%TZ) ==="
for scale in dp8 dp16 dp32; do
  python3 -I -B "$TPI_HOST/scripts/summarize_aligned_scale.py" "$scale" --ratio-extension
done
python3 -I -B "$TPI_HOST/scripts/build_contribution_grid_figure.py"
[ -f "$TPI_MAIN_PIC_DIR/direct_total_speedup_scales_plot.py" ] || {
  echo "missing external plot script: $TPI_MAIN_PIC_DIR/direct_total_speedup_scales_plot.py" >&2; exit 64; }
python3 -I -B "$TPI_MAIN_PIC_DIR/direct_total_speedup_scales_plot.py"
python3 -I -B "$TPI_HOST/scripts/verify_ratio_extension.py"

python3 -I - <<'PY'
from pathlib import Path
import hashlib,json,os
k=Path(os.environ['TPI_HOST'])
index=json.loads((k/'data/ratio_extension/pre_update/index.json').read_text())
root=Path(os.environ['TPI_PROJECT_ROOT'])
files=index['mutable_files']
hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
(k/'data/ratio_extension/first_render_hashes.json').write_text(json.dumps(hashes,indent=1)+'\n')
print('FIRST_RENDER_HASHES',len(hashes))
PY
python3 -I -B "$TPI_HOST/scripts/build_contribution_grid_figure.py"
[ -f "$TPI_MAIN_PIC_DIR/direct_total_speedup_scales_plot.py" ] || {
  echo "missing external plot script: $TPI_MAIN_PIC_DIR/direct_total_speedup_scales_plot.py" >&2; exit 64; }
python3 -I -B "$TPI_MAIN_PIC_DIR/direct_total_speedup_scales_plot.py"
python3 -I - <<'PY'
from pathlib import Path
import datetime,hashlib,json,os
k=Path(os.environ['TPI_HOST'])
root=Path(os.environ['TPI_PROJECT_ROOT'])
first=json.loads((k/'data/ratio_extension/first_render_hashes.json').read_text())
second={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in first}
assert first==second,[(name,first[name],second[name]) for name in first if first[name]!=second[name]]
result={'schema':'topk-ratio-extension-render-verification-v1','status':'PASS',
        'deterministic_files':len(first),'sha256':second,
        'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(k/'data/ratio_extension_render_verification.json').write_text(json.dumps(result,indent=1)+'\n')
print('DETERMINISTIC_RENDER_PASS',len(first))
PY
printf 'complete utc=%s\n' "$(date -u +%FT%TZ)" > "$STATE/finalize.DONE"
echo "=== FINALIZE COMPLETE $(date -u +%FT%TZ) ==="
