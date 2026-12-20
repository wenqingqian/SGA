"""Shared path configuration for the tpi benchmark scripts."""

import os
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
TPI_ROOT = SCRIPTS_DIR.parent
SGA_ROOT = Path(os.environ.get("SGA_ROOT", str(TPI_ROOT.parents[1]))).resolve()
FIXTURE_ROOT = Path(
    os.environ.get("TPI_FIXTURE_ROOT", str(TPI_ROOT / "fixtures"))).resolve()
DATA_ROOT = Path(
    os.environ.get("TPI_DATA_ROOT", str(TPI_ROOT / "data"))).resolve()
ASSET_ROOT = Path(
    os.environ.get("TPI_ASSET_ROOT", str(TPI_ROOT / "assets"))).resolve()
EVIDENCE_ROOT = Path(
    os.environ.get("TPI_EVIDENCE_ROOT", str(DATA_ROOT))).resolve()
MAIN_PIC_DIR = Path(
    os.environ.get("TPI_MAIN_PIC_DIR", str(DATA_ROOT / "main_pic"))).resolve()

for _path in (str(SGA_ROOT), str(TPI_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def require_dir(path, variable):
    path = Path(path)
    if not path.is_dir():
        raise RuntimeError(f"{variable} does not exist: {path}")
    return path
