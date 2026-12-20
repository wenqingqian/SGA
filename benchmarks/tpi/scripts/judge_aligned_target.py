#!/usr/bin/env python3
"""Independent two-run judge for the aligned direct-target candidate.

The timing, raw-data, A/A and frozen-target logic is shared with the
SliceOpt judge. Only the probe/preregistration/verdict identities differ.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tpi_paths import FIXTURE_ROOT
import judge_direct_target as _base
from judge_direct_target import *  # noqa: F401,F403 - re-export test interface

_base.PROBE_SCHEMA = "tpi-aligned-target-probe-v1"
_base.VERDICT_SCHEMA = "tpi-aligned-target-verdict-v1"
_base.PREREG_SCHEMA = "tpi-aligned-target-preregistration-v1"
_base.PREREG_PATH = FIXTURE_ROOT / "aligned_target_preregistration.json"

PROBE_SCHEMA = _base.PROBE_SCHEMA
VERDICT_SCHEMA = _base.VERDICT_SCHEMA
PREREG_SCHEMA = _base.PREREG_SCHEMA
PREREG_PATH = _base.PREREG_PATH


def main(argv=None):
    return _base.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
