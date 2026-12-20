#!/usr/bin/env python3
"""Run the 21 synthetic judge contracts against the aligned wrapper."""
import contextlib
import io
import json
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from tpi_paths import DATA_ROOT
import selftest_judge_direct_target as base
ORIGINAL_MAKE_RUN = base.make_run


def make_aligned_run(*args, **kwargs):
    document = ORIGINAL_MAKE_RUN(*args, **kwargs)
    document["schema"] = "tpi-aligned-target-probe-v1"
    return document


def main():
    base.JUDGE_PATH = SCRIPTS / "judge_aligned_target.py"
    base.make_run = make_aligned_run
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        base.main()
    result = json.loads(captured.getvalue())
    result["schema"] = "tpi-aligned-judge-cpu-selftests-v1"
    result["interface"] = "judge_aligned_target.py RUN1.json RUN2.json --out VERDICT.json"
    result["reused_contract_suite"] = "selftest_judge_direct_target.py with only the synthetic probe schema and judge path changed"
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    out = DATA_ROOT / "aligned_target_judge_cpu_selftests.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"],
                      "test_count": result["test_count"], "out": str(out)}))


if __name__ == "__main__":
    main()
