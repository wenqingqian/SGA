#!/usr/bin/env python3
"""CPU contract tests for the direct ready-slice candidate."""
import dataclasses
import inspect
import json
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tpi_paths import DATA_ROOT, SCRIPTS_DIR  # noqa: E402

from sliceopt import (  # noqa: E402
    TorchPipelineIndexV2SliceOpt, build_slice_plans, require_complete,
    selected_bounds, validate_slice_plans)
from sga.support import BucketSupport  # noqa: E402
from probe_direct_target import trim90, validate_reference_assets  # noqa: E402


def expect_reject(label, fn, checks):
    try:
        fn()
    except (ValueError, RuntimeError):
        checks.append({"case": label, "status": "PASS_REJECTED"})
        return
    raise AssertionError(f"{label}: invalid input accepted")


def make_support(n, ratio):
    generator = torch.Generator().manual_seed(7301 + int(ratio * 100))
    scores = torch.rand(n, generator=generator)
    k = max(1, round(n * ratio))
    idx = torch.topk(scores, k, sorted=False).indices.sort().values
    mask = torch.zeros(n, dtype=torch.uint8)
    mask[idx] = 1
    return BucketSupport(mask_u8=mask)


def main():
    checks = []
    for ratio in (0.1, 0.2, 0.3, 0.4, 0.5):
        support = make_support(10007, ratio)
        slices = 4 if ratio in (0.4, 0.5) else 2
        plans = build_slice_plans(support, slices, build_tables=False)
        validate_slice_plans(plans, support, independent_compact=True)
        assert plans[0].dense_lo == 0
        assert plans[-1].dense_hi == support.mask_u8.numel()
        assert sum(plan.width for plan in plans) == support.mask_u8.numel()
        for i, plan in enumerate(plans):
            if i:
                assert plans[i - 1].dense_hi == plan.dense_lo
            expected = support.idx[plan.lo:plan.hi] - plan.dense_lo
            assert torch.equal(plan.support.idx, expected)
        checks.append({"case": f"complete_partition_r{ratio}_s{slices}",
                       "status": "PASS"})

    support = make_support(10007, 0.2)
    plans = build_slice_plans(support, 2, build_tables=False)
    broken = [dataclasses.replace(plans[0], dense_hi=plans[0].dense_hi - 1),
              plans[1]]
    expect_reject(
        "reject_dense_gap",
        lambda: validate_slice_plans(broken, support, independent_compact=False),
        checks,
    )
    expect_reject(
        "reject_empty_selected_slice",
        lambda: selected_bounds(2, 4), checks)

    class FakeEvent:
        def __init__(self, ready):
            self.ready = ready

        def query(self):
            return self.ready

    require_complete([FakeEvent(True), FakeEvent(True)])
    expect_reject(
        "reject_pending_completion_event",
        lambda: require_complete([FakeEvent(True), FakeEvent(False)]), checks)

    source = inspect.getsource(
        TorchPipelineIndexV2SliceOpt.allreduce_sparse_sliceopt)
    launch = source.index("self._launch_compact")
    consume = source.index("opt_slice(plan", launch)
    final_join = source.index("for event in self.last_ar_done", consume)
    assert launch < consume < final_join
    assert source.index("main.wait_event(event)", launch) < consume
    checks.append({"case": "all_ar_launch_before_ready_consumption_and_final_join",
                   "status": "PASS"})

    samples = [float(i) for i in range(120)]
    expected = sum(samples[15:105]) / 90
    assert trim90(samples) == expected
    checks.append({"case": "trim90_sorted_15_105", "status": "PASS"})

    assets = validate_reference_assets()
    assert len(assets) == 7
    checks.append({"case": "reference_asset_sha256", "status": "PASS",
                   "assets": len(assets)})

    for name in ("sliceopt.py", "probe_direct_target.py",
                 "selftest_direct_target.py"):
        path = SCRIPTS_DIR / name
        compile(path.read_text(), str(path), "exec")
    checks.append({"case": "python_compile", "status": "PASS"})

    result = {
        "schema": "tpi-direct-target-cpu-selftests-v1",
        "status": "PASS",
        "scope": "synthetic CPU contract tests only; not GPU or performance evidence",
        "checks": checks,
    }
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    out = DATA_ROOT / "direct_target_cpu_selftests.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS {len(checks)} checks; wrote {out}")


if __name__ == "__main__":
    main()
