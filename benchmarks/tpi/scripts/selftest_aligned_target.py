#!/usr/bin/env python3
"""CPU contracts for the aligned global-table direct-target candidate."""
import inspect
import json
import os
from dataclasses import replace
from pathlib import Path
import sys

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tpi_paths import DATA_ROOT, SCRIPTS_DIR  # noqa: E402

from alignedopt import (  # noqa: E402
    TorchPipelineIndexV2AlignedOpt, build_aligned_plans,
    validate_aligned_plans)
from probe23_optwindow import B1, B2, EPS, LR, STEP, WD  # noqa: E402
from probe_direct_target import validate_reference_assets  # noqa: E402
from probe_aligned_target import ALIGNED_ARMS, envelope_summary  # noqa: E402
from sga.plugins.optimizer.adamw import adamw_grad_correct_compact  # noqa: E402
from sga.support import BucketSupport  # noqa: E402


def support_from_idx(n, indices):
    mask = torch.zeros(n, dtype=torch.uint8)
    mask[torch.tensor(indices, dtype=torch.long)] = 1
    return BucketSupport(mask_u8=mask)


def compact_call(param, grad, m, v, support, values, rec_start=0):
    adamw_grad_correct_compact(
        param, grad, m, v, support.idx, values, rec_start,
        LR, B1, B2, EPS, WD, STEP, dir_table=None)


def main():
    checks = []

    def check(name, fn):
        fn()
        checks.append({"name": name, "status": "PASS"})
        print(f"PASS {name}", flush=True)

    def ranges_s2_s4():
        sup = support_from_idx(
            16384, [1100, 2100, 3200, 4500, 6000, 7600, 9000, 12000])
        p2 = build_aligned_plans(sup, 2)
        assert [(p.dense_lo, p.dense_hi, p.wait_slices) for p in p2] == [
            (0, 5120, (0,)), (5120, 16384, (0, 1))]
        p4 = build_aligned_plans(sup, 4)
        assert [(p.dense_lo, p.dense_hi, p.wait_slices) for p in p4] == [
            (0, 3072, (0,)), (3072, 5120, (0, 1)),
            (5120, 8192, (1, 2)), (8192, 16384, (2, 3))]
        assert sum(p.width for p in p4) == 16384
        assert all(p.dense_lo % 1024 == 0 for p in p4)

    check("aligned_ranges_s2_s4", ranges_s2_s4)

    def duplicate_cut_rejected():
        sup = support_from_idx(4096, [100, 200, 300, 400])
        try:
            build_aligned_plans(sup, 2)
        except ValueError as exc:
            assert "empty or inverted" in str(exc)
        else:
            raise AssertionError("duplicate aligned cut was accepted")

    check("duplicate_cut_rejected", duplicate_cut_rejected)

    sup = support_from_idx(
        16384, [1100, 2100, 3200, 4500, 6000, 7600, 9000, 12000])
    plans = build_aligned_plans(sup, 2)

    def dependency_mutation_rejected():
        bad = list(plans)
        bad[1] = replace(bad[1], wait_slices=(1,))
        try:
            validate_aligned_plans(bad, sup)
        except ValueError as exc:
            assert "dependency mismatch" in str(exc)
        else:
            raise AssertionError("missing predecessor AR wait was accepted")

    check("dependency_mutation_rejected", dependency_mutation_rejected)

    generator = torch.Generator().manual_seed(19)
    values = torch.randn(sup.idx.numel(), generator=generator)
    initial = [torch.randn(16384, generator=generator) for _ in range(3)]
    initial.append(torch.rand(16384, generator=generator) + 0.01)
    reference = [tensor.clone() for tensor in initial]
    compact_call(*reference, sup, values)

    def global_cpu_equivalence():
        actual = [tensor.clone() for tensor in initial]
        for plan in plans:
            views = [tensor[plan.dense_lo:plan.dense_hi] for tensor in actual]
            compact_call(*views, sup, values, rec_start=plan.dense_lo)
        for a, b in zip(actual, reference):
            assert torch.equal(a, b), (a - b).abs().max().item()

    check("global_cpu_equivalence", global_cpu_equivalence)

    def not_ready_canary():
        for i, plan in enumerate(plans):
            actual = [tensor.clone() for tensor in initial]
            canary = torch.full_like(values, float("nan"))
            for slice_index in plan.wait_slices:
                selected = plans[slice_index]
                canary[selected.lo:selected.hi] = values[selected.lo:selected.hi]
            views = [tensor[plan.dense_lo:plan.dense_hi] for tensor in actual]
            compact_call(*views, sup, canary, rec_start=plan.dense_lo)
            for tensor, expected in zip(actual, reference):
                assert torch.equal(
                    tensor[plan.dense_lo:plan.dense_hi],
                    expected[plan.dense_lo:plan.dense_hi])

    check("not_ready_canary_cpu", not_ready_canary)

    def no_hot_path_host_sync():
        source = inspect.getsource(
            TorchPipelineIndexV2AlignedOpt.allreduce_sparse_alignedopt)
        assert ".item(" not in source
        assert "validate_aligned_plans" not in source
        assert ".synchronize(" not in source

    check("no_hot_path_host_sync", no_hot_path_host_sync)

    def contribution_chain_contract():
        assert ALIGNED_ARMS == (
            "baseline", "baseline_aa", "fused_compact", "fused_aa",
            "reference_ours", "reference_aa", "candidate_sliced_serial",
            "candidate", "candidate_aa")

    check("four_arm_contribution_chain", contribution_chain_contract)

    def envelope_identity_contract():
        rank0 = [1.0] * 120
        rank1 = [2.0] * 120
        phase = {
            "ms_iter_by_rank": {"0": rank0, "1": rank1},
            "trim90_by_rank": [1.0, 2.0],
            "ar_ready_ms_iter_by_rank": {
                "0": [[0.4] for _ in rank0], "1": [[0.8] for _ in rank1]},
        }
        result = envelope_summary(phase)
        assert result["critical_rank"] == 1
        assert len(result["trim_iteration_indices"]) == 90
        assert result["T_total_ms"] == 2.0
        assert result["C_envelope_ms"] == 0.8
        assert abs(result["R_noncomm_ms"] - 1.2) < 1e-12
        assert result["identity_residual_ms"] == 0.0

    check("critical_rank_envelope_identity", envelope_identity_contract)
    check("reference_assets_unchanged", validate_reference_assets)

    def sources_compile():
        for name in ("alignedopt.py", "probe_aligned_target.py",
                     "summarize_topk_contribution.py", "run_aligned_target.sh"):
            path = SCRIPTS_DIR / name
            assert path.is_file() and path.stat().st_size > 0
            if path.suffix == ".py":
                compile(path.read_text(), str(path), "exec")

    check("new_sources_compile", sources_compile)
    result = {
        "schema": "tpi-aligned-cpu-selftests-v2",
        "status": "PASS",
        "checks": checks,
        "checks_passed": len(checks),
        "performance_evidence": False,
    }
    out = Path(os.environ.get(
        "ALIGNED_SELFTEST_OUT", str(DATA_ROOT / "contribution_cpu_selftests.json")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "checks": len(checks), "out": str(out)}))


if __name__ == "__main__":
    main()
