#!/usr/bin/env python3
"""Independently recompute one aligned dp8 development result."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def trim90(values):
    assert len(values) == 120
    return math.fsum(sorted(values)[15:105]) / 90.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.result.read_bytes()
    document = json.loads(source)
    assert document["schema"] == "tpi-aligned-target-probe-v1"
    assert document["status"] == "PASS"
    assert document["world"] == 8 and document["smoke"] is True
    assert document["numeric_only"] is False
    assert document["measurement_status"] == "DEVELOPMENT_CUDA_EVENTS_NOT_DIRECT_TARGET"
    assert document["numeric_gates"]["status"] == "PASS"
    rows = document["rows"]
    assert len(rows) == 9
    assert {row["arm"] for row in rows} == {
        "dense_pre", "dense_post", "dense", "baseline", "reference_ours",
        "reference_aa", "candidate_sliced_serial", "candidate", "candidate_aa"}
    for row in rows:
        phases = (("comm",),) if row["arm"] in ("dense_pre", "dense_post") else (
            ("comm",), ("opt",), ("total",))
        for (name,) in phases:
            phase = row[name]
            raw = phase["ms_iter_by_rank"]
            assert set(raw) == {str(rank) for rank in range(8)}
            trims = []
            for rank in range(8):
                assert len(raw[str(rank)]) == 120
                recomputed = trim90(raw[str(rank)])
                assert math.isclose(recomputed, phase["trim90_by_rank"][rank],
                                    rel_tol=0.0, abs_tol=1e-9)
                trims.append(recomputed)
            assert math.isclose(max(trims), phase["rank_max"],
                                rel_tol=0.0, abs_tol=1e-9)
            assert math.isclose(row[name + "_ms"], max(trims),
                                rel_tol=0.0, abs_tol=1e-9)
        if row["arm"] in ("candidate", "candidate_aa"):
            total = row["total"]
            assert total["completion_gate_pass"] is True
            ready = total["ar_ready_ms_iter_by_rank"]
            assert set(ready) == {str(rank) for rank in range(8)}
            for rank in range(8):
                assert len(ready[str(rank)]) == 120
                assert all(len(item) == row["slices"]
                           for item in ready[str(rank)])
            assert len(row["optimizer_ranges"]) == row["slices"]
            previous = 0
            for lo, hi, waits in row["optimizer_ranges"]:
                assert lo == previous and lo % 1024 == 0 and hi > lo
                previous = hi
            assert previous == row["N"]
    by_arm = {row["arm"]: row for row in rows
              if row["arm"] not in ("dense_pre", "dense_post")}
    reference = by_arm["reference_ours"]
    candidate = by_arm["candidate"]
    serial = by_arm["candidate_sliced_serial"]
    baseline = by_arm["baseline"]
    improvement = ((reference["total_ms"] - candidate["total_ms"])
                   / reference["total_ms"])
    aa = max(
        abs(reference["total_ms"] - by_arm["reference_aa"]["total_ms"])
        / reference["total_ms"],
        abs(candidate["total_ms"] - by_arm["candidate_aa"]["total_ms"])
        / candidate["total_ms"])
    promotion = improvement > aa and candidate["total_ms"] < reference["total_ms"]
    result = {
        "schema": "tpi-aligned-development-audit-v1",
        "status": "PASS_RAW_AUDIT_PROMOTION_PASS" if promotion else
                  "PASS_RAW_AUDIT_PROMOTION_FAIL",
        "evidence_scope": "dp8 development only; not a dp32 pilot or reference-figure result",
        "source": str(args.result),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "model": document["model"], "ratio": document["ratios"],
        "run_id": document["run_id"], "world": 8, "rows": len(rows),
        "raw_recompute": "PASS: all phases 8x120, trim90/rank-MAX/summary abs tolerance 1e-9",
        "ready_and_completion": "PASS: candidate/candidate-AA raw and completion gates; aligned ranges cover N",
        "max_memory_allocated_gib_rank_max": document["max_memory_allocated_gib_rank_max"],
        "arms": {name: {key: row[key] for key in
                        ("comm_ms", "opt_ms", "total_ms", "overlap_credit_ms")
                        if key in row}
                 for name, row in by_arm.items()},
        "derived": {
            "candidate_total_improvement_over_reference": improvement,
            "same_run_total_aa": aa,
            "candidate_baseline_total_speedup": baseline["total_ms"] / candidate["total_ms"],
            "candidate_reference_comm_ratio": candidate["comm_ms"] / reference["comm_ms"],
            "aligned_serial_optimizer_penalty_ms": serial["opt_ms"] - reference["opt_ms"],
            "candidate_total_improvement_over_aligned_serial":
                (serial["total_ms"] - candidate["total_ms"]) / serial["total_ms"],
            "candidate_total_penalty_over_reference_ms":
                candidate["total_ms"] - reference["total_ms"],
            "development_promotion_pass": promotion,
        },
        "claim_boundary": "no communication-only win is implied by total; no training, convergence, production or dp32 target claim",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], **result["derived"]}, indent=2))


if __name__ == "__main__":
    main()
