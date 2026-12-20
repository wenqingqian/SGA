#!/usr/bin/env python3
"""Independently audit one formal aligned direct-total pilot run."""
import argparse
import hashlib
import json
import math
from pathlib import Path


TARGET = 1.141083
ARMS = {
    "dense_pre", "dense_post", "dense", "baseline", "reference_ours",
    "reference_aa", "candidate_sliced_serial", "candidate", "candidate_aa",
}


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
    assert document["world"] == 32 and document["smoke"] is False
    assert document["numeric_only"] is False
    assert document["measurement_status"] == "MEASURED_CUDA_EVENTS"
    assert document["model"] == "qwen" and document["ratios"] == [0.2]
    assert document["run_id"] in (1, 2)
    assert document["warmup"] == 25 and document["iters"] == 120
    assert document["numeric_gates"]["status"] == "PASS"
    real = document["numeric_gates"]["real_geometry"]
    assert len(real) == 1 and real[0]["status"] == "PASS"
    assert real[0]["ratio"] == 0.2 and real[0]["slices"] == 2

    rows = document["rows"]
    assert len(rows) == 9 and {row["arm"] for row in rows} == ARMS
    for row in rows:
        phase_names = ("comm",) if row["arm"] in ("dense_pre", "dense_post") else (
            "comm", "opt", "total")
        for name in phase_names:
            phase = row[name]
            raw = phase["ms_iter_by_rank"]
            assert set(raw) == {str(rank) for rank in range(32)}
            trims = []
            for rank in range(32):
                assert len(raw[str(rank)]) == 120
                recomputed = trim90(raw[str(rank)])
                assert math.isclose(
                    recomputed, phase["trim90_by_rank"][rank],
                    rel_tol=0.0, abs_tol=1e-9)
                trims.append(recomputed)
            assert math.isclose(
                max(trims), phase["rank_max"], rel_tol=0.0, abs_tol=1e-9)
            assert math.isclose(
                row[name + "_ms"], max(trims), rel_tol=0.0, abs_tol=1e-9)
        if row["arm"] in ("candidate", "candidate_aa"):
            total = row["total"]
            assert total["completion_gate_pass"] is True
            ready = total["ar_ready_ms_iter_by_rank"]
            assert set(ready) == {str(rank) for rank in range(32)}
            for rank in range(32):
                assert len(ready[str(rank)]) == 120
                assert all(len(item) == row["slices"] for item in ready[str(rank)])
            ranges = row["optimizer_ranges"]
            assert len(ranges) == row["slices"] == 2
            previous = 0
            for index, (lo, hi, waits) in enumerate(ranges):
                assert lo == previous and lo % 1024 == 0 and hi > lo
                assert waits == ([0] if index == 0 else [index - 1, index])
                previous = hi
            assert previous == row["N"] == real[0]["N"]
            assert ranges == [
                [check["dense_range"][0], check["dense_range"][1],
                 check["wait_slices"]]
                for check in real[0]["range_checks"]]

    by_arm = {row["arm"]: row for row in rows
              if row["arm"] not in ("dense_pre", "dense_post")}
    reference = by_arm["reference_ours"]
    candidate = by_arm["candidate"]
    serial = by_arm["candidate_sliced_serial"]
    baseline = by_arm["baseline"]
    improvement = ((reference["total_ms"] - candidate["total_ms"])
                   / reference["total_ms"])
    reference_aa = (abs(reference["total_ms"] - by_arm["reference_aa"]["total_ms"])
                    / reference["total_ms"])
    candidate_aa = (abs(candidate["total_ms"] - by_arm["candidate_aa"]["total_ms"])
                    / candidate["total_ms"])
    aa = max(reference_aa, candidate_aa)
    resolvable = improvement > aa and candidate["total_ms"] < reference["total_ms"]
    speedup = baseline["total_ms"] / candidate["total_ms"]
    target_exceeded = speedup > TARGET
    result = {
        "schema": "tpi-aligned-formal-audit-v1",
        "status": "PASS_RAW_AUDIT",
        "evidence_scope": "one formal dp32 Qwen-r20 run; final verdict requires the independent paired run",
        "source": str(args.result),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "model": "qwen", "ratio": 0.2, "run_id": document["run_id"],
        "world": 32, "rows": len(rows),
        "raw_recompute": "PASS: every phase 32x120; trim90/rank-MAX/summary abs tolerance 1e-9",
        "ready_and_completion": "PASS: candidate/candidate-AA 32x120x2 ready raw, completion gates and numeric-gate range identity",
        "max_memory_allocated_gib_rank_max": document["max_memory_allocated_gib_rank_max"],
        "arms": {name: {key: row[key] for key in
                        ("comm_ms", "opt_ms", "total_ms", "overlap_credit_ms")
                        if key in row}
                 for name, row in by_arm.items()},
        "derived": {
            "candidate_total_improvement_over_reference": improvement,
            "reference_aa_relative": reference_aa,
            "candidate_aa_relative": candidate_aa,
            "same_run_total_aa": aa,
            "improvement_margin_over_same_run_aa": improvement - aa,
            "candidate_baseline_total_speedup": speedup,
            "frozen_target": TARGET,
            "target_margin": speedup - TARGET,
            "candidate_reference_comm_ratio": candidate["comm_ms"] / reference["comm_ms"],
            "communication_only_win": candidate["comm_ms"] < reference["comm_ms"],
            "aligned_serial_optimizer_penalty_ms": serial["opt_ms"] - reference["opt_ms"],
            "candidate_total_improvement_over_aligned_serial":
                (serial["total_ms"] - candidate["total_ms"]) / serial["total_ms"],
            "single_run_resolvable": resolvable,
            "single_run_target_exceeded": target_exceeded,
        },
        "claim_boundary": "one run cannot establish the two-run pilot verdict; no communication-only, training, convergence or production claim is implied",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], **result["derived"]}, indent=2))


if __name__ == "__main__":
    main()
