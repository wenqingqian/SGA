#!/usr/bin/env python3
"""Export every aligned confirmation cell-run without changing the verdict."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


ARMS = ("baseline", "reference_ours", "candidate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verdict", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    verdict = json.loads(args.verdict.read_text())
    documents = {}
    result_hashes = {}
    memories = {}
    for summary in verdict["runs"]:
        path = Path(summary["path"])
        source = path.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        if digest != summary["sha256"]:
            raise ValueError(f"result hash changed: {path}")
        document = json.loads(source)
        key = (document["model"], document["run_id"])
        if key in documents:
            raise ValueError(f"duplicate result: {key}")
        documents[key] = {
            (row.get("r"), row.get("arm")): row
            for row in document["rows"] if row.get("arm") in ARMS
        }
        result_hashes[key] = digest
        memories[key] = document["max_memory_allocated_gib_rank_max"]

    fields = [
        "model", "ratio", "run_id", "cell_status", "strict_cell_success",
        "baseline_comm_ms", "baseline_opt_ms", "baseline_total_ms",
        "reference_comm_ms", "reference_opt_ms", "reference_total_ms",
        "candidate_sliced_serial_total_ms", "candidate_comm_ms",
        "candidate_opt_ms", "candidate_total_ms", "candidate_aa_total_ms",
        "candidate_total_improvement_over_reference", "same_run_aa",
        "improvement_margin_over_same_run_aa", "resolvable",
        "candidate_baseline_direct_total_speedup",
        "frozen_direct_total_speedup_target", "target_margin",
        "target_exceeded", "candidate_reference_comm_ratio",
        "communication_only_win", "candidate_overlap_credit_ms",
        "aligned_serial_optimizer_penalty_ms",
        "max_memory_allocated_gib_rank_max", "result_sha256",
    ]
    records = []
    for cell in verdict["cells"]:
        for evaluated in cell["runs"]:
            key = (cell["model"], evaluated["run_id"])
            ratio = cell["r"]
            raw = {arm: documents[key][(ratio, arm)] for arm in ARMS}
            for arm in ARMS:
                verdict_key = (f"{arm}_total_ms" if arm != "reference_ours"
                               else "reference_total_ms")
                if raw[arm]["total_ms"] != evaluated[verdict_key]:
                    raise ValueError(f"raw/verdict mismatch: {key} r{ratio} {arm}")
            comm_ratio = raw["candidate"]["comm_ms"] / raw["reference_ours"]["comm_ms"]
            if comm_ratio != evaluated["candidate_reference_comm_ratio"]:
                raise ValueError(f"raw/verdict comm mismatch: {key} r{ratio}")
            record = {
                "model": cell["model"], "ratio": ratio,
                "run_id": evaluated["run_id"], "cell_status": cell["status"],
                "strict_cell_success": cell["direct_target_success"],
                "max_memory_allocated_gib_rank_max": memories[key],
                "result_sha256": result_hashes[key],
            }
            for arm in ARMS:
                prefix = "reference" if arm == "reference_ours" else arm
                for phase in ("comm", "opt", "total"):
                    record[f"{prefix}_{phase}_ms"] = raw[arm][f"{phase}_ms"]
            for name in (
                    "candidate_sliced_serial_total_ms", "candidate_aa_total_ms",
                    "candidate_total_improvement_over_reference", "same_run_aa",
                    "improvement_margin_over_same_run_aa", "resolvable",
                    "candidate_baseline_direct_total_speedup",
                    "frozen_direct_total_speedup_target", "target_margin",
                    "target_exceeded", "candidate_reference_comm_ratio",
                    "communication_only_win", "candidate_overlap_credit_ms",
                    "aligned_serial_optimizer_penalty_ms"):
                record[name] = evaluated[name]
            if set(record) != set(fields):
                raise AssertionError(f"report field mismatch: {set(record) ^ set(fields)}")
            records.append(record)
    if len(records) != 45:
        raise ValueError(f"expected 45 cell-runs, got {len(records)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({
        "status": verdict["status"], "cell_runs": len(records),
        "target_exceeded_runs": sum(r["target_exceeded"] for r in records),
        "resolvable_runs": sum(r["resolvable"] for r in records),
        "strict_successful_cells": verdict["successful_cells"],
        "out": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
