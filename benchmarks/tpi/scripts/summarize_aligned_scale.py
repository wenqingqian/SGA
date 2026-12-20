#!/usr/bin/env python3
"""Summarize aligned direct-total runs with the original DP32 formulas."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from tpi_paths import DATA_ROOT
MODELS = (("llama", "Llama3-1B"), ("qwen", "Qwen3-0.6B"), ("gpt", "GPT-3-1.3B"))
DEFAULT_RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5)
EXTENSION_RATIOS = (0.01, 0.6, 0.7)


def mean(values):
    return math.fsum(values) / len(values)


def stats(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = (ordered[middle] if len(ordered) % 2 else
              (ordered[middle - 1] + ordered[middle]) / 2)
    return {"mean": mean(values), "median": median,
            "min": ordered[0], "max": ordered[-1]}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_run(scale, world, model, run_id, ratios, suffix=""):
    path = (DATA_ROOT /
            f"aligned_confirmation_{scale}_{model}_run{run_id}{suffix}" /
            "harness_result.json")
    require(path.is_file(), f"missing result: {path}")
    result = json.loads(path.read_text())
    require(result["schema"] == "tpi-aligned-contribution-probe-v2", f"schema: {path}")
    require(result["status"] == "PASS", f"status: {path}")
    require(result["measurement_status"] == "MEASURED_CUDA_EVENTS", f"not formal: {path}")
    require(result["model"] == model and result["run_id"] == run_id, f"identity: {path}")
    require(result["world"] == world and result["scale"] == scale, f"scale: {path}")
    require(result["warmup"] == 25 and result["iters"] == 120, f"protocol: {path}")
    require(result["ratios"] == list(ratios), f"ratios: {path}")
    require(result["numeric_gates"]["status"] == "PASS", f"numeric gate: {path}")
    require(not result["numeric_only"] and not result["smoke"], f"smoke leaked: {path}")
    rows = {(row.get("r"), row.get("arm")): row for row in result["rows"]}
    return path, result, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scale", choices=("dp32", "dp16", "dp8"))
    parser.add_argument("--ratio-extension", action="store_true")
    args = parser.parse_args()
    world = int(args.scale[2:])
    ratios = EXTENSION_RATIOS if args.ratio_extension else DEFAULT_RATIOS
    suffix = "_r1_60_70" if args.ratio_extension else ""
    cells = []
    raw_records = []
    source_results = []
    for model, label in MODELS:
        documents = {}
        for run_id in (1, 2, 3):
            path, result, rows = load_run(
                args.scale, world, model, run_id, ratios, suffix)
            documents[run_id] = rows
            launcher_values = dict(
                line.split("=", 1) for line in
                (path.parent / "as_run_launcher.env").read_text().splitlines() if "=" in line)
            source_results.append({
                "model": model, "run_id": run_id, "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "script_sha256": launcher_values["SCRIPT_SHA256"],
                "max_memory_allocated_gib_rank_max": result["max_memory_allocated_gib_rank_max"],
            })
        for ratio in ratios:
            per_run = []
            for run_id in (1, 2, 3):
                rows = documents[run_id]
                dense = rows[(ratio, "dense")]
                baseline = rows[(ratio, "baseline")]
                reference = rows[(ratio, "reference_ours")]
                candidate = rows[(ratio, "candidate")]
                candidate_aa = rows[(ratio, "candidate_aa")]
                reference_aa = rows[(ratio, "reference_aa")]
                improvement = (reference["total_ms"] - candidate["total_ms"]) / candidate["total_ms"]
                aa = max(
                    abs(candidate["total_ms"] - candidate_aa["total_ms"]) / candidate["total_ms"],
                    abs(reference["total_ms"] - reference_aa["total_ms"]) / reference["total_ms"],
                )
                record = {
                    "model": model, "ratio": ratio, "run_id": run_id,
                    "dense_total_ms": dense["total_ms"],
                    "baseline_total_ms": baseline["total_ms"],
                    "reference_total_ms": reference["total_ms"],
                    "candidate_total_ms": candidate["total_ms"],
                    "candidate_total_improvement_over_reference": improvement,
                    "same_run_aa": aa,
                    "resolvable": improvement > aa,
                    "candidate_baseline_direct_total_speedup": baseline["total_ms"] / candidate["total_ms"],
                    "result_sha256": next(s["sha256"] for s in source_results
                                          if s["model"] == model and s["run_id"] == run_id),
                }
                per_run.append(record)
                raw_records.append(record)
            require(len(per_run) == 3, "three independent runs required")
            cell = {"model": model, "label": label, "ratio": ratio,
                    "n_independent_jobs": 3,
                    "resolvable_runs": sum(row["resolvable"] for row in per_run),
                    "runs": per_run}
            cell["cell_status"] = ("CONFIRMATION_PASS_RESOLVABLE"
                                   if cell["resolvable_runs"] == 3 else
                                   "CONFIRMATION_OBSERVED_NOT_ALL_RESOLVABLE")
            for arm, field in (("dense", "dense_total_ms"),
                               ("baseline", "baseline_total_ms"),
                               ("reference", "reference_total_ms"),
                               ("candidate", "candidate_total_ms")):
                for stat, value in stats([row[field] for row in per_run]).items():
                    cell[f"{arm}_{stat}"] = value
            cell["ours_speedup"] = cell["dense_mean"] / cell["candidate_mean"]
            cell["baseline_speedup"] = cell["dense_mean"] / cell["baseline_mean"]
            cell["ours_over_baseline_speedup"] = cell["baseline_mean"] / cell["candidate_mean"]
            cells.append(cell)
    expected_cells = len(MODELS) * len(ratios)
    require(len(cells) == expected_cells and len(raw_records) == 3 * expected_cells,
            "incomplete scale matrix")

    summary = {
        "schema": "aligned-direct-total-scale-summary-v1",
        "status": "PASS",
        "scale": args.scale,
        "world": world,
        "aggregation": "rank-MAX per run, then arithmetic mean over three independent runs",
        "speedup_formula": "dense_total_ms_mean / scheme_total_ms_mean",
        "cells": cells,
        "sources": source_results,
    }
    if args.ratio_extension:
        summary["ratio_extension"] = {
            "ratios": list(ratios),
            "raw_suffix": suffix,
            "preregistration": "ratio_extension_preregistration.json",
        }
    stem = f"aligned_{args.scale}_ratio_extension" if args.ratio_extension else f"aligned_{args.scale}"
    json_path = DATA_ROOT / f"{stem}_summary.json"
    json_path.write_text(json.dumps(summary, indent=1) + "\n")

    fields = ["model", "ratio", "n_independent_jobs", "cell_status", "resolvable_runs",
              "dense_mean", "dense_median", "dense_min", "dense_max",
              "baseline_mean", "baseline_median", "baseline_min", "baseline_max",
              "reference_mean", "reference_median", "reference_min", "reference_max",
              "candidate_mean", "candidate_median", "candidate_min", "candidate_max",
              "baseline_speedup", "ours_speedup", "ours_over_baseline_speedup"]
    csv_path = DATA_ROOT / f"{stem}_cell_summary.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for cell in cells:
            writer.writerow({name: cell[name] for name in fields})
    print(json.dumps({"status": "PASS", "scale": args.scale,
                      "ratio_extension": args.ratio_extension,
                      "cells": len(cells), "cell_runs": len(raw_records),
                      "json": str(json_path), "csv": str(csv_path)}, indent=1))


if __name__ == "__main__":
    main()
