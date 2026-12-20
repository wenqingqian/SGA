#!/usr/bin/env python3
"""Independent judge for measured multi-bucket AR wall-time probes."""
import argparse
import json
import math
import statistics
from pathlib import Path


EXPECTED_SEQUENCE = {
    "v2_bucket", "v2_bucket_aa", "v2_bucket_deferred_twin2",
    "global_w1_plain", "global_w1_twin", "global_w2_twin1",
    "global_w2_plain_twin", "global_w2_twin2", "global_w2_twin2_aa",
    "coalesced_wave",
}
EXPECTED_SIZES = {
    "bucket_min", "bucket_median_lower", "bucket_max", "wave0", "wave1",
}


def trim_core(samples):
    ordered = sorted(samples)
    core = ordered[5:35] if len(ordered) >= 40 else ordered[1:-1]
    if not core:
        raise ValueError("invalid timing sample count")
    return statistics.fmean(core)


def load(path):
    with path.open() as handle:
        return json.load(handle)


def judge_run(path, require_formal=True):
    doc = load(path)
    errors = []
    if doc.get("schema") != "tpi-multibucket-ar-probe-v1":
        errors.append("schema")
    if doc.get("status") != "PASS":
        errors.append("run status is not PASS")
    if doc.get("numeric_only"):
        errors.append("numeric-only run is not a timing run")
    if require_formal:
        if doc.get("geometry_status") != "MEASURED_RUNTIME_ENGINE":
            errors.append("formal run lacks measured runtime echo")
        if not doc.get("runtime_echo_validated"):
            errors.append("runtime echo was not validated")
        if doc.get("world") != 32:
            errors.append("formal dp32 run must have world=32")
        if doc.get("warmup") != 10 or doc.get("iters") != 40:
            errors.append("formal timing protocol drift")
    if doc.get("measurement_status", {}).get("ar_wall_time") != "MEASURED_CUDA_EVENTS":
        errors.append("timing rows are not marked as measured")
    if doc.get("measurement_status", {}).get("f_bucket") != "NOT_IDENTIFIED_MODEL_TERM":
        errors.append("pure fixed-cost term was mislabeled as directly measured")
    numeric = doc.get("numeric_rows", [])
    if not numeric or any(row.get("global_mismatch_count") != 0 for row in numeric):
        errors.append("numerical identity failed or is absent")

    rows = doc.get("rows", [])
    by_cell = {}
    for row in rows:
        cell = (doc["model"], float(row["ratio_nominal"]))
        by_cell.setdefault(cell, {})[(row["kind"], row["size_label"], row["arm_id"])] = row
    expected_cells = {(doc["model"], ratio) for ratio in doc.get("ratios", [])}
    if set(by_cell) != expected_cells:
        errors.append("cell coverage mismatch")
    if len(rows) != 20 * len(expected_cells):
        errors.append("row count != 20 per cell")
    if len(numeric) != 20 * len(expected_cells):
        errors.append("numeric row count != 20 per cell")

    for cell, arms in by_cell.items():
        sequence = [key for key in arms if key[0] == "sequence"]
        if {key[2] for key in sequence} != EXPECTED_SEQUENCE:
            errors.append(f"{cell}: sequence arm coverage")
        isolated = [key for key in arms if key[0] == "isolated"]
        if {key[1] for key in isolated} != EXPECTED_SIZES:
            errors.append(f"{cell}: isolated size coverage")
        if {key[2] for key in isolated} != {"full1_plain", "dual2_twin2"}:
            errors.append(f"{cell}: isolated arm coverage")
        for key, row in arms.items():
            by_rank = row.get("ms_iter_by_rank", {})
            if set(by_rank) != {str(i) for i in range(doc["world"])}:
                errors.append(f"{cell}/{key}: per-rank raw timing coverage")
                continue
            if any(len(values) != doc["iters"] for values in by_rank.values()):
                errors.append(f"{cell}/{key}: timing iteration coverage")
                continue
            trims = [trim_core(by_rank[str(i)]) for i in range(doc["world"])]
            recorded_trims = row.get("trim30_by_rank", [])
            if (len(recorded_trims) != len(trims)
                    or any(not math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
                           for a, b in zip(recorded_trims, trims))):
                errors.append(f"{cell}/{key}: trim30 recomputation")
            expected_max = max(trims)
            if not math.isclose(row["rank_max"], expected_max, rel_tol=0, abs_tol=1e-12):
                errors.append(f"{cell}/{key}: rank-max recomputation")
            if row.get("measurement_status") != "MEASURED_CUDA_EVENTS":
                errors.append(f"{cell}/{key}: row measurement status")
    return doc, by_cell, errors


def get_arm(arms, name):
    return arms[("sequence", "schedule", name)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()

    cells = {}
    errors = []
    run_summaries = []
    for raw_path in args.runs:
        path = Path(raw_path)
        doc, by_cell, run_errors = judge_run(path)
        errors.extend(f"{path}: {error}" for error in run_errors)
        run_summaries.append({
            "path": str(path), "model": doc.get("model"),
            "run_id": doc.get("run_id"), "world": doc.get("world"),
            "geometry_sha256": doc.get("geometry_sha256"),
            "runtime_echo_sha256": doc.get("runtime_echo_sha256"),
            "errors": run_errors,
        })
        for cell, arms in by_cell.items():
            cells.setdefault(cell, []).append((doc, arms))

    if not args.allow_incomplete:
        expected = {(model, ratio) for model in ("llama", "qwen", "gpt")
                    for ratio in (0.2, 0.5)}
        if set(cells) != expected:
            errors.append("formal verdict requires three models × r20/r50")

    verdicts = []
    for (model, ratio), runs in sorted(cells.items()):
        run_ids = sorted(doc["run_id"] for doc, _ in runs)
        if len(runs) != 2 or len(set(run_ids)) != 2:
            errors.append(f"{model}/{ratio}: requires two independent runs")
            continue
        per_run = []
        for doc, arms in sorted(runs, key=lambda item: item[0]["run_id"]):
            try:
                v2 = get_arm(arms, "v2_bucket")["rank_max"]
                v2aa = get_arm(arms, "v2_bucket_aa")["rank_max"]
                gw = get_arm(arms, "global_w2_twin2")["rank_max"]
                gwaa = get_arm(arms, "global_w2_twin2_aa")["rank_max"]
                deferred = get_arm(arms, "v2_bucket_deferred_twin2")["rank_max"]
                coalesced = get_arm(arms, "coalesced_wave")["rank_max"]
            except KeyError:
                errors.append(f"{model}/{ratio}/run{doc['run_id']}: missing core arm")
                continue
            aa = max(abs(v2 - v2aa) / v2, abs(gw - gwaa) / gw)
            improvement = (v2 - gw) / v2
            per_run.append({
                "run_id": doc["run_id"],
                "v2_ms": v2, "v2_aa_ms": v2aa,
                "global_w2_ms": gw, "global_w2_aa_ms": gwaa,
                "aa_relative": aa,
                "global_vs_v2_improvement": improvement,
                "margin_over_aa": improvement - aa,
                "ar_headroom_resolvable": improvement > aa,
                "deferred_vs_v2_improvement": (v2 - deferred) / v2,
                "global_vs_coalesced_improvement": (coalesced - gw) / coalesced,
            })
        passed = len(per_run) == 2 and all(row["ar_headroom_resolvable"] for row in per_run)
        verdicts.append({
            "model": model, "ratio_nominal": ratio,
            "ar_headroom_status": "RESOLVABLE" if passed else "NOT_RESOLVABLE",
            "route_status": ("PACK_AR_PROTOTYPE_ALLOWED" if passed
                             else "UNDECIDED_PACK_EXPOSURE_BOUND_REQUIRED"),
            "runs": per_run,
            "min_improvement": min((row["global_vs_v2_improvement"] for row in per_run), default=None),
            "min_margin_over_aa": min((row["margin_over_aa"] for row in per_run), default=None),
        })

    status = "PASS" if not errors else "FAIL"
    doc = {
        "schema": "tpi-multibucket-ar-verdict-v1",
        "status": status,
        "status_semantics": "PASS means raw evidence/protocol validation; per-cell RESOLVABLE is the separate AR-headroom result",
        "f_bucket": "NOT_IDENTIFIED_MODEL_TERM",
        "f_wave": "NOT_IDENTIFIED_MODEL_TERM",
        "optimizer_or_training": "NOT_MEASURED",
        "errors": errors,
        "runs": run_summaries,
        "cells": verdicts,
        "decision_rule": "two independent runs; (v2-global_w2)/v2 must exceed max(v2 A/A, global A/A) in each run; AR-only failure does not kill pack-exposure benefits",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps({"status": status, "errors": errors,
                      "resolvable_cells": sum(v["ar_headroom_status"] == "RESOLVABLE" for v in verdicts),
                      "out": str(out)}, indent=2))
    raise SystemExit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
