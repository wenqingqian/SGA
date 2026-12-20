#!/usr/bin/env python3
"""Independent three-run, three-model, five-ratio aligned confirmation judge."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_aligned_target as _aligned

_base = _aligned._base
RUN_IDS = (1, 2, 3)
SCHEMA = "tpi-aligned-confirmation-verdict-v1"


def _zero_mismatches(value, label):
    if isinstance(value, dict):
        for key, item in value.items():
            if "mismatch" in key and isinstance(item, (int, float)):
                if item != 0:
                    raise _base.ProtocolError(f"{label}.{key} must be zero, got {item}")
            _zero_mismatches(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _zero_mismatches(item, f"{label}[{index}]")


def validate_aligned_metadata(document, frozen_slices):
    gates = _base._mapping(document.get("numeric_gates"), "numeric_gates")
    small = _base._mapping(gates.get("small"), "numeric_gates.small")
    if small.get("status") != "PASS":
        raise _base.ProtocolError("small aligned numeric gate is not PASS")
    _zero_mismatches(small, "numeric_gates.small")
    real_rows = _base._array(gates.get("real_geometry"), "real_geometry")
    real = {}
    for index, check in enumerate(real_rows):
        check = _base._mapping(check, f"real_geometry[{index}]")
        ratio = _base._float(check.get("ratio"), f"real_geometry[{index}].ratio")
        if ratio in real:
            raise _base.ProtocolError(f"duplicate real numeric ratio {ratio}")
        if check.get("status") != "PASS":
            raise _base.ProtocolError(f"real numeric gate {ratio} is not PASS")
        _zero_mismatches(check, f"real_geometry[{index}]")
        real[ratio] = check
    rows = _base._array(document.get("rows"), "rows")
    candidates = {}
    for row_index, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("arm") not in ("candidate", "candidate_aa"):
            continue
        ratio = row.get("r")
        key = (ratio, row["arm"])
        if key in candidates:
            raise _base.ProtocolError(f"duplicate aligned metadata row {key}")
        candidates[key] = row
    for ratio, check in real.items():
        slices = frozen_slices[document["model"]][ratio]
        if check.get("slices") != slices:
            raise _base.ProtocolError(f"numeric slices drift at ratio {ratio}")
        range_checks = _base._array(check.get("range_checks"), f"real {ratio} ranges")
        expected = [[item["dense_range"][0], item["dense_range"][1], item["wait_slices"]]
                    for item in range_checks]
        for arm in ("candidate", "candidate_aa"):
            row = candidates.get((ratio, arm))
            if row is None:
                raise _base.ProtocolError(f"missing {arm} metadata at ratio {ratio}")
            ranges = _base._array(row.get("optimizer_ranges"), f"{arm} {ratio} ranges")
            if ranges != expected or len(ranges) != slices:
                raise _base.ProtocolError(f"{arm} {ratio} ranges differ from numeric gate")
            previous = 0
            for index, (lo, hi, waits) in enumerate(ranges):
                if lo != previous or lo % 1024 or hi <= lo:
                    raise _base.ProtocolError(f"{arm} {ratio} invalid aligned coverage")
                expected_waits = [0] if index == 0 else [index - 1, index]
                if waits != expected_waits:
                    raise _base.ProtocolError(f"{arm} {ratio} invalid AR dependencies")
                previous = hi
            if previous != row.get("N") or row.get("N") != check.get("N"):
                raise _base.ProtocolError(f"{arm} {ratio} ranges do not cover native N")
            if row.get("k_realized") != check.get("k"):
                raise _base.ProtocolError(f"{arm} {ratio} k differs from numeric gate")


def evaluate(run, ratio):
    model = run["model"]
    arms = run["cells"][ratio]
    baseline = arms["baseline"]
    reference = arms["reference_ours"]
    reference_aa = arms["reference_aa"]
    serial = arms["candidate_sliced_serial"]
    candidate = arms["candidate"]
    candidate_aa = arms["candidate_aa"]
    prefix = f"{model}/r{ratio}/run{run['run_id']}"
    ref_total = reference["total_ms"]
    cand_total = candidate["total_ms"]
    improvement = _base._divide(ref_total - cand_total, ref_total, prefix)
    reference_aa_relative = _base._divide(
        abs(ref_total - reference_aa["total_ms"]), ref_total, prefix)
    candidate_aa_relative = _base._divide(
        abs(cand_total - candidate_aa["total_ms"]), cand_total, prefix)
    same_run_aa = max(reference_aa_relative, candidate_aa_relative)
    resolvable = improvement > same_run_aa and cand_total < ref_total
    speedup = _base._divide(baseline["total_ms"], cand_total, prefix)
    target = _base.DIRECT_TOTAL_SPEEDUP_TARGETS[model][ratio]
    return {
        "run_id": run["run_id"],
        "baseline_total_ms": baseline["total_ms"],
        "reference_total_ms": ref_total,
        "reference_aa_total_ms": reference_aa["total_ms"],
        "candidate_sliced_serial_total_ms": serial["total_ms"],
        "candidate_total_ms": cand_total,
        "candidate_aa_total_ms": candidate_aa["total_ms"],
        "candidate_total_improvement_over_reference": improvement,
        "reference_aa_relative": reference_aa_relative,
        "candidate_aa_relative": candidate_aa_relative,
        "same_run_aa": same_run_aa,
        "improvement_margin_over_same_run_aa": improvement - same_run_aa,
        "resolvable": resolvable,
        "candidate_baseline_direct_total_speedup": speedup,
        "frozen_direct_total_speedup_target": target,
        "target_margin": speedup - target,
        "target_exceeded": speedup > target,
        "candidate_reference_comm_ratio": _base._divide(
            candidate["comm_ms"], reference["comm_ms"], prefix),
        "candidate_comm_improvement_over_reference": _base._divide(
            reference["comm_ms"] - candidate["comm_ms"], reference["comm_ms"], prefix),
        "communication_only_win": candidate["comm_ms"] < reference["comm_ms"],
        "candidate_overlap_credit_ms": (
            candidate["comm_ms"] + candidate["opt_ms"] - cand_total),
        "aligned_serial_optimizer_penalty_ms": serial["opt_ms"] - reference["opt_ms"],
        "candidate_vs_sliced_serial_total_improvement": _base._divide(
            serial["total_ms"] - cand_total, serial["total_ms"], prefix),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", metavar="RUN_JSON")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    errors = []
    runs = []
    summaries = []
    prereg = None
    try:
        prereg_document = _base.load_json(_base.PREREG_PATH)
        prereg = _base._validate_preregistration(prereg_document)
    except (ValueError, OSError) as exc:
        errors.append(f"{_base.PREREG_PATH}: {exc}")
    if len(args.runs) != 9:
        errors.append(f"full confirmation requires 9 run documents, got {len(args.runs)}")
    if prereg is not None:
        for raw_path in args.runs:
            path = Path(raw_path)
            summary = {"path": str(path)}
            try:
                source = path.read_bytes()
                document = _base.load_json(path)
                validated = _base.validate_run(document, prereg, allowed_run_ids=RUN_IDS)
                if set(validated["ratios"]) != set(_base.RATIOS):
                    raise _base.ProtocolError("every run must cover all five ratios")
                validate_aligned_metadata(document, prereg["frozen_slices"])
            except (ValueError, OSError, KeyError, TypeError) as exc:
                errors.append(f"{path}: {exc}")
                summary["error"] = str(exc)
            else:
                summary.update({
                    "sha256": hashlib.sha256(source).hexdigest(),
                    "model": validated["model"], "run_id": validated["run_id"],
                    "world": validated["world"], "ratios": validated["ratios"],
                    "errors": [],
                })
                runs.append(validated)
            summaries.append(summary)
    cells = []
    if not errors:
        by_model = {}
        for run in runs:
            by_model.setdefault(run["model"], []).append(run)
        if set(by_model) != set(_base.DIRECT_TOTAL_SPEEDUP_TARGETS):
            errors.append("model coverage must be exactly llama, qwen and gpt")
        else:
            for model, model_runs in by_model.items():
                if {run["run_id"] for run in model_runs} != set(RUN_IDS) or len(model_runs) != 3:
                    errors.append(f"{model}: expected one each of run_id 1, 2 and 3")
    if not errors:
        for model in _base.DIRECT_TOTAL_SPEEDUP_TARGETS:
            ordered = sorted(by_model[model], key=lambda run: run["run_id"])
            for ratio in _base.RATIOS:
                per_run = [evaluate(run, ratio) for run in ordered]
                resolvable = all(run["resolvable"] for run in per_run)
                targets = all(run["target_exceeded"] for run in per_run)
                success = resolvable and targets
                status = ("CONFIRMATION_FAIL_NOT_RESOLVABLE" if not resolvable else
                          "CONFIRMATION_PASS_DIRECT_TARGET_SUCCESS" if success else
                          "CONFIRMATION_PASS_TARGET_NOT_EXCEEDED")
                cells.append({
                    "model": model, "r": ratio, "status": status,
                    "resolvable_all_runs": resolvable,
                    "target_exceeded_all_runs": targets,
                    "direct_target_success": success,
                    "min_candidate_total_improvement": min(
                        run["candidate_total_improvement_over_reference"] for run in per_run),
                    "min_improvement_margin_over_same_run_aa": min(
                        run["improvement_margin_over_same_run_aa"] for run in per_run),
                    "min_candidate_baseline_direct_total_speedup": min(
                        run["candidate_baseline_direct_total_speedup"] for run in per_run),
                    "communication_only_win_all_runs": all(
                        run["communication_only_win"] for run in per_run),
                    "runs": per_run,
                })
    if errors:
        status = "FAIL"
    elif any(not cell["resolvable_all_runs"] for cell in cells):
        status = "CONFIRMATION_FAIL_NOT_RESOLVABLE"
    elif all(cell["direct_target_success"] for cell in cells):
        status = "CONFIRMATION_PASS_DIRECT_TARGET_SUCCESS"
    else:
        status = "CONFIRMATION_PASS_TARGET_NOT_EXCEEDED"
    verdict = {
        "schema": SCHEMA,
        "status": status,
        "errors": errors,
        "decision_rule": {
            "coverage": "3 models x 5 ratios x 3 independent process-group runs; run_id=2 reverses arms",
            "per_run": "candidate/reference total improvement must exceed same-run A/A and baseline/candidate must strictly exceed the frozen cell target",
            "per_cell": "all three runs must pass; no median substitution, slice reranking or multi-bucket substitution",
            "communication": "communication-only win is reported separately and never inferred from direct total",
        },
        "timing_protocol": {
            "world": 32, "warmup": 25, "iters": 120,
            "trim90": "sorted[15:105] per rank", "aggregate": "rank-MAX",
            "raw_recompute_abs_tolerance": _base.TOLERANCE,
        },
        "evidence_boundary": _base.CLAIM_BOUNDARY,
        "preregistration_path": str(_base.PREREG_PATH),
        "runs": summaries,
        "successful_cells": sum(cell["direct_target_success"] for cell in cells),
        "total_cells": len(cells),
        "cells": cells,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": status, "successful_cells": verdict["successful_cells"],
                      "total_cells": len(cells), "out": str(out), "errors": errors}, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
