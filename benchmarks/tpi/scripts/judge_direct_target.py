#!/usr/bin/env python3
"""Independent CPU judge for direct-total candidate probes."""

import argparse
import json
import math
from pathlib import Path

from tpi_paths import FIXTURE_ROOT


PROBE_SCHEMA = "tpi-direct-target-probe-v1"
VERDICT_SCHEMA = "tpi-direct-target-verdict-v1"
PREREG_SCHEMA = "tpi-direct-target-preregistration-v1"
WORLD = 32
WARMUP = 25
ITERS = 120
TOLERANCE = 1e-9
RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5)
CORE_ARMS = (
    "baseline",
    "reference_ours",
    "reference_aa",
    "candidate_sliced_serial",
    "candidate",
    "candidate_aa",
)
PHASE_SUMMARIES = {"comm": "comm_ms", "opt": "opt_ms", "total": "total_ms"}
DIRECT_TOTAL_SPEEDUP_TARGETS = {
    "llama": {
        0.1: 1.132304,
        0.2: 1.162661,
        0.3: 1.180016,
        0.4: 1.183781,
        0.5: 1.180158,
    },
    "qwen": {
        0.1: 1.125298,
        0.2: 1.141083,
        0.3: 1.158980,
        0.4: 1.168762,
        0.5: 1.183086,
    },
    "gpt": {
        0.1: 1.146900,
        0.2: 1.191590,
        0.3: 1.188065,
        0.4: 1.200662,
        0.5: 1.189572,
    },
}
PREREG_PATH = FIXTURE_ROOT / "direct_target_preregistration.json"
STATUS_SEMANTICS = {
    "PILOT_PASS_DIRECT_TARGET_SUCCESS": (
        "Both runs resolve candidate total beyond same-run A/A and exceed the frozen target."
    ),
    "PILOT_PASS_TARGET_NOT_EXCEEDED": (
        "Both runs resolve candidate total, but at least one run does not exceed the frozen target."
    ),
    "PILOT_FAIL_NOT_RESOLVABLE": (
        "At least one cell/run does not resolve candidate total beyond same-run A/A."
    ),
    "FAIL": "Input protocol, raw timing, completion, numeric-gate, or preregistration validation failed.",
}
CLAIM_BOUNDARY = (
    "Direct-total verdicts never imply a communication-only win. "
    "Communication improvement requires candidate comm_ms < reference_ours comm_ms. "
    "This is a comm+optimizer microbenchmark, not training, convergence, or production-adoption evidence."
)


class ProtocolError(ValueError):
    """Raised when an input violates the frozen probe contract."""


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value):
    raise ProtocolError(f"non-finite JSON constant is forbidden: {value}")


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(
            handle,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ProtocolError(f"{label}: expected object")
    return value


def _array(value, label):
    if not isinstance(value, list):
        raise ProtocolError(f"{label}: expected array")
    return value


def _float(value, label, nonnegative=False):
    if type(value) is not float:
        raise ProtocolError(f"{label}: expected JSON float")
    if not math.isfinite(value):
        raise ProtocolError(f"{label}: expected finite float")
    if nonnegative and value < 0.0:
        raise ProtocolError(f"{label}: negative timing is forbidden")
    return value


def _int(value, label, positive=False):
    if type(value) is not int:
        raise ProtocolError(f"{label}: expected integer")
    if positive and value <= 0:
        raise ProtocolError(f"{label}: expected positive integer")
    return value


def _close(recorded, recomputed):
    return math.isclose(recorded, recomputed, rel_tol=0.0, abs_tol=TOLERANCE)


def _divide(numerator, denominator, label):
    if denominator <= 0.0:
        raise ProtocolError(f"{label}: denominator must be positive")
    result = numerator / denominator
    if not math.isfinite(result):
        raise ProtocolError(f"{label}: non-finite derived metric")
    return result


def trim90(samples):
    """Return the frozen sorted[15:105] mean for one 120-iteration rank series."""
    if len(samples) != ITERS:
        raise ProtocolError(f"trim90 requires {ITERS} samples, got {len(samples)}")
    return math.fsum(sorted(samples)[15:105]) / 90.0


def _validate_rank_raw(value, label, world=WORLD, iters=ITERS):
    raw = _mapping(value, label)
    expected_ranks = {str(rank) for rank in range(world)}
    if set(raw) != expected_ranks:
        raise ProtocolError(f"{label}: rank keys must be exactly 0..{world - 1}")
    for rank in range(world):
        series = _array(raw[str(rank)], f"{label}[{rank!r}]")
        if len(series) != iters:
            raise ProtocolError(
                f"{label}[{rank!r}]: expected {iters} raw values, got {len(series)}"
            )
        for iteration, sample in enumerate(series):
            _float(sample, f"{label}[{rank!r}][{iteration}]", nonnegative=True)
    return raw


def _validate_ar_ready(value, label, slices):
    raw = _mapping(value, label)
    expected_ranks = {str(rank) for rank in range(WORLD)}
    if set(raw) != expected_ranks:
        raise ProtocolError(f"{label}: rank keys must be exactly 0..{WORLD - 1}")
    mode = None
    for rank in range(WORLD):
        series = _array(raw[str(rank)], f"{label}[{rank!r}]")
        if len(series) != ITERS:
            raise ProtocolError(
                f"{label}[{rank!r}]: expected {ITERS} raw values, got {len(series)}"
            )
        for iteration, sample in enumerate(series):
            sample_label = f"{label}[{rank!r}][{iteration}]"
            if type(sample) is float:
                sample_mode = "flat"
                _float(sample, sample_label, nonnegative=True)
            else:
                sample_mode = "per_slice"
                per_slice = _array(sample, sample_label)
                if len(per_slice) != slices:
                    raise ProtocolError(
                        f"{sample_label}: expected {slices} slice values, got {len(per_slice)}"
                    )
                for slice_index, item in enumerate(per_slice):
                    _float(item, f"{sample_label}[{slice_index}]", nonnegative=True)
            if mode is None:
                mode = sample_mode
            elif mode != sample_mode:
                raise ProtocolError(f"{label}: mixed flat and per-slice raw layouts")


def _validate_phase(value, label):
    phase = _mapping(value, label)
    raw = _validate_rank_raw(phase.get("ms_iter_by_rank"), f"{label}.ms_iter_by_rank")
    recorded_trims = _array(phase.get("trim90_by_rank"), f"{label}.trim90_by_rank")
    if len(recorded_trims) != WORLD:
        raise ProtocolError(f"{label}.trim90_by_rank: expected {WORLD} values")
    recomputed_trims = []
    for rank in range(WORLD):
        recomputed = trim90(raw[str(rank)])
        recorded = _float(
            recorded_trims[rank], f"{label}.trim90_by_rank[{rank}]", nonnegative=True
        )
        if not _close(recorded, recomputed):
            raise ProtocolError(
                f"{label}.trim90_by_rank[{rank}]: recorded {recorded} != recomputed {recomputed}"
            )
        recomputed_trims.append(recomputed)
    recomputed_max = max(recomputed_trims)
    rank_max = _float(phase.get("rank_max"), f"{label}.rank_max", nonnegative=True)
    if not _close(rank_max, recomputed_max):
        raise ProtocolError(
            f"{label}.rank_max: recorded {rank_max} != recomputed {recomputed_max}"
        )
    return rank_max


def _validate_preregistration(document):
    prereg = _mapping(document, "preregistration")
    if prereg.get("schema") != PREREG_SCHEMA:
        raise ProtocolError("preregistration schema drift")
    matrix = _mapping(prereg.get("matrix"), "preregistration.matrix")
    if matrix.get("models") != list(DIRECT_TOTAL_SPEEDUP_TARGETS):
        raise ProtocolError("preregistration model matrix drift")
    if matrix.get("ratios") != list(RATIOS):
        raise ProtocolError("preregistration ratio matrix drift")
    timing = _mapping(prereg.get("timing_protocol"), "preregistration.timing_protocol")
    if timing.get("warmup") != WARMUP or timing.get("timed_iters") != ITERS:
        raise ProtocolError("preregistration timing protocol drift")
    if timing.get("per_rank_trim") != "sorted[15:105]":
        raise ProtocolError("preregistration trim definition drift")
    if timing.get("aggregate") != "rank-MAX of rank-local trimmed means":
        raise ProtocolError("preregistration rank aggregation drift")
    decision = _mapping(prereg.get("decision_rule"), "preregistration.decision_rule")
    expected_aa = (
        "max(abs(candidate-candidate_aa)/candidate, "
        "abs(reference-reference_aa)/reference) for directly measured total"
    )
    if decision.get("same_run_aa") != expected_aa:
        raise ProtocolError("preregistration same-run A/A definition drift")
    if decision.get("confirmation_rerank") is not False:
        raise ProtocolError("confirmation reranking is forbidden")
    if decision.get("multi_bucket_ar_result_is_direct_target_evidence") is not False:
        raise ProtocolError("multi-bucket AR cannot substitute for direct-target evidence")
    reference = _mapping(prereg.get("reference"), "preregistration.reference")
    target_range = reference.get("target_direct_total_speedup_range")
    all_targets = [
        target
        for model_targets in DIRECT_TOTAL_SPEEDUP_TARGETS.values()
        for target in model_targets.values()
    ]
    if target_range != [min(all_targets), max(all_targets)]:
        raise ProtocolError("frozen direct-total target range drift")
    frozen_source = _mapping(
        matrix.get("frozen_reference_slices"), "preregistration frozen_reference_slices"
    )
    frozen_slices = {}
    for model in DIRECT_TOTAL_SPEEDUP_TARGETS:
        by_ratio = _mapping(frozen_source.get(model), f"frozen slices for {model}")
        frozen_slices[model] = {}
        for ratio in RATIOS:
            key = f"{ratio:.1f}"
            frozen_slices[model][ratio] = _int(
                by_ratio.get(key), f"frozen slices {model}/{key}", positive=True
            )
    resource = _mapping(
        prereg.get("resource_and_reporting"), "preregistration.resource_and_reporting"
    )
    return {
        "frozen_slices": frozen_slices,
        "evidence_boundary": resource.get("evidence_boundary"),
    }


def validate_run(document, prereg, allowed_run_ids=(1, 2)):
    run = _mapping(document, "run")
    if run.get("schema") != PROBE_SCHEMA:
        raise ProtocolError(f"schema must be {PROBE_SCHEMA}")
    if run.get("status") != "PASS":
        raise ProtocolError("run status is not PASS")
    if run.get("numeric_only", False) is not False:
        raise ProtocolError("numeric-only input is not direct-target timing evidence")
    if run.get("smoke", False) is not False:
        raise ProtocolError("smoke input is not direct-target timing evidence")
    if ("measurement_status" in run
            and run["measurement_status"] != "MEASURED_CUDA_EVENTS"):
        raise ProtocolError("run is not marked as measured CUDA-event timing")
    model = run.get("model")
    if model not in DIRECT_TOTAL_SPEEDUP_TARGETS:
        raise ProtocolError(f"unsupported model: {model!r}")
    ratios_raw = _array(run.get("ratios"), "ratios")
    if not ratios_raw:
        raise ProtocolError("ratios must not be empty")
    ratios = []
    for index, value in enumerate(ratios_raw):
        ratio = _float(value, f"ratios[{index}]")
        if ratio not in RATIOS:
            raise ProtocolError(f"ratios[{index}]: unsupported ratio {ratio}")
        if ratio in ratios:
            raise ProtocolError(f"duplicate ratio {ratio}")
        ratios.append(ratio)
    ratio_set = set(ratios)
    run_id = _int(run.get("run_id"), "run_id")
    if run_id not in allowed_run_ids:
        raise ProtocolError(f"run_id must be one of {tuple(allowed_run_ids)}")
    world = _int(run.get("world"), "world")
    warmup = _int(run.get("warmup"), "warmup")
    iters = _int(run.get("iters"), "iters")
    if world != WORLD or warmup != WARMUP or iters != ITERS:
        raise ProtocolError(
            f"protocol drift: required world={WORLD}, warmup={WARMUP}, iters={ITERS}"
        )
    numeric_gates = _mapping(run.get("numeric_gates"), "numeric_gates")
    if numeric_gates.get("status") != "PASS":
        raise ProtocolError("numeric gates are absent or not PASS")
    rows = _array(run.get("rows"), "rows")
    by_cell = {}
    simplified_dense = set()
    for row_index, value in enumerate(rows):
        label = f"rows[{row_index}]"
        row = _mapping(value, label)
        if row.get("model") != model:
            raise ProtocolError(f"{label}: row/top-level model mismatch")
        arm = row.get("arm")
        if not isinstance(arm, str) or not arm:
            raise ProtocolError(f"{label}.arm: expected non-empty string")
        if arm in ("dense_pre", "dense_post"):
            if arm in simplified_dense:
                raise ProtocolError(f"{label}: duplicate simplified row {arm!r}")
            if "comm" not in row or "comm_ms" not in row:
                raise ProtocolError(f"{label}: simplified dense row requires comm and comm_ms")
            for phase_name, summary_name in PHASE_SUMMARIES.items():
                if phase_name not in row and summary_name not in row:
                    continue
                if phase_name not in row or summary_name not in row:
                    raise ProtocolError(f"{label}: incomplete {phase_name} phase/summary pair")
                rank_max = _validate_phase(row[phase_name], f"{label}.{phase_name}")
                summary = _float(
                    row[summary_name], f"{label}.{summary_name}", nonnegative=True
                )
                if not _close(summary, rank_max):
                    raise ProtocolError(
                        f"{label}.{summary_name}: summary {summary} != phase rank_max {rank_max}"
                    )
            simplified_dense.add(arm)
            continue
        ratio = _float(row.get("r"), f"{label}.r")
        if ratio not in ratio_set:
            raise ProtocolError(f"{label}: row ratio is absent from top-level ratios")
        if arm in by_cell.get(ratio, {}):
            raise ProtocolError(f"{label}: duplicate arm {arm!r} for ratio {ratio}")
        slices = _int(row.get("slices"), f"{label}.slices", positive=True)
        normalized = {"model": model, "r": ratio, "arm": arm, "slices": slices}
        for phase_name, summary_name in PHASE_SUMMARIES.items():
            phase_value = row.get(phase_name)
            rank_max = _validate_phase(phase_value, f"{label}.{phase_name}")
            summary = _float(row.get(summary_name), f"{label}.{summary_name}", nonnegative=True)
            if not _close(summary, rank_max):
                raise ProtocolError(
                    f"{label}.{summary_name}: summary {summary} != phase rank_max {rank_max}"
                )
            normalized[summary_name] = summary
        total_phase = _mapping(row.get("total"), f"{label}.total")
        if arm in ("candidate", "candidate_aa"):
            if total_phase.get("completion_gate_pass") is not True:
                raise ProtocolError(
                    f"{label}.total.completion_gate_pass is required and must be true"
                )
            if "ar_ready_ms_iter_by_rank" not in total_phase:
                raise ProtocolError(
                    f"{label}.total.ar_ready_ms_iter_by_rank is required"
                )
        elif ("completion_gate_pass" in total_phase
              and total_phase["completion_gate_pass"] is not True):
            raise ProtocolError(f"{label}.total.completion_gate_pass must be true when present")
        if "ar_ready_ms_iter_by_rank" in total_phase:
            _validate_ar_ready(
                total_phase["ar_ready_ms_iter_by_rank"],
                f"{label}.total.ar_ready_ms_iter_by_rank",
                slices,
            )
        by_cell.setdefault(ratio, {})[arm] = normalized
    for ratio in ratios:
        arms = by_cell.get(ratio, {})
        missing = [arm for arm in CORE_ARMS if arm not in arms]
        if missing:
            raise ProtocolError(f"ratio {ratio}: missing required arms {missing}")
        expected_slices = prereg["frozen_slices"][model][ratio]
        if arms["baseline"]["slices"] != 1:
            raise ProtocolError(f"ratio {ratio}: baseline must use slices=1")
        for arm in CORE_ARMS[1:]:
            if arms[arm]["slices"] != expected_slices:
                raise ProtocolError(
                    f"ratio {ratio}/{arm}: slices must equal frozen value {expected_slices}"
                )
            for summary_name in PHASE_SUMMARIES.values():
                if arms[arm][summary_name] <= 0.0:
                    raise ProtocolError(f"ratio {ratio}/{arm}: {summary_name} must be positive")
        for summary_name in PHASE_SUMMARIES.values():
            if arms["baseline"][summary_name] <= 0.0:
                raise ProtocolError(f"ratio {ratio}/baseline: {summary_name} must be positive")
    return {
        "model": model,
        "ratios": ratios,
        "run_id": run_id,
        "world": world,
        "warmup": warmup,
        "iters": iters,
        "cells": by_cell,
    }


def _ratio_key(model, ratio):
    try:
        return DIRECT_TOTAL_SPEEDUP_TARGETS[model][ratio]
    except KeyError as exc:
        raise ProtocolError(f"no frozen target for {model}/r{ratio}") from exc


def _cell_status(resolvable, target_exceeded):
    if not resolvable:
        return "PILOT_FAIL_NOT_RESOLVABLE"
    if not target_exceeded:
        return "PILOT_PASS_TARGET_NOT_EXCEEDED"
    return "PILOT_PASS_DIRECT_TARGET_SUCCESS"


def judge_pair(runs):
    first, second = runs
    if first["model"] != second["model"]:
        raise ProtocolError("two runs have different models")
    if set(first["ratios"]) != set(second["ratios"]):
        raise ProtocolError("two runs have different ratio coverage")
    if {first["run_id"], second["run_id"]} != {1, 2}:
        raise ProtocolError("two independent runs must have run_id 1 and 2")
    ordered_runs = sorted(runs, key=lambda run: run["run_id"])
    model = first["model"]
    cells = []
    for ratio in sorted(first["ratios"]):
        target = _ratio_key(model, ratio)
        per_run = []
        for run in ordered_runs:
            arms = run["cells"][ratio]
            baseline = arms["baseline"]
            reference = arms["reference_ours"]
            reference_aa = arms["reference_aa"]
            serial = arms["candidate_sliced_serial"]
            candidate = arms["candidate"]
            candidate_aa = arms["candidate_aa"]
            ref_total = reference["total_ms"]
            cand_total = candidate["total_ms"]
            serial_total = serial["total_ms"]
            ref_aa_total = reference_aa["total_ms"]
            cand_aa_total = candidate_aa["total_ms"]
            prefix = f"{model}/r{ratio}/run{run['run_id']}"
            improvement = _divide(ref_total - cand_total, ref_total, f"{prefix} improvement")
            reference_aa_relative = _divide(
                abs(ref_total - ref_aa_total), ref_total, f"{prefix} reference A/A"
            )
            candidate_aa_relative = _divide(
                abs(cand_total - cand_aa_total), cand_total, f"{prefix} candidate A/A"
            )
            same_run_aa = max(reference_aa_relative, candidate_aa_relative)
            resolvable = improvement > same_run_aa and cand_total < ref_total
            speedup = _divide(
                baseline["total_ms"], cand_total, f"{prefix} candidate/baseline speedup"
            )
            target_exceeded = speedup > target
            comm_ratio = _divide(
                candidate["comm_ms"], reference["comm_ms"], f"{prefix} comm ratio"
            )
            per_run.append({
                "run_id": run["run_id"],
                "baseline_total_ms": baseline["total_ms"],
                "reference_total_ms": ref_total,
                "reference_aa_total_ms": ref_aa_total,
                "candidate_sliced_serial_total_ms": serial_total,
                "candidate_total_ms": cand_total,
                "candidate_aa_total_ms": cand_aa_total,
                "candidate_total_improvement_over_reference": improvement,
                "reference_aa_relative": reference_aa_relative,
                "candidate_aa_relative": candidate_aa_relative,
                "same_run_aa": same_run_aa,
                "improvement_margin_over_same_run_aa": improvement - same_run_aa,
                "candidate_faster_than_reference": cand_total < ref_total,
                "pilot_resolvable": resolvable,
                "candidate_baseline_direct_total_speedup": speedup,
                "frozen_direct_total_speedup_target": target,
                "target_margin": speedup - target,
                "target_exceeded": target_exceeded,
                "sliced_serial_minus_reference_ms": serial_total - ref_total,
                "sliced_serial_vs_reference_relative_delta": _divide(
                    serial_total - ref_total, ref_total, f"{prefix} serial/reference delta"
                ),
                "candidate_vs_sliced_serial_reduction_ms": serial_total - cand_total,
                "candidate_vs_sliced_serial_total_improvement": _divide(
                    serial_total - cand_total, serial_total, f"{prefix} candidate/serial gain"
                ),
                "candidate_vs_sliced_serial_speedup": _divide(
                    serial_total, cand_total, f"{prefix} candidate/serial speedup"
                ),
                "candidate_reference_comm_ratio": comm_ratio,
                "candidate_comm_improvement_over_reference": _divide(
                    reference["comm_ms"] - candidate["comm_ms"],
                    reference["comm_ms"],
                    f"{prefix} comm improvement",
                ),
                "communication_only_win": candidate["comm_ms"] < reference["comm_ms"],
                "communication_claim": (
                    "SEPARATE_COMMUNICATION_WIN"
                    if candidate["comm_ms"] < reference["comm_ms"]
                    else "NO_COMMUNICATION_IMPROVEMENT_CLAIM"
                ),
                "candidate_overlap_credit_ms": (
                    candidate["comm_ms"] + candidate["opt_ms"] - candidate["total_ms"]
                ),
                "reference_additivity_residual_ms": (
                    reference["comm_ms"] + reference["opt_ms"] - reference["total_ms"]
                ),
                "sliced_serial_additivity_residual_ms": (
                    serial["comm_ms"] + serial["opt_ms"] - serial["total_ms"]
                ),
            })
        resolvable = all(run["pilot_resolvable"] for run in per_run)
        targets_exceeded = all(run["target_exceeded"] for run in per_run)
        direct_success = resolvable and targets_exceeded
        cells.append({
            "model": model,
            "r": ratio,
            "status": _cell_status(resolvable, targets_exceeded),
            "pilot_resolvable": resolvable,
            "direct_target_success": direct_success,
            "frozen_direct_total_speedup_target": target,
            "min_candidate_total_improvement": min(
                run["candidate_total_improvement_over_reference"] for run in per_run
            ),
            "min_improvement_margin_over_same_run_aa": min(
                run["improvement_margin_over_same_run_aa"] for run in per_run
            ),
            "min_candidate_baseline_direct_total_speedup": min(
                run["candidate_baseline_direct_total_speedup"] for run in per_run
            ),
            "runs": per_run,
        })
    if any(not cell["pilot_resolvable"] for cell in cells):
        status = "PILOT_FAIL_NOT_RESOLVABLE"
    elif all(cell["direct_target_success"] for cell in cells):
        status = "PILOT_PASS_DIRECT_TARGET_SUCCESS"
    else:
        status = "PILOT_PASS_TARGET_NOT_EXCEEDED"
    return status, cells


def _base_verdict(runs, prereg, errors):
    return {
        "schema": VERDICT_SCHEMA,
        "status": "FAIL" if errors else None,
        "status_semantics": STATUS_SEMANTICS,
        "claim_boundary": CLAIM_BOUNDARY,
        "evidence_boundary": prereg.get("evidence_boundary") if prereg else CLAIM_BOUNDARY,
        "decision_rule": {
            "total_improvement": "(reference_ours.total_ms-candidate.total_ms)/reference_ours.total_ms",
            "same_run_aa": (
                "max(abs(reference_ours-reference_aa)/reference_ours, "
                "abs(candidate-candidate_aa)/candidate) on total_ms"
            ),
            "pilot_resolvable": "both runs: improvement > same_run_aa and candidate.total_ms < reference.total_ms",
            "candidate_baseline_speedup": "baseline.total_ms/candidate.total_ms",
            "direct_target_success": "pilot resolvable and both runs strictly exceed the frozen cell target",
        },
        "timing_protocol": {
            "world": WORLD,
            "warmup": WARMUP,
            "iters": ITERS,
            "trim90": "sorted[15:105] mean per rank",
            "aggregate": "maximum of 32 rank-local trim90 means",
            "recompute_and_summary_abs_tolerance": TOLERANCE,
        },
        "preregistration_path": str(PREREG_PATH),
        "errors": errors,
        "runs": runs,
        "cells": [],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs=2, metavar="RUN_JSON")
    parser.add_argument("--out", required=True, help="verdict JSON output path")
    args = parser.parse_args(argv)
    errors = []
    run_summaries = []
    validated_runs = []
    prereg = None
    try:
        prereg = _validate_preregistration(load_json(PREREG_PATH))
    except (ValueError, OSError) as exc:
        errors.append(f"{PREREG_PATH}: {exc}")
    if prereg is not None:
        for raw_path in args.runs:
            path = Path(raw_path)
            summary = {"path": str(path)}
            try:
                validated = validate_run(load_json(path), prereg)
            except (ValueError, OSError) as exc:
                message = f"{path}: {exc}"
                errors.append(message)
                summary["error"] = str(exc)
            else:
                summary.update({
                    "model": validated["model"],
                    "ratios": validated["ratios"],
                    "run_id": validated["run_id"],
                    "world": validated["world"],
                    "warmup": validated["warmup"],
                    "iters": validated["iters"],
                    "row_cell_count": sum(len(arms) for arms in validated["cells"].values()),
                    "errors": [],
                })
                validated_runs.append(validated)
            run_summaries.append(summary)
    verdict = _base_verdict(run_summaries, prereg, errors)
    if not errors:
        try:
            status, cells = judge_pair(validated_runs)
        except ValueError as exc:
            errors.append(f"two-run protocol validation: {exc}")
            verdict["errors"] = errors
        else:
            verdict["status"] = status
            verdict["cells"] = cells
    if errors:
        verdict["status"] = "FAIL"
        verdict["cells"] = []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": verdict["status"], "out": str(out), "errors": errors}, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
