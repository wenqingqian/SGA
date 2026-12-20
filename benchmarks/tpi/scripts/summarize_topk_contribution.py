#!/usr/bin/env python3
"""Attribute three Top-k optimizations from paired four-arm direct totals."""

import argparse
import hashlib
import json
import math
from pathlib import Path

SCHEMA = "tpi-aligned-contribution-probe-v2"
SUMMARY_SCHEMA = "topk-optimization-contribution-summary-v1"
ARMS = ("baseline", "fused_compact", "reference_ours", "candidate")
AA = {
    "baseline": "baseline_aa",
    "fused_compact": "fused_aa",
    "reference_ours": "reference_aa",
    "candidate": "candidate_aa",
}
TRANSITIONS = (
    ("fuse", "baseline", "fused_compact"),
    ("pack_ar", "fused_compact", "reference_ours"),
    ("opt_ar", "reference_ours", "candidate"),
)


def mean(values):
    return math.fsum(values) / len(values)


def stats(values):
    return {"mean": mean(values), "min": min(values), "max": max(values)}


def optional_stats(values):
    if any(value is None for value in values):
        return None
    return stats(values)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_result(result, path):
    require(result.get("schema") == SCHEMA, f"unexpected schema: {path}")
    require(result.get("status") == "PASS", f"harness did not pass: {path}")
    require(result.get("world") == 32, f"contribution case requires DP32: {path}")
    require(result.get("measurement_status") == "MEASURED_CUDA_EVENTS",
            f"smoke/numeric results are not formal performance evidence: {path}")
    require(result.get("numeric_gates", {}).get("status") == "PASS",
            f"numeric gate missing: {path}")
    require(not result.get("numeric_only") and not result.get("smoke"),
            f"formal summary rejects smoke: {path}")
    require(result.get("training_or_convergence_claim") is False,
            f"microbenchmark scope changed: {path}")


def row_for(result, ratio, arm):
    rows = [row for row in result["rows"]
            if row.get("arm") == arm and math.isclose(row.get("r", -1), ratio)]
    require(len(rows) == 1, f"missing or duplicate row: r={ratio} arm={arm}")
    row = rows[0]
    for field in ("total_ms", "C_envelope_ms", "R_noncomm_ms", "critical_rank"):
        require(field in row, f"{arm} lacks {field}")
    require(row["envelope_gate_pass"] is True, f"{arm} envelope gate failed")
    require(abs(row["T_total_ms"] - row["total_ms"]) < 1e-6,
            f"{arm} critical-rank total mismatch")
    require(abs(row["T_total_ms"] - row["C_envelope_ms"] - row["R_noncomm_ms"]) < 1e-6,
            f"{arm} envelope identity failed")
    return row


def summarize_run(result):
    summaries = []
    for ratio in result["ratios"]:
        rows = {arm: row_for(result, ratio, arm) for arm in ARMS}
        aa_rows = {arm: row_for(result, ratio, AA[arm]) for arm in ARMS}
        totals = {arm: rows[arm]["total_ms"] for arm in ARMS}
        aa_ms = {arm: abs(totals[arm] - aa_rows[arm]["total_ms"]) for arm in ARMS}
        deltas = {
            name: totals[previous] - totals[current]
            for name, previous, current in TRANSITIONS
        }
        transition_noise = {
            name: max(aa_ms[previous], aa_ms[current])
            for name, previous, current in TRANSITIONS
        }
        resolvable = {
            name: abs(deltas[name]) > transition_noise[name]
            for name, _, _ in TRANSITIONS
        }
        run_pass = {
            name: deltas[name] > transition_noise[name]
            for name, _, _ in TRANSITIONS
        }
        total_gain = totals["baseline"] - totals["candidate"]
        require(abs(total_gain - math.fsum(deltas.values())) < 1e-6,
                "attribution identity failed")
        stage = rows["baseline"].get("naive_stage_ms")
        require(stage is not None, "naive stage breakdown missing")
        stage_names = ("pack_ms", "allreduce_ms", "unpack_ms", "optimizer_ms")
        require(abs(math.fsum(stage[name] for name in stage_names)
                    - totals["baseline"]) < 0.05,
                "naive stage total mismatch")
        summaries.append({
            "ratio": ratio,
            "run_id": result["run_id"],
            "totals_ms": totals,
            "aa_ms": aa_ms,
            "delta_ms": deltas,
            "delta_of_naive_pct": {
                name: 100 * value / totals["baseline"] for name, value in deltas.items()
            },
            "delta_of_total_gain_pct": {
                name: 100 * value / total_gain if abs(total_gain) > 1e-12 else None
                for name, value in deltas.items()
            },
            "total_gain_ms": total_gain,
            "transition_noise_ms": transition_noise,
            "transition_resolvable": resolvable,
            "run_pass": run_pass,
            "envelopes": {
                arm: {name: rows[arm][name] for name in
                      ("T_total_ms", "C_envelope_ms", "R_noncomm_ms", "critical_rank")}
                for arm in ARMS
            },
            "naive_stage_ms": {name: stage[name] for name in stage_names},
            "naive_stage_pct": {
                name: 100 * stage[name] / totals["baseline"] for name in stage_names
            },
        })
    return summaries


def aggregate_runs(runs):
    require(runs, "no runs")
    aggregate = {
        "totals_ms": {
            arm: stats([run["totals_ms"][arm] for run in runs]) for arm in ARMS
        },
        "delta_ms": {
            name: stats([run["delta_ms"][name] for run in runs])
            for name, _, _ in TRANSITIONS
        },
        "delta_of_naive_pct": {
            name: stats([run["delta_of_naive_pct"][name] for run in runs])
            for name, _, _ in TRANSITIONS
        },
        "delta_of_total_gain_pct": {
            name: optional_stats([run["delta_of_total_gain_pct"][name] for run in runs])
            for name, _, _ in TRANSITIONS
        },
        "total_gain_ms": stats([run["total_gain_ms"] for run in runs]),
        "envelopes": {
            arm: {
                field: mean([run["envelopes"][arm][field] for run in runs])
                for field in ("T_total_ms", "C_envelope_ms", "R_noncomm_ms")
            } for arm in ARMS
        },
        "naive_stage_ms": {
            name: mean([run["naive_stage_ms"][name] for run in runs])
            for name in ("pack_ms", "allreduce_ms", "unpack_ms", "optimizer_ms")
        },
        "naive_stage_pct": {
            name: mean([run["naive_stage_pct"][name] for run in runs])
            for name in ("pack_ms", "allreduce_ms", "unpack_ms", "optimizer_ms")
        },
        "transition_resolvable_count": {
            name: sum(run["transition_resolvable"][name] for run in runs)
            for name, _, _ in TRANSITIONS
        },
        "run_pass_count": {
            name: sum(run["run_pass"][name] for run in runs)
            for name, _, _ in TRANSITIONS
        },
    }
    aggregate["cell_pass"] = all(
        all(run["run_pass"].values()) for run in runs)
    aggregate["all_transitions_resolvable"] = all(
        all(run["transition_resolvable"].values()) for run in runs)
    return aggregate


def summarize(results, sources):
    for result, source in zip(results, sources):
        validate_result(result, source)
    models = {result["model"] for result in results}
    require(len(models) == 1, "all runs must use one model")
    run_ids = [result["run_id"] for result in results]
    require(len(set(run_ids)) == len(run_ids), "duplicate run_id")
    ratios = results[0]["ratios"]
    require(all(result["ratios"] == ratios for result in results),
            "ratio lists differ across runs")
    runs = [summarize_run(result) for result in results]
    output = {
        "schema": SUMMARY_SCHEMA,
        "status": "PASS",
        "scope": "DP32 direct communication+optimizer microbenchmark; not full training",
        "model": next(iter(models)),
        "run_count": len(results),
        "sources": sources,
        "cases": [],
    }
    for index, ratio in enumerate(ratios):
        selected = [run[index] for run in runs]
        output["cases"].append({
            "ratio": ratio,
            "runs": selected,
            "aggregate": aggregate_runs(selected),
        })
    return output


def selftest():
    results = []
    for run_id, offset in enumerate((0.0, 0.1, -0.1), start=1):
        totals = {"baseline": 100 + offset, "fused_compact": 85 + offset,
                  "reference_ours": 70 + offset, "candidate": 55 + offset}
        rows = []
        for arm in ARMS + tuple(AA.values()):
            base_arm = arm if arm in totals else next(
                name for name, aa_arm in AA.items() if aa_arm == arm)
            total = totals[base_arm]
            if arm in AA.values():
                total += 0.2
            row = {"arm": arm, "r": 0.2, "total_ms": total,
                   "T_total_ms": total, "C_envelope_ms": total * 0.6,
                   "R_noncomm_ms": total * 0.4, "critical_rank": 0,
                   "envelope_gate_pass": True}
            if arm in ("baseline", "baseline_aa"):
                row["naive_stage_ms"] = {
                    "pack_ms": total * 0.1, "allreduce_ms": total * 0.5,
                    "unpack_ms": total * 0.1, "optimizer_ms": total * 0.3,
                }
            rows.append(row)
        results.append({
            "schema": SCHEMA, "status": "PASS", "world": 32,
            "measurement_status": "MEASURED_CUDA_EVENTS",
            "numeric_gates": {"status": "PASS"}, "numeric_only": False,
            "smoke": False, "training_or_convergence_claim": False,
            "model": "llama", "ratios": [0.2], "run_id": run_id, "rows": rows,
        })
    summary = summarize(results, [{"path": f"synthetic-{i}", "sha256": "0" * 64}
                                  for i in range(3)])
    aggregate = summary["cases"][0]["aggregate"]
    assert abs(aggregate["delta_ms"]["fuse"]["mean"] - 15) < 1e-9
    assert abs(aggregate["delta_ms"]["pack_ar"]["mean"] - 15) < 1e-9
    assert abs(aggregate["delta_ms"]["opt_ar"]["mean"] - 15) < 1e-9
    assert aggregate["cell_pass"]
    print("PASS synthetic four-arm attribution and A/A gates")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="*", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    require(len(args.results) == 3, "exactly three fresh-run harness_result.json files are required")
    results = [json.loads(path.read_text()) for path in args.results]
    sources = [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
               for path in args.results]
    summary = summarize(results, sources)
    text = json.dumps(summary, indent=1) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
