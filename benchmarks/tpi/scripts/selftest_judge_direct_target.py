#!/usr/bin/env python3
"""CPU-only synthetic contract tests, not experimental performance evidence."""

import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
JUDGE_PATH = SCRIPTS / "judge_direct_target.py"


def load_judge():
    spec = importlib.util.spec_from_file_location("judge_direct_target_selftest", JUDGE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_samples(milliseconds, rank):
    factor = 1.0 if rank == 31 else 0.90 + 0.10 * rank / 31.0
    base = float(milliseconds) * factor
    values = [base] * 120
    for index in range(15):
        values[index] = base + 50.0 + index
    for index in range(105, 120):
        values[index] = max(0.0, base - 0.01 * (index - 104))
    return values


def raw_by_rank(milliseconds):
    return {str(rank): raw_samples(milliseconds, rank) for rank in range(32)}


def make_phase(milliseconds):
    by_rank = raw_by_rank(milliseconds)
    trims = [statistics.fmean(sorted(by_rank[str(rank)])[15:105]) for rank in range(32)]
    return {
        "ms_iter_by_rank": by_rank,
        "trim90_by_rank": trims,
        "rank_max": max(trims),
    }


def make_row(model, ratio, arm, slices, comm, opt, total):
    phases = {
        "comm": make_phase(comm),
        "opt": make_phase(opt),
        "total": make_phase(total),
    }
    if arm in ("candidate", "candidate_aa"):
        ready = raw_by_rank(comm * 0.90)
        phases["total"]["ar_ready_ms_iter_by_rank"] = {
            rank: [[sample] * slices for sample in series]
            for rank, series in ready.items()
        }
        phases["total"]["completion_gate_pass"] = True
    return {
        "model": model,
        "r": float(ratio),
        "arm": arm,
        "slices": slices,
        "comm_ms": phases["comm"]["rank_max"],
        "opt_ms": phases["opt"]["rank_max"],
        "total_ms": phases["total"]["rank_max"],
        **phases,
    }


def make_run(
    run_id,
    candidate=85.0,
    candidate_aa=None,
    serial=95.0,
    baseline=110.0,
    reference=100.0,
    reference_aa=100.05,
    candidate_comm=60.0,
    reference_comm=60.0,
    simplified_dense=False,
):
    if candidate_aa is None:
        candidate_aa = candidate + 0.05
    specifications = {
        "baseline": (baseline * 0.80, baseline * 0.20, baseline, 1),
        "reference_ours": (reference_comm, reference - reference_comm, reference, 2),
        "reference_aa": (reference_comm, reference_aa - reference_comm, reference_aa, 2),
        "candidate_sliced_serial": (60.0, serial - 60.0, serial, 2),
        "candidate": (candidate_comm, 45.0, candidate, 2),
        "candidate_aa": (candidate_comm, 45.0, candidate_aa, 2),
    }
    rows = [
        make_row("qwen", 0.2, arm, slices, comm, opt, total)
        for arm, (comm, opt, total, slices) in specifications.items()
    ]
    if run_id == 2:
        rows = [rows[0]] + list(reversed(rows[1:]))
    if simplified_dense:
        pre = make_phase(120.0)
        post = make_phase(121.0)
        rows = [
            {"model": "qwen", "arm": "dense_pre", "comm_ms": pre["rank_max"], "comm": pre}
        ] + rows + [
            {"model": "qwen", "arm": "dense_post", "comm_ms": post["rank_max"], "comm": post}
        ]
    return {
        "schema": "tpi-direct-target-probe-v1",
        "status": "PASS",
        "scope": "synthetic contract tests only",
        "evidence_boundary": "not experimental performance evidence",
        "model": "qwen",
        "ratios": [0.2],
        "run_id": run_id,
        "world": 32,
        "warmup": 25,
        "iters": 120,
        "numeric_gates": {"status": "PASS", "mismatch_count": 0},
        "rows": rows,
    }


def get_arm(document, arm):
    return next(row for row in document["rows"] if row["arm"] == arm)


def assert_close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), (actual, expected)


def main():
    checks = []
    judge = load_judge()
    expected_targets = {
        "llama": {0.1: 1.132304, 0.2: 1.162661, 0.3: 1.180016, 0.4: 1.183781, 0.5: 1.180158},
        "qwen": {0.1: 1.125298, 0.2: 1.141083, 0.3: 1.158980, 0.4: 1.168762, 0.5: 1.183086},
        "gpt": {0.1: 1.146900, 0.2: 1.191590, 0.3: 1.188065, 0.4: 1.200662, 0.5: 1.189572},
    }
    assert judge.DIRECT_TOTAL_SPEEDUP_TARGETS == expected_targets
    checks.append({"case": "frozen_target_table", "status": "PASS"})

    def invoke(root, label, run1, run2, expected_status, expected_returncode=0, inspect=None):
        case_dir = root / label
        case_dir.mkdir()
        paths = []
        for run_id, document in enumerate((run1, run2), start=1):
            path = case_dir / f"run{run_id}.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            paths.append(path)
        out = case_dir / "verdict.json"
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        process = subprocess.run(
            [
                sys.executable,
                "-B",
                str(JUDGE_PATH),
                str(paths[0]),
                str(paths[1]),
                "--out",
                str(out),
            ],
            cwd=case_dir,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        assert process.returncode == expected_returncode, (
            label,
            process.returncode,
            process.stdout,
            process.stderr,
        )
        assert out.is_file(), (label, process.stdout, process.stderr)
        verdict = json.loads(out.read_text(encoding="utf-8"))
        assert verdict["status"] == expected_status, (label, verdict["errors"])
        if inspect is not None:
            inspect(verdict)
        checks.append({
            "case": label,
            "status": "PASS" if expected_returncode == 0 else "PASS_REJECTED",
            "verdict": verdict["status"],
        })
        return verdict

    def inspect_success(verdict):
        assert len(verdict["cells"]) == 1
        assert all(run["row_cell_count"] == 6 for run in verdict["runs"])
        cell = verdict["cells"][0]
        assert cell["pilot_resolvable"] is True
        assert cell["direct_target_success"] is True
        assert [run["run_id"] for run in cell["runs"]] == [1, 2]
        for run in cell["runs"]:
            assert run["candidate_baseline_direct_total_speedup"] > run[
                "frozen_direct_total_speedup_target"
            ]
            assert_close(run["candidate_reference_comm_ratio"], 1.0)
            assert run["communication_only_win"] is False
            assert run["communication_claim"] == "NO_COMMUNICATION_IMPROVEMENT_CLAIM"
            assert_close(run["sliced_serial_vs_reference_relative_delta"], -0.05)
            assert_close(run["candidate_vs_sliced_serial_total_improvement"], 10.0 / 95.0)
            assert_close(run["candidate_overlap_credit_ms"], 20.0)

    def inspect_target_not_exceeded(verdict):
        cell = verdict["cells"][0]
        assert cell["pilot_resolvable"] is True
        assert cell["direct_target_success"] is False
        assert all(run["pilot_resolvable"] for run in cell["runs"])
        assert cell["runs"][0]["target_exceeded"] is True
        assert cell["runs"][1]["target_exceeded"] is False

    def inspect_not_resolvable(verdict):
        cell = verdict["cells"][0]
        assert cell["pilot_resolvable"] is False
        assert cell["direct_target_success"] is False
        assert all(run["target_exceeded"] for run in cell["runs"])
        assert all(not run["pilot_resolvable"] for run in cell["runs"])

    with tempfile.TemporaryDirectory(prefix="judge_direct_target_selftest_") as temporary:
        root = Path(temporary)
        invoke(
            root,
            "direct_target_success",
            make_run(1, simplified_dense=True),
            make_run(2, simplified_dense=True),
            "PILOT_PASS_DIRECT_TARGET_SUCCESS",
            inspect=inspect_success,
        )
        invoke(
            root,
            "resolvable_but_target_not_exceeded",
            make_run(1),
            make_run(2, candidate=98.0, candidate_aa=98.05, serial=99.0),
            "PILOT_PASS_TARGET_NOT_EXCEEDED",
            inspect=inspect_target_not_exceeded,
        )
        invoke(
            root,
            "not_resolvable_despite_target_speedup",
            make_run(1, candidate=99.5, candidate_aa=98.5, serial=100.0, baseline=130.0),
            make_run(2, candidate=99.5, candidate_aa=98.5, serial=100.0, baseline=130.0),
            "PILOT_FAIL_NOT_RESOLVABLE",
            inspect=inspect_not_resolvable,
        )

        def reject(label, mutation):
            run1 = make_run(1)
            run2 = make_run(2)
            mutation(run1, run2)
            verdict = invoke(root, label, run1, run2, "FAIL", expected_returncode=1)
            assert verdict["errors"]
            assert verdict["cells"] == []

        def missing_arm(run1, run2):
            run2["rows"] = [row for row in run2["rows"] if row["arm"] != "candidate_aa"]

        def raw_length(run1, run2):
            get_arm(run1, "candidate")["comm"]["ms_iter_by_rank"]["7"].pop()

        def rank_max_tamper(run1, run2):
            get_arm(run2, "reference_ours")["total"]["rank_max"] += 0.01

        def completion_gate_false(run1, run2):
            get_arm(run1, "candidate")["total"]["completion_gate_pass"] = False

        def completion_gate_missing(run1, run2):
            del get_arm(run1, "candidate")["total"]["completion_gate_pass"]

        def completion_gate_missing_aa(run1, run2):
            del get_arm(run2, "candidate_aa")["total"]["completion_gate_pass"]

        def ar_ready_missing(run1, run2):
            del get_arm(run1, "candidate")["total"]["ar_ready_ms_iter_by_rank"]

        def ar_ready_missing_aa(run1, run2):
            del get_arm(run2, "candidate_aa")["total"]["ar_ready_ms_iter_by_rank"]

        def numeric_gate_fail(run1, run2):
            run2["numeric_gates"]["status"] = "FAIL"

        def summary_mismatch(run1, run2):
            get_arm(run1, "candidate")["opt_ms"] += 1e-6

        def run_id_drift(run1, run2):
            run2["run_id"] = 1

        def model_drift(run1, run2):
            run2["model"] = "gpt"
            for row in run2["rows"]:
                row["model"] = "gpt"

        def ratio_drift(run1, run2):
            run2["ratios"] = [0.3]
            for row in run2["rows"]:
                row["r"] = 0.3

        def world_drift(run1, run2):
            run1["world"] = 16

        def trim_tamper(run1, run2):
            get_arm(run1, "candidate")["opt"]["trim90_by_rank"][0] += 1e-6

        def frozen_slice_drift(run1, run2):
            get_arm(run1, "reference_ours")["slices"] = 4

        def ar_ready_length(run1, run2):
            get_arm(run2, "candidate")["total"]["ar_ready_ms_iter_by_rank"]["0"][0].pop()

        for label, mutation in (
            ("reject_missing_arm", missing_arm),
            ("reject_raw_length", raw_length),
            ("reject_rank_max_tamper", rank_max_tamper),
            ("reject_completion_gate_false", completion_gate_false),
            ("reject_completion_gate_missing", completion_gate_missing),
            ("reject_completion_gate_missing_candidate_aa", completion_gate_missing_aa),
            ("reject_ar_ready_missing", ar_ready_missing),
            ("reject_ar_ready_missing_candidate_aa", ar_ready_missing_aa),
            ("reject_numeric_gate", numeric_gate_fail),
            ("reject_summary_mismatch", summary_mismatch),
            ("reject_run_id_drift", run_id_drift),
            ("reject_model_drift", model_drift),
            ("reject_ratio_drift", ratio_drift),
            ("reject_world_drift", world_drift),
            ("reject_trim90_tamper", trim_tamper),
            ("reject_frozen_slice_drift", frozen_slice_drift),
            ("reject_ar_ready_length", ar_ready_length),
        ):
            reject(label, mutation)

    result = {
        "schema": "tpi-direct-target-cpu-selftests-v1",
        "status": "PASS",
        "scope": "synthetic contract tests only",
        "evidence_boundary": "not experimental performance evidence",
        "test_count": len(checks),
        "interface": "judge_direct_target.py RUN1.json RUN2.json --out VERDICT.json",
        "checks": checks,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
