#!/usr/bin/env python3
"""CPU-only synthetic contracts for the three-run full-matrix judge."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from tpi_paths import DATA_ROOT
import selftest_judge_direct_target as synthetic
import judge_aligned_confirmation as judge


def ranges_for(slices, n=1 << 20):
    cuts = [0]
    cuts.extend((i * n // slices // 1024) * 1024 for i in range(1, slices))
    cuts.append(n)
    return [[cuts[i], cuts[i + 1], [0] if i == 0 else [i - 1, i]]
            for i in range(slices)]


def make_full_run(model, run_id):
    document = synthetic.make_run(run_id, simplified_dense=True)
    document["schema"] = "tpi-aligned-target-probe-v1"
    document["model"] = model
    document["ratios"] = list(judge._base.RATIOS)
    template = document["rows"]
    rows = []
    real = []
    for ratio in judge._base.RATIOS:
        slices = judge._base._validate_preregistration(
            judge._base.load_json(judge._base.PREREG_PATH)
        )["frozen_slices"][model][ratio]
        ranges = ranges_for(slices)
        for source_row in template:
            if source_row["arm"] in ("dense_pre", "dense_post") and ratio != 0.1:
                continue
            row = copy.deepcopy(source_row)
            row["model"] = model
            if row["arm"] not in ("dense_pre", "dense_post"):
                row["r"] = ratio
                row["slices"] = 1 if row["arm"] == "baseline" else slices
                if row["arm"] in ("candidate", "candidate_aa"):
                    ready = row["total"]["ar_ready_ms_iter_by_rank"]
                    for rank, series in ready.items():
                        ready[rank] = [[item[0]] * slices for item in series]
                    row["optimizer_ranges"] = copy.deepcopy(ranges)
                    row["N"] = 1 << 20
                    row["k_realized"] = 100000 + int(ratio * 1000)
            rows.append(row)
        real.append({
            "status": "PASS", "ratio": ratio, "N": 1 << 20,
            "k": 100000 + int(ratio * 1000), "slices": slices,
            "initial_restore_bitwise": [{"mismatch": 0}],
            "range_checks": [
                {"dense_range": item[:2], "wait_slices": item[2],
                 "param": {"mismatch": 0}, "m": {"mismatch": 0},
                 "v": {"mismatch": 0}}
                for item in ranges],
            "grad": {"mismatch": 0},
        })
    document["rows"] = rows
    document["numeric_gates"] = {
        "status": "PASS", "small": {"status": "PASS", "mismatch": 0},
        "real_geometry": real,
    }
    return document


def main():
    checks = []
    prereg = judge._base._validate_preregistration(
        judge._base.load_json(judge._base.PREREG_PATH))
    with tempfile.TemporaryDirectory(prefix="aligned-confirmation-selftest-") as temp:
        root = Path(temp)
        paths = []
        documents = {}
        for model in judge._base.DIRECT_TOTAL_SPEEDUP_TARGETS:
            for run_id in judge.RUN_IDS:
                document = make_full_run(model, run_id)
                documents[model, run_id] = document
                path = root / f"{model}_run{run_id}.json"
                path.write_text(json.dumps(document))
                paths.append(path)
        out = root / "verdict.json"
        process = subprocess.run(
            [sys.executable, "-I", "-B", str(SCRIPTS / "judge_aligned_confirmation.py"),
             *(str(path) for path in paths), "--out", str(out)],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        assert process.returncode == 0, (process.stdout, process.stderr)
        verdict = json.loads(out.read_text())
        assert verdict["status"] == "CONFIRMATION_PASS_DIRECT_TARGET_SUCCESS"
        assert verdict["successful_cells"] == verdict["total_cells"] == 15
        assert len(verdict["runs"]) == 9
        assert all([run["run_id"] for run in cell["runs"]] == [1, 2, 3]
                   for cell in verdict["cells"])
        checks.append({"case": "full_matrix_and_isolated_cli", "status": "PASS"})

        missing_out = root / "missing.json"
        missing = subprocess.run(
            [sys.executable, "-I", "-B", str(SCRIPTS / "judge_aligned_confirmation.py"),
             *(str(path) for path in paths[:-1]), "--out", str(missing_out)],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        assert missing.returncode == 1
        assert json.loads(missing_out.read_text())["status"] == "FAIL"
        checks.append({"case": "missing_ninth_run_rejected", "status": "PASS_REJECTED"})

    invalid = copy.deepcopy(documents["qwen", 3])
    candidate = next(row for row in invalid["rows"] if row["arm"] == "candidate")
    candidate["optimizer_ranges"][0][0] = 1024
    try:
        judge.validate_aligned_metadata(invalid, prereg["frozen_slices"])
    except judge._base.ProtocolError:
        pass
    else:
        raise AssertionError("invalid aligned range coverage was accepted")
    checks.append({"case": "numeric_range_identity_mismatch", "status": "PASS_REJECTED"})

    validated = judge._base.validate_run(
        documents["qwen", 3], prereg, allowed_run_ids=judge.RUN_IDS)
    validated["cells"][0.2]["candidate"]["total_ms"] = (
        validated["cells"][0.2]["reference_ours"]["total_ms"] + 1.0)
    evaluated = judge.evaluate(validated, 0.2)
    assert not evaluated["resolvable"]
    checks.append({"case": "unresolvable_candidate_rejected", "status": "PASS_REJECTED"})

    validated = judge._base.validate_run(
        documents["gpt", 3], prereg, allowed_run_ids=judge.RUN_IDS)
    validated["cells"][0.4]["baseline"]["total_ms"] = 100.0
    evaluated = judge.evaluate(validated, 0.4)
    assert evaluated["resolvable"] and not evaluated["target_exceeded"]
    checks.append({"case": "resolvable_but_below_frozen_target", "status": "PASS_REJECTED"})

    corrupted = copy.deepcopy(documents["llama", 3])
    row = next(row for row in corrupted["rows"] if row["arm"] == "candidate")
    del row["total"]["ms_iter_by_rank"]["31"]
    try:
        judge._base.validate_run(corrupted, prereg, allowed_run_ids=judge.RUN_IDS)
    except judge._base.ProtocolError:
        pass
    else:
        raise AssertionError("missing rank raw data was accepted")
    checks.append({"case": "incomplete_raw_rejected", "status": "PASS_REJECTED"})

    result = {"schema": "tpi-aligned-confirmation-judge-cpu-selftests-v1",
              "status": "PASS", "test_count": len(checks), "checks": checks,
              "evidence_boundary": "synthetic protocol tests only; not performance evidence"}
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    out = DATA_ROOT / "aligned_confirmation_judge_cpu_selftests.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "test_count": len(checks), "out": str(out)}))


if __name__ == "__main__":
    main()
