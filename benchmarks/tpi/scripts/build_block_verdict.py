#!/usr/bin/env python3
"""Build the local, bounded verdict from the frozen block confirmation judge."""
import hashlib
import json
import statistics
from pathlib import Path

from tpi_paths import DATA_ROOT, EVIDENCE_ROOT, TPI_ROOT

JUDGE = EVIDENCE_ROOT / "block_confirmation.json"
DISCOVERY = EVIDENCE_ROOT / "block_discovery.json"
MANIFEST = EVIDENCE_ROOT / "frozen-block.yaml"
OUT = DATA_ROOT / "block_confirmation_verdict.json"
MODELS = ("llama", "qwen", "gpt")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(TPI_ROOT).as_posix()
    except ValueError:
        return path.name


def stats(values):
    ordered = sorted(values)
    assert len(ordered) == 3
    return [statistics.median(ordered), ordered[0], ordered[-1]]


def main():
    judge = json.loads(JUDGE.read_text())
    assert judge["status"] == "PASS" and judge["requested_mode"] == "blockconfirm"
    assert len(judge["runs"]) == 9
    manifest_sha = sha256(MANIFEST)
    runs = sorted(judge["runs"], key=lambda r: (MODELS.index(r["model"]), r["run_id"]))
    assert {(r["model"], r["run_id"]) for r in runs} == {
        (model, run_id) for model in MODELS for run_id in (1, 2, 3)
    }

    raw_rows = 0
    sparse_rows = 0
    mismatch_total = 0
    legs_checked = 0
    source_runs = []
    by_model = {model: [] for model in MODELS}
    for run in runs:
        assert run["status"] == "PASS" and run["valid_formal_run"]
        assert run["scene"] == "blockconfirm" and run["world"] == 32
        assert run["analysis"]["role"] == "frozen_block_confirmation"
        assert run["analysis"]["reranked"] is False
        assert len(run["rows"]) == 6
        raw_path = Path(run["path"])
        raw = json.loads(raw_path.read_text())
        assert len(raw["rows"]) == 8
        assert raw["env"]["model"] == run["model"]
        assert raw["env"]["run_id"] == run["run_id"]
        assert raw["env"]["block_manifest_sha256"] == manifest_sha
        for rc_path in sorted(raw_path.parent.glob("rc_*")):
            assert rc_path.read_text().strip() == "0", rc_path
            legs_checked += 1
        assert len(list(raw_path.parent.glob("rc_*"))) == 4
        smoke = raw["env"]["numerical_smoke_run3"]
        assert smoke
        for result in smoke:
            assert all(value == 0 for value in result["mismatch_counts"].values())
            mismatch_total += sum(result["mismatch_counts"].values())
        raw_rows += len(raw["rows"])
        sparse_rows += len(run["rows"])
        by_model[run["model"]].append(run)
        source_runs.append({
            "model": run["model"],
            "run_id": run["run_id"],
            "raw": relative(raw_path),
            "raw_sha256": sha256(raw_path),
        })

    r20 = []
    for model in MODELS:
        cells = [next(row for row in run["rows"] if row["ratio_nominal"] == 0.2)
                 for run in by_model[model]]
        frozen = by_model[model][0]["analysis"]["frozen_specs"]
        assert len(frozen) == 1
        item = {
            "model": model,
            "frozen_spec": frozen[0],
            "r_realized": stats([cell["r_realized"] for cell in cells]),
        }
        for key in ("sparse_ms", "speedup", "ideal_speedup", "U"):
            item[key] = stats([cell[key] for cell in cells])
        r20.append(item)

    verdict = {
        "schema": "tpi-frozen-block-confirmation-verdict-v1",
        "status": "PASS",
        "success_claim": True,
        "claim": "nine independent process-group jobs confirm the frozen block communication reference; no confirmation reranking",
        "scope": "dp32; Llama/Qwen/GPT native single-bucket geometry; real blocked abs_m support; synthetic deterministic-normal FP32 payload; comm-only",
        "selection": {
            "topology": "dp32",
            "ratio": 0.2,
            "objective": "maximum dense_pre/sparse rank-max speedup",
            "discovery_micro_tests": [],
            "discovery_judge": relative(DISCOVERY),
            "discovery_judge_sha256": sha256(DISCOVERY),
            "frozen_manifest": relative(MANIFEST),
            "frozen_manifest_sha256": manifest_sha,
            "confirmation_rerank": False,
        },
        "confirmation": {
            "micro_tests": [115, 116, 117, 118, 119, 120, 121, 122, 123],
            "independent_jobs": 9,
            "independent_jobs_per_model": 3,
            "process_legs_rc_zero": legs_checked,
            "raw_rows": raw_rows,
            "sparse_judge_rows": sparse_rows,
            "numerical_mismatch_total": mismatch_total,
            "max_abs_dense_post_pre_relative": max(
                abs(run["dense_post_minus_pre_relative"]) for run in runs),
            "combined_judge": relative(JUDGE),
            "combined_judge_sha256": sha256(JUDGE),
        },
        "r20_median_min_max": r20,
        "source_runs": source_runs,
        "boundaries": {
            "algorithm_accuracy_or_convergence_claim": False,
            "optimizer_or_training_step_claim": False,
            "element_wise_candidate": False,
            "production_backend_modified": False,
            "persistent_communicator_memory_and_prepare_resume_validated": False,
            "commit_or_merge": False,
        },
    }
    assert legs_checked == 36 and raw_rows == 72 and sparse_rows == 54
    assert mismatch_total == 0
    assert verdict["confirmation"]["max_abs_dense_post_pre_relative"] < 0.05
    OUT.write_text(json.dumps(verdict, indent=2) + "\n")
    print(f"PASS wrote {OUT}")
    print(f"jobs=9 legs={legs_checked} raw_rows={raw_rows} sparse_rows={sparse_rows} mismatch={mismatch_total}")


if __name__ == "__main__":
    main()
