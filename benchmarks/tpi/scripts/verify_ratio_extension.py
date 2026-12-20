#!/usr/bin/env python3
"""Independently recompute and verify the 1%/60%/70% ratio extension."""
import hashlib
import json
import math
from pathlib import Path

from tpi_paths import (DATA_ROOT, FIXTURE_ROOT, MAIN_PIC_DIR, SCRIPTS_DIR,
                       SGA_ROOT, TPI_ROOT)

DATA = DATA_ROOT
MAIN_PIC = MAIN_PIC_DIR
EXTENSION = DATA / "ratio_extension"
MODELS = ("llama", "qwen", "gpt")
SCALES = (("dp8", 8), ("dp16", 16), ("dp32", 32))
NEW_RATIOS = (0.01, 0.6, 0.7)
NEW_RATIO_PERCENT = (1, 60, 70)
ARMS = ("a", "b", "c", "d")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9),
            f"{label}: {actual} != {expected}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean(values):
    return math.fsum(values) / len(values)


def grid_trim(samples):
    order = sorted(range(len(samples)), key=lambda index: samples[index])
    return sorted(order[20:100])


def direct_trim90(samples):
    return sum(sorted(samples)[15:105]) / 90


def check_grid_phase(phase, expected_total, label):
    samples = phase["ms_iter_by_rank"]
    require(len(samples) in (8, 16, 32), f"rank count: {label}")
    require(all(len(values) == 120 for values in samples.values()), f"loop count: {label}")
    rank_means = []
    for rank in range(len(samples)):
        values = samples[str(rank)]
        indices = grid_trim(values)
        rank_means.append(mean([values[index] for index in indices]))
    critical = max(range(len(rank_means)), key=lambda rank: rank_means[rank])
    close(rank_means[critical], expected_total, f"grid rank-max: {label}")
    close(phase["trimmed_mean_by_rank"][critical], rank_means[critical],
          f"grid rank summary: {label}")
    require(phase["critical_rank"] == critical, f"grid critical rank: {label}")
    require(phase["trim_iteration_indices"] == grid_trim(samples[str(critical)]),
            f"grid trim indices: {label}")
    return critical, phase["trim_iteration_indices"]


def check_direct_phase(phase, expected_total, label):
    samples = phase["ms_iter_by_rank"]
    require(len(samples) in (8, 16, 32), f"rank count: {label}")
    require(all(len(values) == 120 for values in samples.values()), f"loop count: {label}")
    rank_means = [direct_trim90(samples[str(rank)]) for rank in range(len(samples))]
    close(max(rank_means), expected_total, f"direct rank-max: {label}")
    for rank, value in enumerate(rank_means):
        close(phase["trim90_by_rank"][rank], value, f"direct trim rank {rank}: {label}")
    close(phase["rank_max"], max(rank_means), f"direct summary rank-max: {label}")


def launcher_values(path):
    return dict(line.split("=", 1) for line in
                (path.parent / "as_run_launcher.env").read_text().splitlines()
                if "=" in line)


def check_output_identity(path, family, scale, world, model, run_id, prereg_sha):
    require((path.parent / "DONE").is_file(), f"missing DONE: {path.parent}")
    require(not (path.parent / "FAIL").exists(), f"unexpected FAIL: {path.parent}")
    env = launcher_values(path)
    require(env["MODEL"] == model and env["SCALE"] == scale, f"launcher identity: {path}")
    require(env["RUN_ID"] == str(run_id) and env["MODE"] == "perf", f"launcher mode: {path}")
    require(env["RATIOS"] == "0.01,0.6,0.7", f"launcher ratios: {path}")
    require(Path(env["SGA_ROOT"]).name == SGA_ROOT.name,
            f"frozen tree: {path}")
    require(env["PREREGISTRATION_SHA256"] == prereg_sha, f"preregistration binding: {path}")
    nodes = env["NODES"].split(",")
    require(len(nodes) == world // 8, f"launcher node count: {path}")
    rc_files = sorted(path.parent.glob("rc_*"))
    consoles = sorted(path.parent.glob("console_*.log"))
    require(len(rc_files) == len(nodes) and len(consoles) == len(nodes),
            f"leg evidence count: {path.parent}")
    for rc in rc_files:
        require(rc.read_text().strip() == "0", f"nonzero rc: {rc}")
    marker = "[grid] wrote" if family == "grid" else "[aligned] wrote"
    marked_consoles = [console for console in consoles if marker in console.read_text()]
    require(len(marked_consoles) == 1,
            f"expected exactly one result-writing console: {path.parent}")
    quiet_count = 0
    for node in nodes:
        label = node.rsplit(".", 1)[-1]
        pattern = (f"perf_{family}_{scale}_{model}_run{run_id}_{label}_"
                   "attempt*_quiet.log")
        logs = sorted((EXTENSION / "resource").glob(pattern))
        require(logs, f"missing quiet logs: {pattern}")
        passed = [log for log in logs if "QUIET_PASS" in log.read_text()]
        require(len(passed) == 1, f"successful quiet count: {pattern}")
        if world > 8:
            require(all("IB_QUIET_PASS" in log.read_text() for log in passed),
                    f"missing IB quiet: {pattern}")
        quiet_count += 1
    return len(consoles), quiet_count, env


def verify_grid(prereg_sha):
    sources = []
    console_logs = 0
    quiet_logs = 0
    for scale, world in SCALES:
        for model in MODELS:
            path = DATA / "contribution_grid_ratio_extension" / scale / model / "harness_result.json"
            result = json.loads(path.read_text())
            require(result["schema"] == "topk-contribution-grid-v1", f"grid schema: {path}")
            require(result["status"] == "PASS" and
                    result["measurement_status"] == "MEASURED_CUDA_EVENTS",
                    f"grid status: {path}")
            require(result["model"] == model and result["scale"] == scale and
                    result["world"] == world and result["run_id"] == 1,
                    f"grid identity: {path}")
            require(result["ratios"] == list(NEW_RATIOS), f"grid ratios: {path}")
            require(result["warmup"] == 25 and result["iters"] == 120,
                    f"grid protocol: {path}")
            require(result["numeric_gates"]["status"] == "PASS", f"grid numeric: {path}")
            require(result["training_or_convergence_claim"] is False, f"grid scope: {path}")
            require(len(result["rows"]) == 12, f"grid rows: {path}")
            consoles, quiets, env = check_output_identity(
                path, "grid", scale, world, model, 1, prereg_sha)
            console_logs += consoles
            quiet_logs += quiets
            require(env["SCRIPT_SHA256"] == sha(SCRIPTS_DIR / "probe_contribution_grid.py"),
                    f"grid script identity: {path}")
            for row in result["rows"]:
                label = f"{scale}/{model}/r={row['r']}/{row['arm']}"
                critical, indices = check_grid_phase(
                    row["total"], row["total_ms"], label)
                check_grid_phase(row["opt_only"], row["opt_only_ms"], label + "/opt")
                components = row["total"]["components_iter_by_rank"][str(critical)]
                names = tuple(row["components"])
                if row["arm"] == "d":
                    require(not names and row["components"] == {}, f"d split: {label}")
                else:
                    require(names, f"missing components: {label}")
                for name in names:
                    value = mean([components[index][name] for index in indices])
                    close(row["components"][name], value, f"component {name}: {label}")
                if names:
                    for index in indices:
                        residual = (row["total"]["ms_iter_by_rank"][str(critical)][index]
                                    - math.fsum(components[index].values()))
                        require(abs(residual) <= 0.05, f"component identity: {label}")
                require(row.get("optimizer_crosscheck", {}).get("pass", True),
                        f"optimizer crosscheck: {label}")
            by_key = {(row["r"], row["arm"]): row for row in result["rows"]}
            for ratio in NEW_RATIOS:
                totals = {arm: by_key[(ratio, arm)]["total_ms"] for arm in ARMS}
                previous = {"b": "a", "c": "b", "d": "c"}
                for arm, prior in previous.items():
                    close(by_key[(ratio, arm)]["saved_ms"], totals[prior] - totals[arm],
                          f"saved formula: {scale}/{model}/{ratio}/{arm}")
            sources.append({"family": "grid", "scale": scale, "model": model,
                            "path": str(path), "sha256": sha(path)})
    require(len(sources) == 9, "new grid source count")
    return sources, console_logs, quiet_logs


def verify_aligned(prereg_sha):
    sources = []
    per_run = {}
    console_logs = 0
    quiet_logs = 0
    memory_addendum = json.loads((EXTENSION / "validation_memory_addendum.json").read_text())
    allowed_script_hashes = {
        sha(SCRIPTS_DIR / "probe_aligned_target.py"),
        memory_addendum["previous_probe_aligned_target_sha256"],
    }
    require(memory_addendum["memsafe_probe_aligned_target_sha256"] in allowed_script_hashes,
            "memsafe aligned script identity")
    require(memory_addendum["timing_or_algorithm_changed"] is False,
            "unexpected aligned timing change")
    expected_arms = {
        "dense", "baseline", "baseline_aa", "fused_compact", "fused_aa",
        "reference_ours", "reference_aa", "candidate_sliced_serial",
        "candidate", "candidate_aa",
    }
    for scale, world in SCALES:
        for model in MODELS:
            for run_id in (1, 2, 3):
                path = (DATA / f"aligned_confirmation_{scale}_{model}_run{run_id}_r1_60_70" /
                        "harness_result.json")
                result = json.loads(path.read_text())
                require(result["schema"] == "tpi-aligned-contribution-probe-v2",
                        f"aligned schema: {path}")
                require(result["status"] == "PASS" and
                        result["measurement_status"] == "MEASURED_CUDA_EVENTS",
                        f"aligned status: {path}")
                require(result["model"] == model and result["scale"] == scale and
                        result["world"] == world and result["run_id"] == run_id,
                        f"aligned identity: {path}")
                require(result["ratios"] == list(NEW_RATIOS), f"aligned ratios: {path}")
                require(result["warmup"] == 25 and result["iters"] == 120,
                        f"aligned protocol: {path}")
                require(result["numeric_gates"]["status"] == "PASS", f"aligned numeric: {path}")
                require(result["training_or_convergence_claim"] is False,
                        f"aligned scope: {path}")
                require(len(result["rows"]) == 32, f"aligned rows: {path}")
                consoles, quiets, env = check_output_identity(
                    path, "aligned", scale, world, model, run_id, prereg_sha)
                console_logs += consoles
                quiet_logs += quiets
                require(env["SCRIPT_SHA256"] in allowed_script_hashes,
                        f"aligned script identity: {path}")
                row_map = {(row.get("r"), row["arm"]): row for row in result["rows"]}
                require({row["arm"] for row in result["rows"] if row.get("r") is not None}
                        == expected_arms, f"aligned arms: {path}")
                for anchor in ("dense_pre", "dense_post"):
                    row = next(row for row in result["rows"] if row["arm"] == anchor)
                    check_direct_phase(row["comm"], row["comm_ms"], f"{path}/{anchor}")
                for ratio in NEW_RATIOS:
                    for arm in expected_arms:
                        row = row_map[(ratio, arm)]
                        label = f"{scale}/{model}/run{run_id}/r={ratio}/{arm}"
                        check_direct_phase(row["comm"], row["comm_ms"], label + "/comm")
                        check_direct_phase(row["opt"], row["opt_ms"], label + "/opt")
                        check_direct_phase(row["total"], row["total_ms"], label + "/total")
                    candidate = row_map[(ratio, "candidate")]
                    candidate_aa = row_map[(ratio, "candidate_aa")]
                    reference = row_map[(ratio, "reference_ours")]
                    reference_aa = row_map[(ratio, "reference_aa")]
                    dense = row_map[(ratio, "dense")]
                    baseline = row_map[(ratio, "baseline")]
                    improvement = ((reference["total_ms"] - candidate["total_ms"]) /
                                   candidate["total_ms"])
                    aa = max(
                        abs(candidate["total_ms"] - candidate_aa["total_ms"]) /
                        candidate["total_ms"],
                        abs(reference["total_ms"] - reference_aa["total_ms"]) /
                        reference["total_ms"],
                    )
                    per_run[(scale, model, ratio, run_id)] = {
                        "dense": dense["total_ms"], "baseline": baseline["total_ms"],
                        "reference": reference["total_ms"], "candidate": candidate["total_ms"],
                        "improvement": improvement, "aa": aa,
                        "resolvable": improvement > aa,
                    }
                sources.append({"family": "aligned", "scale": scale, "model": model,
                                "run_id": run_id, "path": str(path), "sha256": sha(path)})
    require(len(sources) == 27 and len(per_run) == 81, "new aligned source count")
    return sources, per_run, console_logs, quiet_logs


def check_immutable():
    manifest = json.loads((EXTENSION / "pre_extension_manifest.json").read_text())
    count = 0
    for record in manifest["files"]:
        path = Path(record["path"])
        immutable = (record["path"].endswith("/harness_result.json") or
                     path.name in {"aligned_dp8_summary.json", "aligned_dp16_summary.json",
                                   "direct_total_speedup.data",
                                   "direct_total_speedup.png"})
        if immutable:
            require(sha(path) == record["sha256"], f"historical file changed: {path}")
            count += 1
    require(count == 40, f"immutable file count: {count}")
    return count


def aggregate_cells(per_run):
    cells = {}
    for scale, _ in SCALES:
        for model in MODELS:
            for ratio in NEW_RATIOS:
                runs = [per_run[(scale, model, ratio, run_id)] for run_id in (1, 2, 3)]
                dense = mean([run["dense"] for run in runs])
                baseline = mean([run["baseline"] for run in runs])
                reference = mean([run["reference"] for run in runs])
                candidate = mean([run["candidate"] for run in runs])
                cells[(scale, model, ratio)] = {
                    "dense_mean": dense, "baseline_mean": baseline,
                    "reference_mean": reference, "candidate_mean": candidate,
                    "baseline_speedup": dense / baseline, "ours_speedup": dense / candidate,
                    "ours_over_baseline_speedup": baseline / candidate,
                    "resolvable_runs": sum(run["resolvable"] for run in runs),
                }
    return cells


def check_summaries_and_merged_data(cells):
    ranges = {}
    for scale, _ in SCALES:
        summary_path = DATA / f"aligned_{scale}_ratio_extension_summary.json"
        summary = json.loads(summary_path.read_text())
        require(summary["status"] == "PASS" and len(summary["cells"]) == 9,
                f"extension summary: {summary_path}")
        require(len(summary["sources"]) == 9, f"extension summary sources: {summary_path}")
        for cell in summary["cells"]:
            expected = cells[(scale, cell["model"], cell["ratio"])]
            for name in ("dense_mean", "baseline_mean", "reference_mean", "candidate_mean",
                         "baseline_speedup", "ours_speedup", "ours_over_baseline_speedup"):
                close(cell[name], expected[name], f"summary {scale}/{cell['model']}/{cell['ratio']}/{name}")
            require(cell["resolvable_runs"] == expected["resolvable_runs"], "resolvable count")
        for model in MODELS:
            values = [cells[(scale, model, ratio)]["ours_speedup"] for ratio in NEW_RATIOS]
            ranges[f"{scale}/{model}"] = {"min": min(values), "max": max(values)}

    old_data_path = EXTENSION / "pre_update" / "direct_total_speedup_scales.data"
    new_data_path = MAIN_PIC / "direct_total_speedup_scales.data"
    old_data = json.loads(old_data_path.read_text())
    new_data = json.loads(new_data_path.read_text())
    require(new_data["schema"] == "tpi-direct-total-speedup-scales-v2", "merged direct schema")
    old_points = {}
    for scale, payload in old_data["scales"].items():
        for model in payload["models"]:
            for point in model["points"]:
                old_points[(scale, model["name"], point["ratio_percent"])] = point
    new_points = {}
    for scale, payload in new_data["scales"].items():
        require(len(payload["models"]) == 3, f"direct model count: {scale}")
        for model in payload["models"]:
            require([point["ratio_percent"] for point in model["points"]] ==
                    [1, 10, 20, 30, 40, 50, 60, 70], f"direct ratios: {scale}/{model['name']}")
            for point in model["points"]:
                new_points[(scale, model["name"], point["ratio_percent"])] = point
    require(len(old_points) == 45 and len(new_points) == 72, "merged direct point count")
    for key, old in old_points.items():
        new = new_points[key]
        for name in ("dense_ms", "baseline_ms", "ours_ms", "baseline_speedup", "ours_speedup"):
            close(new[name], old[name], f"historical direct point {key}/{name}")
    for scale, _ in SCALES:
        for model in MODELS:
            for ratio, percent in zip(NEW_RATIOS, NEW_RATIO_PERCENT):
                point = new_points[(scale, model, percent)]
                expected = cells[(scale, model, ratio)]
                for point_name, cell_name in (("dense_ms", "dense_mean"),
                                              ("baseline_ms", "baseline_mean"),
                                              ("ours_ms", "candidate_mean"),
                                              ("baseline_speedup", "baseline_speedup"),
                                              ("ours_speedup", "ours_speedup")):
                    close(point[point_name], expected[cell_name],
                          f"new direct point {scale}/{model}/{percent}/{point_name}")
    return ranges


def check_grid_merged_data():
    old_path = EXTENSION / "pre_update" / "contribution_grid.data"
    new_path = DATA / "contribution_grid" / "contribution_grid.data"
    old = json.loads(old_path.read_text())
    new = json.loads(new_path.read_text())
    require(new["schema"] == "topk-contribution-grid-figure-v2" and new["cell_count"] == 72,
            "merged grid metadata")
    require(new["job_count"] == 18 and len(new["sources"]) == 18, "merged grid jobs")
    old_values = {}
    for cell in old["cells"]:
        for row in cell["rows"]:
            for arm, values in row["arms"].items():
                old_values[(cell["model"], cell["scale"], row["ratio"], arm)] = values
    new_values = {}
    for cell in new["cells"]:
        require(len(cell["rows"]) == 8, f"merged grid ratios: {cell['model']}/{cell['scale']}")
        for row in cell["rows"]:
            for arm, values in row["arms"].items():
                new_values[(cell["model"], cell["scale"], row["ratio"], arm)] = values
    require(len(old_values) == 180 and len(new_values) == 288, "merged grid bar count")
    for key, old_arm in old_values.items():
        new_arm = new_values[key]
        close(new_arm["total_ms"], old_arm["total_ms"], f"historical grid bar {key}")
        require(new_arm["components"] == old_arm["components"], f"historical grid components {key}")
    for scale, _ in SCALES:
        for model in MODELS:
            raw_path = DATA / "contribution_grid_ratio_extension" / scale / model / "harness_result.json"
            raw = json.loads(raw_path.read_text())
            for row in raw["rows"]:
                plotted = new_values[(model, scale, row["r"], row["arm"])]
                close(plotted["total_ms"], row["total_ms"], "new grid plotted total")
                require(plotted["components"] == row["components"], "new grid plotted components")


def main():
    frozen_prereg = EXTENSION / "preregistration_as_run.json"
    prereg_sha = sha(frozen_prereg)
    immutable = check_immutable()
    grid_sources, grid_consoles, grid_quiets = verify_grid(prereg_sha)
    aligned_sources, per_run, aligned_consoles, aligned_quiets = verify_aligned(prereg_sha)
    cells = aggregate_cells(per_run)
    speedup_ranges = check_summaries_and_merged_data(cells)
    check_grid_merged_data()
    grid_figure = DATA / "contribution_grid" / "contribution_grid_speedup.png"
    direct_figure = MAIN_PIC / "direct_total_speedup_scales.png"
    require(grid_figure.is_file() and direct_figure.is_file(), "missing merged figure")
    resolvable = sum(cell["resolvable_runs"] == 3 for cell in cells.values())
    result = {
        "schema": "topk-ratio-extension-verification-v1",
        "status": "PASS",
        "new_formal_jobs": 36,
        "new_formal_cell_runs": 108,
        "grid": {
            "new_jobs": 9, "new_cells": 27, "new_bars": 108,
            "final_jobs": 18, "final_cells": 72, "final_bars": 288,
            "figure_data_sha256": sha(DATA / "contribution_grid" / "contribution_grid.data"),
            "figure_sha256": sha(grid_figure),
        },
        "aligned_direct_total": {
            "new_jobs": 27, "new_cell_runs": 81, "new_cells": 27,
            "all_new_cells_three_run_resolvable": resolvable == 27,
            "three_run_resolvable_cells": resolvable,
            "final_jobs": 54, "final_cell_runs": 216, "final_cells": 72,
            "figure_data_sha256": sha(MAIN_PIC / "direct_total_speedup_scales.data"),
            "figure_sha256": sha(direct_figure),
            "new_ours_speedup_ranges": speedup_ranges,
        },
        "historical_immutable_files_unchanged": immutable,
        "original_standalone_dp32_data_and_figure_unchanged": True,
        "formal_console_logs": grid_consoles + aligned_consoles,
        "successful_formal_quiet_logs": grid_quiets + aligned_quiets,
        "preregistration_as_run_sha256": prereg_sha,
        "sources": grid_sources + aligned_sources,
    }
    require(result["formal_console_logs"] == 84, "formal console total")
    require(result["successful_formal_quiet_logs"] == 84, "formal quiet total")
    DATA.mkdir(parents=True, exist_ok=True)
    output = DATA / "ratio_extension_verification.json"
    output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "sources"}, indent=1))
    print("wrote", output)


if __name__ == "__main__":
    main()
