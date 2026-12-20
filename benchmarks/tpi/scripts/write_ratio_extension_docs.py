#!/usr/bin/env python3
"""Write the verified ratio-extension result documents and completion metadata."""
import datetime
import hashlib
import json
from pathlib import Path

from tpi_paths import DATA_ROOT, MAIN_PIC_DIR

DATA = DATA_ROOT
MAIN_PIC = MAIN_PIC_DIR
MODELS = (("llama", "Llama3-1B"), ("qwen", "Qwen3-0.6B"), ("gpt", "GPT-3-1.3B"))
SCALES = ("dp8", "dp16", "dp32")
RATIOS = (0.01, 0.6, 0.7)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    verification = json.loads((DATA / "ratio_extension_verification.json").read_text())
    render = json.loads((DATA / "ratio_extension_render_verification.json").read_text())
    assert verification["status"] == "PASS" and render["status"] == "PASS"
    summaries = {
        scale: json.loads((DATA / f"aligned_{scale}_ratio_extension_summary.json").read_text())
        for scale in SCALES
    }
    direct_rows = []
    reduction_rows = []
    for scale in SCALES:
        cells = summaries[scale]["cells"]
        for model, label in MODELS:
            selected = {cell["ratio"]: cell for cell in cells if cell["model"] == model}
            speedups = [selected[ratio]["ours_speedup"] for ratio in RATIOS]
            resolvable = sum(selected[ratio]["resolvable_runs"] == 3 for ratio in RATIOS)
            direct_rows.append((scale, label, speedups, resolvable))
            grid_path = DATA / "contribution_grid_ratio_extension" / scale / model / "harness_result.json"
            grid = json.loads(grid_path.read_text())
            rows = {(row["r"], row["arm"]): row for row in grid["rows"]}
            reductions = [100 * (rows[(ratio, "a")]["total_ms"] - rows[(ratio, "d")]["total_ms"])
                          / rows[(ratio, "a")]["total_ms"] for ratio in RATIOS]
            reduction_rows.append((scale, label, reductions))

    direct_table = ["| scale | model | ours speedup @1% | @60% | @70% | three-run resolvable cells |",
                    "|---|---|---:|---:|---:|---:|"]
    for scale, label, values, resolvable in direct_rows:
        direct_table.append(f"| {scale.upper()} | {label} | {values[0]:.3f}× | "
                            f"{values[1]:.3f}× | {values[2]:.3f}× | {resolvable}/3 |")
    grid_table = ["| scale | model | direct-total reduction @1% | @60% | @70% |",
                  "|---|---|---:|---:|---:|"]
    for scale, label, values in reduction_rows:
        grid_table.append(f"| {scale.upper()} | {label} | {values[0]:.2f}% | "
                          f"{values[1]:.2f}% | {values[2]:.2f}% |")

    common = """Both studies are native single-flat-bucket FP32 communication+optimizer microbenchmarks with real model `abs_m` supports. They are not full training-step, convergence, accuracy or production-adoption measurements. The x axis is **retention ratio**, not the sparsity complement.
"""
    direct_doc = f"""# Direct-total speedup across DP scales and retention ratios

{common}
## Updated deliverables

- `direct_total_speedup_scales.png` and `direct_total_speedup_scales.data` now contain **72 model/scale/ratio cells**: three models × three scales × eight retention ratios (1%, 10%, 20%, 30%, 40%, 50%, 60%, 70%).
- The 1%/60%/70% extension adds **27 independent jobs, 81 cell-runs and 27 three-run cells**. Together with the historical runs, the figure is based on **54 independent jobs and 216 cell-runs**.
- Every cell uses warmup 25 and 120 timed iterations. Each run is the rank-MAX of per-rank arithmetic means over `sorted[15:105]`; plotted times are arithmetic means over three independent runs. Speedup is `dense_total_ms_mean / scheme_total_ms_mean`.
- Historical 10%–50% points are unchanged. The standalone `direct_total_speedup.data` and `.png` also remain unchanged.

## New direct-total results

{chr(10).join(direct_table)}

The resolvability column reports whether all three runs have candidate/reference improvement greater than same-run A/A; it is not a claim that every speedup exceeds 1×.

## Evidence and reproduction

- New raw runs: `data/aligned_confirmation_<scale>_<model>_run<id>_r1_60_70/`.
- New summaries: `data/aligned_<scale>_ratio_extension_summary.json` and `aligned_<scale>_ratio_extension_cell_summary.csv` in the same directory.
- Full protocol: `data/ratio_extension_preregistration.json`; as-run frozen copy: `data/ratio_extension/preregistration_as_run.json`.
- Independent raw-sample verification: `data/ratio_extension_verification.json`; deterministic rendering: `data/ratio_extension_render_verification.json`.
- Validation-only memory addendum and hash-checked diff: `data/ratio_extension/validation_memory_addendum.json` and `.diff`.

```bash
python3 -I -B benchmarks/tpi/scripts/summarize_aligned_scale.py dp8 --ratio-extension
python3 -I -B benchmarks/tpi/scripts/summarize_aligned_scale.py dp16 --ratio-extension
python3 -I -B benchmarks/tpi/scripts/summarize_aligned_scale.py dp32 --ratio-extension
python3 -I -B "$TPI_MAIN_PIC_DIR/direct_total_speedup_scales_plot.py"
python3 -I -B benchmarks/tpi/scripts/verify_ratio_extension.py
```
"""
    MAIN_PIC.mkdir(parents=True, exist_ok=True)
    (MAIN_PIC / "direct_total_speedup_scales.md").write_text(direct_doc)

    grid_doc = f"""# Four-arm contribution grid across models, scales and retention ratios

{common}
## Updated deliverables

- `contribution_grid_speedup.png` and `contribution_grid.data` now contain **72 cells and 288 bars**: three models × three scales × eight ratios × four arms.
- The 1%/60%/70% extension adds **9 jobs, 27 cells and 108 bars** to the unchanged historical 45 cells.
- Every cell uses warmup 25 and 120 timed iterations, discards the lowest and highest 20 samples, and averages the middle 80. The critical rank is selected by trimmed total mean; components reuse that rank and trim indices.
- Arms remain `(a) naive`, `(b) fused optimizer`, `(c) pack/AR overlap`, and `(d) optimizer/AR overlap`. Arms a–c are blue and d is red; bars within a ratio have zero spacing and ratio groups are separated. Arm d retains only mixed total and saved time, never a comm/non-comm split.

## New a→d direct-total reduction

{chr(10).join(grid_table)}

These percentages are `(T_a-T_d)/T_a` for the same model/scale/ratio job. Full per-arm times, components and saved values are in `contribution_grid.data`.

## Evidence and reproduction

- Historical raw jobs: `contribution_grid/<scale>/<model>/`; new raw jobs: `contribution_grid_ratio_extension/<scale>/<model>/`.
- Preregistration: `../ratio_extension_preregistration.json`; independent verification: `../ratio_extension_verification.json`.
- The verifier recomputes every rank's 120 samples, trim indices, critical rank, component means and saved-time identities. It also checks 18 final jobs, 72 final cells, 288 bars and all historical immutable hashes.

```bash
python3 -I -B benchmarks/tpi/scripts/build_contribution_grid_figure.py
python3 -I -B benchmarks/tpi/scripts/verify_ratio_extension.py
```
"""
    (DATA / "contribution_grid").mkdir(parents=True, exist_ok=True)
    (DATA / "contribution_grid" / "README.md").write_text(grid_doc)

    results_doc = f"""# Verified 1%/60%/70% ratio-extension results

{common}
## Completion

- **36 new formal jobs and 108 new cell-runs** completed and independently verified: 9 contribution-grid jobs plus 27 aligned direct-total jobs.
- Both composite figures now contain **72 cells**. Grid has 18 total jobs and 288 bars; direct-total has 54 total jobs and 216 cell-runs.
- Verification: `{verification['status']}`; deterministic rendering: `{render['status']}` over {render['deterministic_files']} figure/data files.
- Historical immutable files unchanged: {verification['historical_immutable_files_unchanged']}; original standalone DP32 data and figure unchanged: {str(verification['original_standalone_dp32_data_and_figure_unchanged']).lower()}.
- Formal console logs: {verification['formal_console_logs']}; successful formal quiet/IB records: {verification['successful_formal_quiet_logs']}.

## Direct-total speedup over dense

{chr(10).join(direct_table)}

## Four-arm a→d direct-total reduction

{chr(10).join(grid_table)}

## Execution notes

The frozen SGA tree and job launchers were reused. Multi-node jobs were serialized to avoid shared-IB contamination; independent DP8 jobs ran on disjoint nodes. Every formal job passed the sustained quiet gate and multi-node jobs also passed zero-delta IB checks.

## Authoritative machine-readable evidence

- `ratio_extension_verification.json`
- `ratio_extension_render_verification.json`
- `ratio_extension_preregistration.json`
- `contribution_grid/contribution_grid.data`
- `$TPI_MAIN_PIC_DIR/direct_total_speedup_scales.data`
"""
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "ratio_extension_results.md").write_text(results_doc)

    prereg_path = DATA / "ratio_extension_preregistration.json"
    prereg = json.loads(prereg_path.read_text())
    prereg["status"] = "COMPLETE_36_FORMAL_JOBS_VERIFIED"
    prereg["completion"] = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "new_formal_jobs": 36,
        "new_formal_cell_runs": 108,
        "grid_new_cells": 27,
        "direct_new_cell_runs": 81,
        "direct_new_cells": 27,
        "final_grid_cells": 72,
        "final_direct_cells": 72,
        "direct_three_run_resolvable_cells": verification["aligned_direct_total"]["three_run_resolvable_cells"],
        "historical_immutable_files_unchanged": verification["historical_immutable_files_unchanged"],
        "original_standalone_dp32_unchanged": True,
        "verification": "ratio_extension_verification.json",
        "render_verification": "ratio_extension_render_verification.json",
        "results_document": "ratio_extension_results.md",
        "grid_data_sha256": verification["grid"]["figure_data_sha256"],
        "grid_figure_sha256": verification["grid"]["figure_sha256"],
        "direct_data_sha256": verification["aligned_direct_total"]["figure_data_sha256"],
        "direct_figure_sha256": verification["aligned_direct_total"]["figure_sha256"],
        "validation_memory_addendum": "ratio_extension/validation_memory_addendum.json",
    }
    prereg_path.write_text(json.dumps(prereg, indent=1) + "\n")
    print("wrote", MAIN_PIC / "direct_total_speedup_scales.md")
    print("wrote", DATA / "contribution_grid" / "README.md")
    print("wrote", DATA / "ratio_extension_results.md")
    print("updated", prereg_path)


if __name__ == "__main__":
    main()
