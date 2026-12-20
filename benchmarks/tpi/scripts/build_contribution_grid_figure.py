#!/usr/bin/env python3
"""Validate historical plus incremental cells and render the nine-panel grid."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from tpi_paths import DATA_ROOT as TPI_DATA_ROOT

DATA_ROOT = TPI_DATA_ROOT / "contribution_grid"
EXTENSION_ROOT = TPI_DATA_ROOT / "contribution_grid_ratio_extension"
MODELS = (("llama", "Llama3-1B"), ("qwen", "Qwen3-0.6B"), ("gpt", "GPT-3-1.3B"))
SCALES = (("dp8", 8), ("dp16", 16), ("dp32", 32))
ORIGINAL_RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5)
EXTENSION_RATIOS = (0.01, 0.6, 0.7)
RATIOS = tuple(sorted(ORIGINAL_RATIOS + EXTENSION_RATIOS))
ARMS = ("a", "b", "c", "d")
ARM_LABELS = {
    "a": "(a) naive",
    "b": "(b) fused optimizer",
    "c": "(c) pack/AR overlap",
    "d": "(d) optimizer/AR overlap",
}
COLORS = {"a": "#9ECAE1", "b": "#4292C6", "c": "#08519C", "d": "#D62728"}
EXPECTED_WORLD = dict(SCALES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_job(scale, world, model, path, expected_ratios):
    require(path.is_file(), f"missing formal result: {path}")
    result = json.loads(path.read_text())
    require(result["schema"] == "topk-contribution-grid-v1", f"schema: {path}")
    require(result["status"] == "PASS", f"status: {path}")
    require(result["measurement_status"] == "MEASURED_CUDA_EVENTS",
            f"not formal performance data: {path}")
    require(result["world"] == world, f"world mismatch: {path}")
    require(result["model"] == model and result["scale"] == scale,
            f"cell identity mismatch: {path}")
    require(result["warmup"] == 25 and result["iters"] == 120,
            f"timing protocol mismatch: {path}")
    require(result["numeric_gates"]["status"] == "PASS",
            f"numeric gate failed: {path}")
    require(result["training_or_convergence_claim"] is False,
            f"scope mismatch: {path}")
    require(result["ratios"] == list(expected_ratios), f"ratio grid mismatch: {path}")
    rows = result["rows"]
    require(len(rows) == 4 * len(expected_ratios), f"wrong row count: {path}")
    row_map = {(row["r"], row["arm"]): row for row in rows}
    require(len(row_map) == len(rows), f"duplicate rows: {path}")
    output_rows = []
    for ratio in expected_ratios:
        arms = {}
        for arm in ARMS:
            row = row_map[(ratio, arm)]
            require(len(row["total"]["trim_iteration_indices"]) == 80,
                    f"trim count: {path} r={ratio} arm={arm}")
            require(row["opt_only"]["total_ms"] > 0 and row["total_ms"] > 0,
                    f"nonpositive timing: {path} r={ratio} arm={arm}")
            require(row.get("optimizer_crosscheck", {}).get("pass", True),
                    f"optimizer crosscheck: {path} r={ratio} arm={arm}")
            components = row["components"]
            if arm == "d":
                require(components == {}, f"d must not split comm/non-comm: {path}")
            else:
                require(components, f"missing components: {path} r={ratio} arm={arm}")
                residual = row["total_ms"] - math.fsum(components.values())
                require(abs(residual) < 0.05,
                        f"component identity: {path} r={ratio} arm={arm} {residual}")
            arms[arm] = {
                "total_ms": row["total_ms"],
                "opt_only_ms": row["opt_only_ms"],
                "components": components,
                "critical_rank": row["total"]["critical_rank"],
                "saved_ms": row.get("saved_ms"),
                "saved_pct_of_previous": row.get("saved_pct_of_previous"),
                "saved_pct_of_naive": row.get("saved_pct_of_naive"),
            }
        require(math.isclose(arms["b"]["saved_ms"],
                             arms["a"]["total_ms"] - arms["b"]["total_ms"],
                             abs_tol=1e-6), f"b saved formula: {path} r={ratio}")
        require(math.isclose(arms["c"]["saved_ms"],
                             arms["b"]["total_ms"] - arms["c"]["total_ms"],
                             abs_tol=1e-6), f"c saved formula: {path} r={ratio}")
        require(math.isclose(arms["d"]["saved_ms"],
                             arms["c"]["total_ms"] - arms["d"]["total_ms"],
                             abs_tol=1e-6), f"d saved formula: {path} r={ratio}")
        output_rows.append({"ratio": ratio, "arms": arms})
    source = {
        "model": model, "scale": scale, "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "script_sha256": result["script_sha256"],
        "max_memory_allocated_gib_rank_max": result["max_memory_allocated_gib_rank_max"],
    }
    return output_rows, source


def load_and_validate():
    cells = []
    sources = []
    for scale, world in SCALES:
        for model, label in MODELS:
            original_path = DATA_ROOT / scale / model / "harness_result.json"
            extension_path = EXTENSION_ROOT / scale / model / "harness_result.json"
            original_rows, original_source = load_job(
                scale, world, model, original_path, ORIGINAL_RATIOS)
            extension_rows, extension_source = load_job(
                scale, world, model, extension_path, EXTENSION_RATIOS)
            rows = sorted(original_rows + extension_rows, key=lambda row: row["ratio"])
            require([row["ratio"] for row in rows] == list(RATIOS),
                    f"merged ratio mismatch: {scale} {model}")
            cells.append({"model": model, "label": label, "scale": scale, "rows": rows})
            sources.extend((original_source, extension_source))
    require(len(cells) == 9 and len(sources) == 18, "expected 18 jobs")
    require(sum(len(cell["rows"]) for cell in cells) == 72, "expected 72 cells")
    return cells, sources


def draw_cell(ax, cell):
    group_width = 0.82
    bar_width = group_width / 4
    ratios = [row["ratio"] for row in cell["rows"]]
    for group_index, row in enumerate(cell["rows"]):
        for arm_index, arm in enumerate(ARMS):
            x = group_index + (arm_index - 1.5) * bar_width
            ax.bar(x, row["arms"][arm]["total_ms"], width=bar_width,
                   color=COLORS[arm], edgecolor="none", zorder=3)
    ax.set_title(f"{cell['label']} | {cell['scale'].upper()}", fontsize=12, weight="bold")
    ax.set_xticks(range(len(ratios)), [f"{int(ratio * 100)}%" for ratio in ratios])
    ax.set_xlim(-0.55, len(ratios) - 0.45)
    ax.grid(axis="y", color="#D8DEE6", linewidth=0.6, alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)


def render(cells, sources):
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    output_data = DATA_ROOT / "contribution_grid.data"
    payload = {
        "schema": "topk-contribution-grid-figure-v2",
        "status": "PASS",
        "cell_count": 72,
        "job_count": 18,
        "ratios": list(RATIOS),
        "protocol": {
            "warmup": 25, "iters": 120,
            "trim": "remove lowest/highest 1/6, mean middle 80 samples",
            "bar_order": ARMS,
            "within_group_gap": 0,
        },
        "ratio_extension": {
            "new_ratios": list(EXTENSION_RATIOS),
            "new_jobs": 9,
            "new_cells": 27,
            "raw_root": str(EXTENSION_ROOT),
            "preregistration": str(TPI_DATA_ROOT / "ratio_extension_preregistration.json"),
        },
        "models": [{"name": name, "label": label} for name, label in MODELS],
        "scales": [name for name, _ in SCALES],
        "cells": cells,
        "sources": sources,
    }
    output_data.write_text(json.dumps(payload, indent=1) + "\n")

    by_cell = {(cell["model"], cell["scale"]): cell for cell in cells}
    figures = DATA_ROOT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), sharey="row")
    for row_index, (model, _) in enumerate(MODELS):
        for col_index, (scale, _) in enumerate(SCALES):
            ax = axes[row_index][col_index]
            draw_cell(ax, by_cell[(model, scale)])
            if col_index == 0:
                ax.set_ylabel("direct total time (ms)", fontsize=10)
            if row_index == 2:
                ax.set_xlabel("retention ratio", fontsize=10)
    handles = [Patch(facecolor=COLORS[arm], label=ARM_LABELS[arm]) for arm in ARMS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=4, frameon=False, fontsize=11)
    fig.suptitle("Top-k Optimization Across Models and Data-Parallel Scales",
                 fontsize=17, weight="bold", y=0.995)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.88, bottom=0.07,
                        wspace=0.16, hspace=0.30)
    combined = DATA_ROOT / "contribution_grid_speedup.png"
    fig.savefig(combined, dpi=220, facecolor="white")
    plt.close(fig)

    for cell in cells:
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        draw_cell(ax, cell)
        ax.set_title("")
        ax.set_ylabel("direct total time (ms)", fontsize=10)
        ax.set_xlabel("retention ratio", fontsize=10)
        ax.set_ylim(0, max(row["arms"]["a"]["total_ms"] for row in cell["rows"]) * 1.12)
        fig.suptitle(f"{cell['label']} | {cell['scale'].upper()}",
                     fontsize=14, weight="bold", y=0.97)
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.86),
                   ncol=2, frameon=False, fontsize=9)
        fig.subplots_adjust(left=0.12, right=0.97, top=0.68, bottom=0.14)
        output = figures / f"contribution_grid_{cell['model']}_{cell['scale']}.png"
        fig.savefig(output, dpi=200, facecolor="white")
        plt.close(fig)
    print("validated 72 cells / 18 jobs / 288 bars")
    print(f"wrote {output_data}")
    print(f"wrote {combined}")
    print(f"wrote nine individual panels under {figures}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if args.render_only:
        payload = json.loads((DATA_ROOT / "contribution_grid.data").read_text())
        require(payload["schema"] == "topk-contribution-grid-figure-v2", "bad data schema")
        cells, sources = payload["cells"], payload["sources"]
        require(len(cells) == 9 and payload["cell_count"] == 72, "bad cell count")
        require(len(sources) == 18 and payload["job_count"] == 18, "bad job count")
    else:
        cells, sources = load_and_validate()
    render(cells, sources)


if __name__ == "__main__":
    main()
