#!/usr/bin/env python3
"""Plot available dp8 Top-k speedup and Top-k breakdown data on the DCU node.

This adapts the visual conventions of plot_aligned_ours_vs_baseline.py and
build_contribution_grid_figure.py to the data that currently exists in
TPI_DATA_ROOT:

- direct-total (probe_aligned_target.py): 3-run old-table results for
  llama/qwen and 3-run fine-table (stride-16) llama results; gpt direct run
  is incomplete and dp16/dp32 are not available on this single 8-DCU node.
- breakdown: the direct probe's baseline / fused_compact / reference_ours /
  candidate arms are the same cumulative a/b/c/d configuration used by the
  contribution-grid probe. Dedicated grid-probe jobs were not run (numeric
  smoke only), so the breakdown figure is derived from those direct arms.
- overlap-only probe (probe_writeback_overlap.py): complete llama/qwen/gpt
  run 1 with masked AdamW held fixed across writeback overlap arms.

All figures are static PNG/PDF/SVG; source numbers are also written to JSON
and CSV beside them. No GPU work is run.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from tpi_paths import DATA_ROOT
from judge_direct_target import DIRECT_TOTAL_SPEEDUP_TARGETS

MODELS = ("llama", "qwen", "gpt")
LABEL = {"llama": "Llama3-1B", "qwen": "Qwen3-0.6B", "gpt": "GPT-3-1.3B"}
RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5)

# Model colours follow TPI's plot_aligned_ours_vs_baseline.py; arm colours
# follow build_contribution_grid_figure.py. Both pass the palette checks
# except the light arm-a blue, which is paired with a legend and direct
# speedup labels / tabular CSV beside the figure.
MODEL_COLORS = {"llama": "#3478a8", "qwen": "#b46a32", "gpt": "#746185"}
ARM_COLORS = {"a": "#9ECAE1", "b": "#4292C6", "c": "#08519C", "d": "#D62728"}
ARM_KEYS = {"a": "baseline", "b": "fused_compact",
            "c": "reference_ours", "d": "candidate"}
ARM_LABELS = {
    "a": "(a) naive writeback",
    "b": "(b) fused optimizer",
    "c": "(c) pack/AR overlap",
    "d": "(d) optimizer/AR overlap",
}
TRANSITIONS = (
    ("fuse", "a", "b", "fused optimizer (a→b)"),
    ("pack_ar", "b", "c", "pack/AR overlap (b→c)"),
    ("opt_ar", "c", "d", "optimizer/AR overlap (c→d)"),
)
OVERLAP_ARMS = (
    ("wb_v1", "wb_v1: V1 twin, slice=2", "#4292C6", "o", "-"),
    ("wb_v2", "wb_v2: V2 concurrent twins, slice=2", "#08519C", "s", "--"),
    ("wb_prod_concurrent", "prod concurrent: writeback slice=2",
     "#D62728", "^", "-"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stats(values):
    values = [float(v) for v in values]
    return {"mean": float(np.mean(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "n": len(values)}


def load_direct(path, model, run_id=None):
    require(path.is_file(), f"missing direct result: {path}")
    doc = json.loads(path.read_text())
    require(doc.get("schema") == "tpi-aligned-contribution-probe-v2",
            f"unexpected schema: {path}")
    require(doc.get("status") == "PASS", f"run did not pass: {path}")
    require(doc.get("model") == model, f"model mismatch: {path}")
    require(doc.get("world") == 8 and doc.get("scale") == "dp8",
            f"expected dp8 world=8: {path}")
    require(doc.get("warmup") == 25 and doc.get("iters") == 120,
            f"protocol mismatch: {path}")
    require(doc.get("numeric_gates", {}).get("status") == "PASS",
            f"numeric gates failed: {path}")
    require(doc.get("measurement_status") == "MEASURED_CUDA_EVENTS",
            f"not formal timing: {path}")
    require(doc.get("ratios") == list(RATIOS), f"ratio mismatch: {path}")
    require(not doc.get("numeric_only") and not doc.get("smoke"),
            f"smoke result: {path}")
    if run_id is not None:
        require(doc.get("run_id") == run_id, f"run_id mismatch: {path}")
    rows = {}
    for row in doc["rows"]:
        if "arm" in row and "r" in row:
            key = (float(row["r"]), row["arm"])
            require(key not in rows, f"duplicate row {key}: {path}")
            rows[key] = row
    return doc, rows


def aggregate_direct(runs, label):
    """Aggregate one direct result set (list of (doc, rows))."""
    require(runs, f"no runs for {label}")
    ratios_out = {}
    for r in RATIOS:
        arms = {}
        run_totals = {}
        for short, arm in ARM_KEYS.items():
            totals = [rows[(r, arm)]["total_ms"] for _, rows in runs]
            run_totals[arm] = totals
            arms[arm] = stats(totals)
        speedups = [rows[(r, "baseline")]["total_ms"] /
                    rows[(r, "candidate")]["total_ms"] for _, rows in runs]
        saved = {}
        for name, prev_short, cur_short, _ in TRANSITIONS:
            prev = ARM_KEYS[prev_short]
            cur = ARM_KEYS[cur_short]
            saved[name] = stats([a - b for a, b in
                                 zip(run_totals[prev], run_totals[cur])])
        ratios_out[str(r)] = {
            "ratio": r,
            "arms": arms,
            "saved_ms": saved,
            "speedup_baseline_over_candidate": stats(speedups),
            "frozen_target": DIRECT_TOTAL_SPEEDUP_TARGETS[
                runs[0][0]["model"]][r],
        }
    return {
        "label": label,
        "model": runs[0][0]["model"],
        "n_runs": len(runs),
        "ratios": ratios_out,
    }


def load_all_direct():
    datasets = {}
    sources = []
    for model in ("llama", "qwen"):
        runs = []
        for run_id in (1, 2, 3):
            path = (DATA_ROOT /
                    f"aligned_confirmation_dp8_{model}_run{run_id}" /
                    "harness_result.json")
            doc, rows = load_direct(path, model, run_id)
            runs.append((doc, rows))
            sources.append({"dataset": f"{model}_old", "path": str(path),
                            "run_id": run_id})
        datasets[f"{model}_old"] = aggregate_direct(
            runs, f"{LABEL[model]} · old table (3-run mean)")
    fine_runs = []
    for run_id in (1, 2, 3):
        fine_path = (DATA_ROOT /
                     f"direct_finetable_dp8_llama_run{run_id}" /
                     "harness_result.json")
        doc, rows = load_direct(fine_path, "llama", run_id)
        fine_runs.append((doc, rows))
        sources.append({"dataset": "llama_fine", "path": str(fine_path),
                        "run_id": run_id})
    datasets["llama_fine"] = aggregate_direct(
        fine_runs, "Llama3-1B · fine table (3-run mean)")
    return datasets, sources


def load_overlap(model):
    path = (DATA_ROOT / f"writeback_overlap_dp8_{model}_run1" /
            "harness_result.json")
    require(path.is_file(), f"missing overlap result: {path}")
    doc = json.loads(path.read_text())
    require(doc.get("schema") == "tpi-writeback-overlap-probe-v1",
            f"unexpected schema: {path}")
    require(doc.get("status") == "PASS", f"overlap run failed: {path}")
    require(doc.get("model") == model and doc.get("scale") == "dp8",
            f"identity mismatch: {path}")
    require(doc.get("warmup") == 25 and doc.get("iters") == 120,
            f"protocol mismatch: {path}")
    require(doc.get("measurement_status") == "MEASURED_CUDA_EVENTS",
            f"not formal timing: {path}")
    require(doc.get("numeric_gates", {}).get("status") == "PASS",
            f"numeric gates failed: {path}")
    out = {}
    for r in RATIOS:
        key = str(r)
        require(key in doc["summary_by_ratio"], f"missing ratio {r}: {path}")
        cell = doc["summary_by_ratio"][key]
        out[key] = {
            "ratio": r,
            "naive_total_ms": cell["naive_total_ms"],
            "speedup_vs_naive": cell["speedup_vs_naive"],
            "arms_total_ms": cell["arms"],
        }
    return doc, out, path


def write_csv(path, records):
    require(records, f"no CSV records: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")
    ax.tick_params(axis="both", labelsize=8, colors="#333333")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.6, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def panel_label(ax, label):
    ax.annotate(label, xy=(0, 1), xycoords="axes fraction",
                xytext=(-22, 8), textcoords="offset points",
                fontsize=10, fontweight="bold", ha="left", va="bottom")


def load_a100_reference():
    path = DATA_ROOT / "a100_speedup_reference.csv"
    require(path.is_file(), f"missing DCU-adapted table: {path}")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    out = {}
    for row in rows:
        ratio = float(row["ratio"])
        require(ratio in RATIOS, f"unexpected ratio in {path}: {ratio}")
        speedup = float(row["speedup_vs_naive_topk"])
        baseline = float(row["baseline_mean_ms"])
        candidate = float(row["candidate_mean_ms"])
        require(abs(baseline / candidate - speedup) < 1e-4,
                f"speedup mismatch in {path} r={ratio}")
        out[str(ratio)] = {
            "ratio": ratio,
            "speedup_vs_naive_topk": speedup,
            "baseline_mean_ms": baseline,
            "candidate_mean_ms": candidate,
        }
    require(set(out) == {str(r) for r in RATIOS},
            f"incomplete ratio coverage in {path}")
    return out


def plot_speedup(datasets, a100_reference, outbase):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 12,
    })
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    x = np.array(RATIOS)

    old = datasets["llama_old"]
    original = np.array([
        old["ratios"][str(r)]["speedup_baseline_over_candidate"]["mean"]
        for r in RATIOS])
    fine = datasets["llama_fine"]
    adapted_y = np.array([
        fine["ratios"][str(r)]["speedup_baseline_over_candidate"]["mean"]
        for r in RATIOS])
    a100 = np.array([
        a100_reference[str(r)]["speedup_vs_naive_topk"] for r in RATIOS])

    ax.plot(x, original, color="#257de0", linestyle="-", marker="o",
            markersize=8.0, markeredgecolor="white", markeredgewidth=1.0,
            linewidth=2.2, zorder=3, label="Original code (DCU)")
    ax.plot(x, adapted_y, color="#D62728", linestyle="--", marker="s",
            markersize=8.0, markeredgecolor="white", markeredgewidth=1.0,
            linewidth=2.2, zorder=4, label="DCU adapted")
    ax.plot(x, a100, color="#7a7a7a", linestyle=":", marker="D",
            markersize=7.5, markerfacecolor="white", markeredgecolor="#7a7a7a",
            markeredgewidth=1.5, linewidth=2.0, zorder=2, label="A100")

    ax.set_title("Top-k speedup", fontsize=16, fontweight="bold",
                 color="#222222", pad=12)
    ax.set_xlabel("Retention ratio", fontsize=13)
    ax.set_ylabel("Speedup vs naive top-k (×)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(r * 100)}%" for r in RATIOS])
    ax.set_xlim(0.075, 0.525)
    lo = min(original.min(), adapted_y.min(), a100.min())
    hi = max(original.max(), adapted_y.max(), a100.max())
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")
    ax.tick_params(axis="both", labelsize=12, colors="#333333")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.7, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=11.5,
              handlelength=2.4, borderaxespad=0.8)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.89, bottom=0.14)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(f"{outbase}{suffix}", dpi=220, facecolor="white")
    plt.close(fig)

def plot_breakdown(datasets, outbase):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 9,
    })
    cols = [
        ("llama_old", "Llama3-1B · old table\n(3-run mean)"),
        ("qwen_old", "Qwen3-0.6B · old table\n(3-run mean)"),
        ("llama_fine", "Llama3-1B · fine table\n(3-run mean)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.6))
    xb = np.arange(len(RATIOS))
    group_w = 0.82
    bar_w = group_w / 4
    trans_w = group_w / 3

    for col, (key, title) in enumerate(cols):
        data = datasets[key]
        top = axes[0][col]
        bottom = axes[1][col]
        max_total = 0.0
        for i, r in enumerate(RATIOS):
            cell = data["ratios"][str(r)]
            group_top = 0.0
            for k, short in enumerate(("a", "b", "c", "d")):
                value = cell["arms"][ARM_KEYS[short]]["mean"]
                group_top = max(group_top, value)
                xbar = i + (k - 1.5) * bar_w
                top.bar(xbar, value, width=bar_w, color=ARM_COLORS[short],
                        edgecolor="white", linewidth=0.4, zorder=3)
            max_total = max(max_total, group_top)
            speedup = cell["speedup_baseline_over_candidate"]["mean"]
            top.text(i, group_top, f"{speedup:.2f}×",
                     ha="center", va="bottom", fontsize=6.8,
                     color="#222222", fontweight="bold")
        top.set_title(title, fontsize=10.5, fontweight="bold",
                      color="#222222", pad=6)
        top.set_xticks(xb)
        top.set_xticklabels([f"{int(r * 100)}%" for r in RATIOS])
        top.set_xlim(-0.55, len(RATIOS) - 0.45)
        top.set_ylim(0, max_total * 1.19)
        if col == 0:
            top.set_ylabel("direct total time (ms)")
        style_axes(top)

        vals = []
        for i, r in enumerate(RATIOS):
            cell = data["ratios"][str(r)]
            for k, (name, prev_short, cur_short, _) in enumerate(TRANSITIONS):
                saved = cell["saved_ms"][name]["mean"]
                vals.append(saved)
                xbar = i + (k - 1.0) * trans_w
                bottom.bar(xbar, saved, width=trans_w,
                           color=ARM_COLORS[cur_short],
                           edgecolor="white", linewidth=0.4, zorder=3)
        lo = min(0.0, min(vals))
        hi = max(0.0, max(vals))
        span = max(hi - lo, 1e-6)
        bottom.set_ylim(lo - 0.08 * span if lo < 0 else -0.05 * span,
                        hi + 0.10 * span)
        bottom.axhline(0.0, color="#555555", linewidth=0.8, zorder=4)
        bottom.set_xticks(xb)
        bottom.set_xticklabels([f"{int(r * 100)}%" for r in RATIOS])
        bottom.set_xlim(-0.55, len(RATIOS) - 0.45)
        bottom.set_xlabel("retention ratio r")
        if col == 0:
            bottom.set_ylabel("time saved vs previous arm (ms)\n"
                              "prev − next: positive = faster")
        style_axes(bottom)

    arm_handles = [
        Patch(facecolor=ARM_COLORS[short], edgecolor="white", linewidth=0.4,
              label=ARM_LABELS[short])
        for short in ("a", "b", "c", "d")
    ]
    trans_handles = [
        Patch(facecolor=ARM_COLORS[cur], edgecolor="white", linewidth=0.4,
              label=label)
        for _, _, cur, label in TRANSITIONS
    ]
    fig.legend(handles=arm_handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=False,
               fontsize=8.3, handlelength=1.3, columnspacing=1.4)
    fig.legend(handles=trans_handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.088), ncol=3, frameon=False,
               fontsize=8.0, handlelength=1.3, columnspacing=1.4)
    fig.suptitle("Top-k optimization speedup breakdown (dp8 direct-probe arms)",
                 fontsize=14, fontweight="bold", y=0.992)
    fig.text(0.5, 0.050,
             "Arms match the cumulative TPI contribution-grid configuration: "
             "(a) baseline; (b) compact emission + compact AdamW; "
             "(c) + V2 concurrent two-slice; (d) + aligned dense-range AdamW.",
             ha="center", va="bottom", fontsize=7.0, color="#333333")
    fig.text(0.5, 0.023,
             "Top: group labels = baseline/candidate speedup. Bottom: "
             "saved = previous arm total − next arm total (ms; positive = "
             "speedup); negative bars mean the added optimization slowed this arm. "
             "Dedicated grid jobs were not run; old-table and fine-table = 3-run means.",
             ha="center", va="bottom", fontsize=6.8, color="#333333")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.855, bottom=0.205,
                        wspace=0.23, hspace=0.35)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(f"{outbase}{suffix}", dpi=220, facecolor="white")
    plt.close(fig)


def plot_overlap(overlaps, outbase):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 9,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.4), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    x = np.array(RATIOS)
    for ax, model, panel in zip(axes, MODELS, "abc"):
        cell = overlaps[model]
        for arm, label, color, marker, linestyle in OVERLAP_ARMS:
            y = np.array([cell[str(r)]["speedup_vs_naive"][arm]
                          for r in RATIOS])
            ax.plot(x, y, color=color, marker=marker, linestyle=linestyle,
                    markersize=5.0, markeredgecolor="white",
                    markeredgewidth=0.6, linewidth=1.6, zorder=4,
                    label=label)
            if arm == "wb_prod_concurrent":
                ax.annotate(f"{y[-1]:.3f}×", xy=(x[-1], y[-1]),
                            xytext=(6, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=7.3,
                            color="#333333", zorder=6)
        ax.axhline(1.0, color="#888888", linestyle="--", linewidth=0.9,
                   zorder=1)
        ax.set_title(f"{LABEL[model]} · dp8", fontsize=11,
                     fontweight="bold", color="#222222", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(r * 100)}%" for r in RATIOS])
        ax.set_xlim(0.07, 0.59)
        ax.set_ylim(0.980, 1.026)
        ax.set_xlabel("retention ratio r")
        if model == "llama":
            ax.set_ylabel("speedup over naive writeback (×)")
        style_axes(ax)
        panel_label(ax, f"({panel})")

    handles = [Line2D([0], [0], color=color, marker=marker,
                      linestyle=linestyle, linewidth=1.6, markersize=5.0,
                      markeredgecolor="white", label=label)
               for _, label, color, marker, linestyle in OVERLAP_ARMS]
    handles.append(Line2D([0], [0], color="#888888", linestyle="--",
                          linewidth=0.9, label="Parity with naive (1.0×)"))
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=False,
               fontsize=7.7, handlelength=2.0, columnspacing=1.4)
    fig.suptitle("Overlap-only writeback variants with masked AdamW fixed (dp8)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.text(0.5, 0.130,
             "Speedup = naive total_ms / arm total_ms; run 1, warmup 25 / iters 120, "
             "trim 1/6, rank-MAX, 5 s cooldown between phases.",
             ha="center", va="bottom", fontsize=7.0, color="#333333")
    fig.text(0.5, 0.082,
             "Production concurrent peaks at 1.017× (r=0.5); wb_v1/v2 are ≤1.005× "
             "and slightly regress at low ratios because AR splitting/twin overhead "
             "exceeds gather/scatter savings.",
             ha="center", va="bottom", fontsize=7.0, color="#333333")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.745, bottom=0.235)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(f"{outbase}{suffix}", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    figdir = DATA_ROOT / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    datasets, sources = load_all_direct()
    a100_reference = load_a100_reference()
    overlaps = {}
    overlap_sources = []
    for model in MODELS:
        _, cells, path = load_overlap(model)
        overlaps[model] = cells
        overlap_sources.append({"model": model, "path": str(path)})

    # data payloads and flat CSVs
    old = datasets["llama_old"]
    fine = datasets["llama_fine"]
    original_speedup = [
        old["ratios"][str(r)]["speedup_baseline_over_candidate"]["mean"]
        for r in RATIOS]
    original_baseline = [
        old["ratios"][str(r)]["arms"]["baseline"]["mean"] for r in RATIOS]
    original_candidate = [
        old["ratios"][str(r)]["arms"]["candidate"]["mean"] for r in RATIOS]
    adapted_speedup = [
        fine["ratios"][str(r)]["speedup_baseline_over_candidate"]["mean"]
        for r in RATIOS]
    adapted_baseline = [
        fine["ratios"][str(r)]["arms"]["baseline"]["mean"] for r in RATIOS]
    adapted_candidate = [
        fine["ratios"][str(r)]["arms"]["candidate"]["mean"] for r in RATIOS]
    a100_speedup = [a100_reference[str(r)]["speedup_vs_naive_topk"]
                    for r in RATIOS]
    a100_baseline = [a100_reference[str(r)]["baseline_mean_ms"]
                     for r in RATIOS]
    a100_candidate = [a100_reference[str(r)]["candidate_mean_ms"]
                      for r in RATIOS]
    speedup_payload = {
        "schema": "tpi-topk-speedup-dp8-figure-v3",
        "status": "PASS",
        "scope": "Llama3-1B dp8 three-line Top-k speedup figure",
        "ratios": list(RATIOS),
        "series_order": ["original_code_dcu", "dcu_adapted", "a100"],
        "series": {
            "original_code_dcu": {
                "label": "Original code (DCU)",
                "speedup": original_speedup,
                "baseline_mean_ms": original_baseline,
                "candidate_mean_ms": original_candidate,
                "source_datasets": ["llama_old"],
            },
            "dcu_adapted": {
                "label": "DCU adapted",
                "speedup": adapted_speedup,
                "baseline_mean_ms": adapted_baseline,
                "candidate_mean_ms": adapted_candidate,
                "source_datasets": ["llama_fine"],
            },
            "a100": {
                "label": "A100",
                "speedup": a100_speedup,
                "baseline_mean_ms": a100_baseline,
                "candidate_mean_ms": a100_candidate,
                "source_table": str(DATA_ROOT / "a100_speedup_reference.csv"),
            },
        },
        "sources": sources,
    }
    speedup_rows = []
    for ratio, speedup, baseline, candidate in zip(
            RATIOS, original_speedup, original_baseline, original_candidate):
        speedup_rows.append({
            "series": "original_code_dcu", "ratio": ratio,
            "speedup": speedup, "baseline_mean_ms": baseline,
            "candidate_mean_ms": candidate,
        })
    for ratio, speedup, baseline, candidate in zip(
            RATIOS, adapted_speedup, adapted_baseline, adapted_candidate):
        speedup_rows.append({
            "series": "dcu_adapted", "ratio": ratio,
            "speedup": speedup, "baseline_mean_ms": baseline,
            "candidate_mean_ms": candidate,
        })
    for ratio, speedup, baseline, candidate in zip(
            RATIOS, a100_speedup, a100_baseline, a100_candidate):
        speedup_rows.append({
            "series": "a100", "ratio": ratio,
            "speedup": speedup, "baseline_mean_ms": baseline,
            "candidate_mean_ms": candidate,
        })
    (figdir / "topk_speedup_dp8.data.json").write_text(
        json.dumps(speedup_payload, indent=1) + "\n")
    write_csv(figdir / "topk_speedup_dp8.csv", speedup_rows)

    breakdown_payload = {
        "schema": "tpi-topk-speedup-breakdown-dp8-figure-v1",
        "status": "PASS",
        "scope": "direct-probe arms mapped to contribution-grid a/b/c/d",
        "arm_map": ARM_KEYS,
        "ratios": list(RATIOS),
        "datasets": datasets,
        "sources": sources,
    }
    breakdown_rows = []
    for key, data in datasets.items():
        for r in RATIOS:
            cell = data["ratios"][str(r)]
            saved = cell["saved_ms"]
            breakdown_rows.append({
                "dataset": key, "ratio": r,
                **{f"{short}_ms": cell["arms"][ARM_KEYS[short]]["mean"]
                   for short in ("a", "b", "c", "d")},
                "saved_fuse_ms": saved["fuse"]["mean"],
                "saved_pack_ar_ms": saved["pack_ar"]["mean"],
                "saved_opt_ar_ms": saved["opt_ar"]["mean"],
                "speedup": cell["speedup_baseline_over_candidate"]["mean"],
            })
    (figdir / "topk_speedup_breakdown_dp8.data.json").write_text(
        json.dumps(breakdown_payload, indent=1) + "\n")
    write_csv(figdir / "topk_speedup_breakdown_dp8.csv", breakdown_rows)

    overlap_payload = {
        "schema": "tpi-topk-overlap-only-dp8-figure-v1",
        "status": "PASS",
        "scope": "overlap-only writeback probe with masked AdamW fixed",
        "ratios": list(RATIOS),
        "models": overlaps,
        "sources": overlap_sources,
    }
    overlap_rows = []
    for model in MODELS:
        for r in RATIOS:
            cell = overlaps[model][str(r)]
            overlap_rows.append({
                "model": model, "ratio": r,
                "naive_total_ms": cell["naive_total_ms"],
                **{f"{arm}_total_ms": cell["arms_total_ms"][arm]
                   for arm, *_ in OVERLAP_ARMS},
                **{f"{arm}_speedup": cell["speedup_vs_naive"][arm]
                   for arm, *_ in OVERLAP_ARMS},
            })
    (figdir / "topk_overlap_only_speedup_dp8.data.json").write_text(
        json.dumps(overlap_payload, indent=1) + "\n")
    write_csv(figdir / "topk_overlap_only_speedup_dp8.csv", overlap_rows)

    plot_speedup(datasets, a100_reference, figdir / "topk_speedup_dp8")
    plot_breakdown(datasets, figdir / "topk_speedup_breakdown_dp8")
    plot_overlap(overlaps, figdir / "topk_overlap_only_speedup_dp8")
    print(json.dumps({
        "status": "PASS",
        "figures": [
            str(figdir / f"{name}{suffix}")
            for name in ("topk_speedup_dp8", "topk_speedup_breakdown_dp8",
                         "topk_overlap_only_speedup_dp8")
            for suffix in (".png", ".pdf", ".svg")
        ],
        "data": [
            str(figdir / name) for name in (
                "topk_speedup_dp8.data.json",
                "topk_speedup_breakdown_dp8.data.json",
                "topk_overlap_only_speedup_dp8.data.json",
                "topk_speedup_dp8.csv",
                "topk_speedup_breakdown_dp8.csv",
                "topk_overlap_only_speedup_dp8.csv",
            )
        ],
    }, indent=1))


if __name__ == "__main__":
    main()
