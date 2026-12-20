#!/usr/bin/env python3
"""Render the aligned direct-total and optimizer-only reference figure.

Measurements come from the nine three-run confirmation jobs. Curves and bars
show means of run-level trimmed summaries. Direct-total and staged
optimizer-only panels are shown separately so component costs cannot be
hidden by the total. No GPU work is run.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.legend_handler import HandlerPatch

from audit_panel_alignment import require_matplotlib_panel_alignment
from tpi_paths import DATA_ROOT, TPI_ROOT


BASE = TPI_ROOT
MODELS = ("llama", "qwen", "gpt")
LABEL = {"llama": "Llama3-1B", "qwen": "Qwen3-0.6B", "gpt": "GPT-3-1.3B"}
COLORS = {"llama": "#3478a8", "qwen": "#b46a32", "gpt": "#746185"}
RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5)
MARK = {"ours": ("-", "o"), "baseline": ("--", "s")}
RAW_ARM = {"dense": "dense", "baseline": "baseline",
           "reference_v2": "reference_ours", "ours": "candidate"}
VERDICT_SHA256 = "10116d1eb32e1820e82e3760fad07a613d2de72b2c17247887eb1fa620325cc9"
RUN_CSV_SHA256 = "9986a239f087e0a6f28cc49b9ff7e1c5344d630c6717a5e4a70e087549e814c0"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    values = np.asarray(values, dtype=float)
    if values.size != 3 or not np.isfinite(values).all():
        raise ValueError(f"expected three finite independent runs: {values}")
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "min": float(values.min()), "max": float(values.max())}


def write_csv(path, records):
    if not records:
        raise ValueError(f"no records for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_evidence(verdict_path, run_csv_path):
    if sha256(verdict_path) != VERDICT_SHA256:
        raise ValueError("aligned confirmation verdict hash changed")
    if sha256(run_csv_path) != RUN_CSV_SHA256:
        raise ValueError("aligned 45-run CSV hash changed")
    verdict = json.loads(verdict_path.read_text())
    if verdict["schema"] != "tpi-aligned-confirmation-verdict-v1":
        raise ValueError("unexpected verdict schema")
    if verdict["status"] != "CONFIRMATION_FAIL_NOT_RESOLVABLE":
        raise ValueError("the retained A/A-unresolved boundary is missing")
    if verdict["errors"] or (verdict["successful_cells"], verdict["total_cells"]) != (14, 15):
        raise ValueError("unexpected full-confirmation verdict")
    if len(verdict["runs"]) != 9 or len(verdict["cells"]) != 15:
        raise ValueError("expected nine jobs and fifteen cells")

    documents = {}
    for summary in verdict["runs"]:
        # Re-resolve each provenance path inside the configured data root.
        path = DATA_ROOT / Path(summary["path"]).parent.name / "harness_result.json"
        if sha256(path) != summary["sha256"]:
            raise ValueError(f"raw result hash changed: {path}")
        document = json.loads(path.read_text())
        key = (document["model"], document["run_id"])
        if key != (summary["model"], summary["run_id"]):
            raise ValueError(f"raw result identity mismatch: {path}")
        if key in documents:
            raise ValueError(f"duplicate result: {key}")
        if (document["status"], document["world"], document["warmup"],
                document["iters"], document["numeric_only"], document["smoke"]) != (
                    "PASS", 32, 25, 120, False, False):
            raise ValueError(f"invalid timing protocol: {path}")
        if tuple(document["ratios"]) != RATIOS or len(document["rows"]) != 37:
            raise ValueError(f"incomplete ratio/row coverage: {path}")
        rows = {(row["arm"], row.get("r")): row for row in document["rows"]}
        if len(rows) != 37:
            raise ValueError(f"duplicate timing row: {path}")
        documents[key] = {"path": path, "sha256": summary["sha256"],
                          "document": document, "rows": rows}

    records = []
    for cell in verdict["cells"]:
        model, ratio = cell["model"], cell["r"]
        if model not in MODELS or ratio not in RATIOS or len(cell["runs"]) != 3:
            raise ValueError(f"invalid cell coverage: {model} r{ratio}")
        realized = set()
        for evaluated in cell["runs"]:
            run_id = evaluated["run_id"]
            entry = documents[(model, run_id)]
            rows, doc = entry["rows"], entry["document"]
            raw = {arm: rows[(source, ratio)] for arm, source in RAW_ARM.items()}
            reference = raw["reference_v2"]
            dense_pre = rows[("dense_pre", None)]["comm_ms"]
            dense_post = rows[("dense_post", None)]["comm_ms"]
            geometry = {(row["N"], row["k_realized"]) for row in raw.values()}
            if len(geometry) != 1:
                raise ValueError(f"support/geometry mismatch: {model} r{ratio} run{run_id}")
            n_elem, k_realized = geometry.pop()
            realized.add(k_realized / n_elem)
            if reference["total_ms"] != evaluated["reference_total_ms"]:
                raise ValueError("raw/verdict reference total mismatch")
            baseline, ours = raw["baseline"], raw["ours"]
            if (baseline["total_ms"] != evaluated["baseline_total_ms"] or
                    ours["total_ms"] != evaluated["candidate_total_ms"]):
                raise ValueError(f"raw/verdict total mismatch: {model} r{ratio} run{run_id}")
            direct_speedup = baseline["total_ms"] / ours["total_ms"]
            if direct_speedup != evaluated["candidate_baseline_direct_total_speedup"]:
                raise ValueError("direct-total speedup recomputation mismatch")
            comm_ratio = baseline["comm_ms"] / ours["comm_ms"]
            if ours["comm_ms"] / reference["comm_ms"] != evaluated["candidate_reference_comm_ratio"]:
                raise ValueError("candidate/reference communication mismatch")
            r = k_realized / n_elem
            ours_speedup = dense_pre / ours["comm_ms"]
            baseline_speedup = dense_pre / baseline["comm_ms"]
            if not math.isclose(r * ours_speedup, ours["U"], rel_tol=0, abs_tol=1e-12):
                raise ValueError("ours utilization recomputation mismatch")
            if not math.isclose(r * baseline_speedup, baseline["U"], rel_tol=0, abs_tol=1e-12):
                raise ValueError("baseline utilization recomputation mismatch")
            record = {
                "model": model, "ratio": ratio, "run_id": run_id,
                "N": n_elem, "k_realized": k_realized, "realized_ratio": r,
                "cell_status": cell["status"],
                "strict_cell_success": cell["direct_target_success"],
                "dense_pre_comm_ms": dense_pre, "dense_post_comm_ms": dense_post,
                "reference_comm_ms": reference["comm_ms"],
                "reference_opt_ms": reference["opt_ms"],
                "reference_total_ms": reference["total_ms"],
                "candidate_reference_comm_ratio": evaluated["candidate_reference_comm_ratio"],
                "candidate_total_improvement_over_reference": evaluated[
                    "candidate_total_improvement_over_reference"],
                "same_run_aa": evaluated["same_run_aa"],
                "improvement_margin_over_same_run_aa": evaluated[
                    "improvement_margin_over_same_run_aa"],
                "resolvable": evaluated["resolvable"],
                "direct_total_speedup": direct_speedup,
                "frozen_direct_total_speedup_target": evaluated[
                    "frozen_direct_total_speedup_target"],
                "target_margin": evaluated["target_margin"],
                "target_exceeded": evaluated["target_exceeded"],
                "baseline_over_ours_comm_speedup": comm_ratio,
                "ours_speedup_over_dense": ours_speedup,
                "baseline_speedup_over_dense": baseline_speedup,
                "ours_utilization": r * ours_speedup,
                "baseline_utilization": r * baseline_speedup,
                "result_sha256": entry["sha256"],
                "max_memory_allocated_gib_rank_max": doc[
                    "max_memory_allocated_gib_rank_max"],
            }
            for arm in RAW_ARM:
                for phase in ("comm", "opt", "total"):
                    record[f"{arm}_{phase}_ms"] = raw[arm][f"{phase}_ms"]
                record[f"{arm}_comm_plus_opt_ms"] = raw[arm]["comm_ms"] + raw[arm]["opt_ms"]
            records.append(record)
        if len(realized) != 1:
            raise ValueError(f"support changed across runs: {model} r{ratio}")

    order = {model: index for index, model in enumerate(MODELS)}
    records.sort(key=lambda row: (order[row["model"]], row["ratio"], row["run_id"]))
    if len(records) != 45:
        raise ValueError(f"expected 45 cell-runs, got {len(records)}")
    if sum(row["target_exceeded"] for row in records) != 45:
        raise ValueError("target-exceeded count changed")
    if sum(row["resolvable"] for row in records) != 44:
        raise ValueError("resolvable count changed")
    unresolved = [row for row in records if not row["resolvable"]]
    if len(unresolved) != 1 or (unresolved[0]["model"], unresolved[0]["ratio"],
                                unresolved[0]["run_id"]) != ("llama", 0.4, 3):
        raise ValueError("the sole unresolved run must remain llama r40")
    return verdict, records


def summarize(records):
    summaries = []
    for model in MODELS:
        for ratio in RATIOS:
            rows = [row for row in records if row["model"] == model and row["ratio"] == ratio]
            if len(rows) != 3 or {row["run_id"] for row in rows} != {1, 2, 3}:
                raise ValueError(f"missing independent run: {model} r{ratio}")
            summary = {"model": model, "ratio": ratio, "n_independent_jobs": 3,
                       "realized_ratio": rows[0]["realized_ratio"],
                       "cell_status": rows[0]["cell_status"],
                       "strict_cell_success": rows[0]["strict_cell_success"],
                       "resolvable_runs": sum(row["resolvable"] for row in rows),
                       "target_exceeded_runs": sum(row["target_exceeded"] for row in rows),
                       "frozen_direct_total_speedup_target": rows[0][
                           "frozen_direct_total_speedup_target"]}
            metric_fields = ["ours_speedup_over_dense", "baseline_speedup_over_dense",
                             "ours_utilization", "baseline_utilization",
                             "baseline_over_ours_comm_speedup", "direct_total_speedup",
                             "target_margin", "same_run_aa",
                             "candidate_total_improvement_over_reference"]
            for arm in RAW_ARM:
                metric_fields.extend(f"{arm}_{phase}_ms" for phase in
                                     ("comm", "opt", "comm_plus_opt", "total"))
            for field in metric_fields:
                for stat, value in stats([row[field] for row in rows]).items():
                    summary[f"{field}_{stat}"] = value
            summary["aligned_total_reduction_vs_reference"] = (
                (summary["reference_v2_total_ms_mean"] - summary["ours_total_ms_mean"]) /
                summary["reference_v2_total_ms_mean"])
            summary["aligned_opt_change_vs_reference"] = (
                (summary["ours_opt_ms_mean"] - summary["reference_v2_opt_ms_mean"]) /
                summary["reference_v2_opt_ms_mean"])
            summaries.append(summary)
    if len(summaries) != 15:
        raise AssertionError("cell summary count mismatch")
    return summaries


def panel_label(ax, label):
    ax.annotate(label, xy=(0, 1), xycoords="axes fraction", xytext=(-20, 9),
                textcoords="offset points", fontsize=9, fontweight="bold",
                ha="left", va="bottom")


def plot_mean(ax, x, values, color, linestyle, marker):
    center = np.array([values[index]["mean"] for index in range(len(x))])
    ax.plot(x, center, color=color, linestyle=linestyle, marker=marker,
            markersize=3.2, linewidth=1.4)


def add_diagonal_hatch(fig, patch, color, spacing_pt=2.8):
    """Draw explicit clipped diagonals, avoiding PDF pattern-tile false hits."""
    rect = patch.get_window_extent()
    if rect.width <= 0 or rect.height <= 0:
        return
    step = spacing_pt / 72 * fig.dpi * math.sqrt(2)
    intercept_min = rect.y0 - rect.x1
    intercept_max = rect.y1 - rect.x0
    for index in range(int(math.ceil((intercept_max - intercept_min) / step)) + 1):
        intercept = intercept_min + index * step
        points = []
        for x in (rect.x0, rect.x1):
            y = x + intercept
            if rect.y0 - 1e-6 <= y <= rect.y1 + 1e-6:
                points.append((x, y))
        for y in (rect.y0, rect.y1):
            x = y - intercept
            if rect.x0 - 1e-6 <= x <= rect.x1 + 1e-6:
                points.append((x, y))
        unique = []
        for point in points:
            if not any(math.isclose(point[0], other[0], abs_tol=1e-6) and
                       math.isclose(point[1], other[1], abs_tol=1e-6) for other in unique):
                unique.append(point)
        if len(unique) != 2:
            continue
        (x0, y0), (x1, y1) = unique
        fig.add_artist(Line2D([x0 / fig.bbox.width, x1 / fig.bbox.width],
                              [y0 / fig.bbox.height, y1 / fig.bbox.height],
                              transform=fig.transFigure, color=color,
                              linewidth=0.55, solid_capstyle="butt"))


def lightened(color, white_fraction=0.58):
    channels = [int(color[index:index + 2], 16) for index in (1, 3, 5)]
    mixed = [round(channel * (1 - white_fraction) + 255 * white_fraction)
             for channel in channels]
    return "#" + "".join(f"{channel:02x}" for channel in mixed)


class DiagonalPatchHandler(HandlerPatch):
    """Legend swatch matching the explicit vector hatches used in the bars."""
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height,
                       fontsize, trans):
        artists = [Rectangle((xdescent, ydescent), width, height,
                             facecolor="#ffffff", edgecolor="#555555",
                             linewidth=0.9, transform=trans)]
        segments = (((0.0, 0.25), (0.75, 1.0)),
                    ((0.25, 0.0), (1.0, 0.75)),
                    ((0.0, 0.75), (0.25, 1.0)),
                    ((0.75, 0.0), (1.0, 0.25)))
        for (x0, y0), (x1, y1) in segments:
            artists.append(Line2D([xdescent + x0 * width, xdescent + x1 * width],
                                  [ydescent + y0 * height, ydescent + y1 * height],
                                  transform=trans, color="#555555", linewidth=0.55))
        return artists


def render(summaries, outbase):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "font.size": 7.5, "axes.titlesize": 8.5,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.8, "legend.frameon": False,
    })
    fig, ((ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f),
          (ax_g, ax_h, ax_i)) = plt.subplots(
        3, 3, figsize=(7.2, 7.8), gridspec_kw={"wspace": 0.40, "hspace": 0.72})
    by_cell = {(row["model"], row["ratio"]): row for row in summaries}

    for model in MODELS:
        cells = [by_cell[(model, ratio)] for ratio in RATIOS]
        x = np.array([cell["realized_ratio"] for cell in cells])
        for scheme, (linestyle, marker) in MARK.items():
            speedups = [{"mean": cell[f"{scheme}_speedup_over_dense_mean"]}
                        for cell in cells]
            utils = [{"mean": cell[f"{scheme}_utilization_mean"]} for cell in cells]
            plot_mean(ax_a, x, speedups, COLORS[model], linestyle, marker)
            plot_mean(ax_b, x, utils, COLORS[model], linestyle, marker)
        comm = [{"mean": cell["baseline_over_ours_comm_speedup_mean"]} for cell in cells]
        plot_mean(ax_c, x, comm, COLORS[model], "-", "o")

    x_ideal = np.linspace(0.095, 0.51, 200)
    ax_a.plot(x_ideal, 1 / x_ideal, color="#555555", linestyle="--", linewidth=1.2)
    ax_a.annotate("1/r", xy=(0.115, 1 / 0.115), xytext=(0.127, 9.55),
                  fontsize=6.4, color="#555555", rotation=-52, rotation_mode="anchor")
    ax_a.set(xlabel="ratio r", ylabel="speedup over dense (×)",
             title="Speedup vs dense (comm)", xlim=(0.08, 0.53), ylim=(0, 11))
    ax_b.axhline(1.0, color="#555555", linestyle=":", linewidth=1.1)
    ax_b.set(xlabel="ratio r", ylabel="U = r × speedup",
             title="Utilization (comm)", xlim=(0.08, 0.53), ylim=(0.30, 1.02))
    ax_c.axhline(1.0, color="#555555", linestyle=":", linewidth=1.1)
    ax_c.set(xlabel="ratio r", ylabel="baseline / ours (×)",
             title="Ours vs baseline (comm)", xlim=(0.08, 0.53), ylim=(0.9, 1.4))
    for ax in (ax_a, ax_b, ax_c):
        ax.set_xticks(RATIOS)
        ax.grid(axis="y", color="#dddddd", linewidth=0.55, alpha=0.7)
        ax.set_axisbelow(True)
    for ax, label in zip((ax_a, ax_b, ax_c), "abc"):
        panel_label(ax, label)

    xb = np.arange(len(RATIOS))
    width = 0.19
    step = width + 0.015
    direct_max = max(cell[f"{arm}_total_ms_mean"] for cell in summaries
                     for arm in RAW_ARM)
    opt_max = max(cell[f"{arm}_opt_ms_mean"] for cell in summaries
                  for arm in RAW_ARM)
    ymax = int(np.ceil(direct_max * 1.18 / 10) * 10)
    opt_ymax = int(np.ceil((opt_max + 6.0) / 6.0) * 6)
    bar_style = {
        "dense": (-1.5 * step, "#bbbbbb", {"edgecolor": "white", "linewidth": 0.4}),
        "baseline": (-0.5 * step, "#ffffff", {"edgecolor": None, "linewidth": 0.9}),
        "reference_v2": (0.5 * step, None, {"edgecolor": None, "linewidth": 0.65}),
        "ours": (1.5 * step, None, {"edgecolor": "white", "linewidth": 0.4}),
    }
    baseline_bar_patches = []
    for phase, axes, row_labels in (
            ("total", (ax_d, ax_e, ax_f), "def"),
            ("opt", (ax_g, ax_h, ax_i), "ghi")):
        row_ymax = ymax if phase == "total" else opt_ymax
        label_y = row_ymax * (0.91 if phase == "total" else 0.875)
        for col, (model, ax) in enumerate(zip(MODELS, axes)):
            cells = [by_cell[(model, ratio)] for ratio in RATIOS]
            for arm in RAW_ARM:
                offset, facecolor, kwargs = bar_style[arm]
                if arm == "baseline":
                    kwargs = dict(kwargs, edgecolor=COLORS[model])
                elif arm == "reference_v2":
                    facecolor = lightened(COLORS[model])
                    kwargs = dict(kwargs, edgecolor=COLORS[model])
                elif arm == "ours":
                    facecolor = COLORS[model]
                positions = xb + offset
                values = np.array([cell[f"{arm}_{phase}_ms_mean"] for cell in cells])
                bars = ax.bar(positions, values, width=width, facecolor=facecolor, **kwargs)
                if arm == "baseline":
                    baseline_bar_patches.extend((patch, COLORS[model]) for patch in bars)
            for index, cell in enumerate(cells):
                if phase == "total":
                    value = 100 * cell["aligned_total_reduction_vs_reference"]
                    label = f"−{value:.1f}%"
                    if not cell["strict_cell_success"]:
                        label += "*"
                else:
                    value = 100 * cell["aligned_opt_change_vs_reference"]
                    label = f"{value:+.2f}"
                ax.text(xb[index], label_y, label,
                        ha="center", va="bottom", fontsize=5.8,
                        color=COLORS[model], fontweight="bold")
            role = "direct total" if phase == "total" else "optimizer-only"
            ax.set_title(f"{LABEL[model]} · {role}", color=COLORS[model])
            ax.set_xticks(xb)
            if phase == "opt":
                ax.set_xticklabels([f"{int(ratio * 100)}%" for ratio in RATIOS])
                ax.set_xlabel("ratio r")
            else:
                ax.set_xticklabels([])
            ax.grid(axis="y", color="#dddddd", linewidth=0.55, alpha=0.7)
            ax.set_axisbelow(True)
            ax.set_ylim(0, row_ymax)
            if col == 0:
                ax.set_ylabel(f"{role} (ms)")
            panel_label(ax, row_labels[col])

    model_handles = [Line2D([0], [0], color=COLORS[model], marker="o", linewidth=1.6,
                            markersize=4.0, label=LABEL[model]) for model in MODELS]
    scheme_handles = [Line2D([0], [0], color="#555555", marker=marker, linestyle=linestyle,
                             linewidth=1.5, markersize=4.0,
                             label="AlignedOpt" if name == "ours" else "Baseline")
                      for name, (linestyle, marker) in MARK.items()]
    fig.legend(handles=model_handles, loc="upper left", bbox_to_anchor=(0.075, 0.948),
               ncol=3, fontsize=6.8, handlelength=1.8, columnspacing=1.0)
    fig.legend(handles=scheme_handles, loc="upper right", bbox_to_anchor=(0.99, 0.948),
               ncol=2, fontsize=6.8, handlelength=2.0, columnspacing=1.0)
    baseline_handle = Patch(facecolor="#ffffff", edgecolor="#555555",
                            linewidth=0.9, label="Baseline")
    bar_handles = [
        Patch(facecolor="#bbbbbb", label="Dense"),
        baseline_handle,
        Patch(facecolor="#c7c7c7", edgecolor="#555555", linewidth=0.65,
              label="Reference V2 (light)"),
        Patch(facecolor="#555555", label="AlignedOpt (model color)"),
    ]
    fig.legend(handles=bar_handles, loc="upper right", bbox_to_anchor=(0.99, 0.916),
               ncol=4, fontsize=5.8, handlelength=1.25, columnspacing=0.75,
               handler_map={baseline_handle: DiagonalPatchHandler()})
    fig.suptitle("Reference V2 / AlignedOpt vs writeback baseline (slice=1), dp32",
                 fontsize=9.5, y=0.988)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.84, bottom=0.155,
                        wspace=0.40, hspace=0.58)
    fig.text(0.075, 0.090,
             "Mean of 3 jobs (rank-MAX of per-rank trimmed means); no cross-run error bars. "
             "Direct total and staged optimizer-only are separate measurement loops.",
             fontsize=5.8, ha="left", va="bottom", color="#333333")
    fig.text(0.075, 0.065,
             "Baseline opt includes fused masked clear; compact selected clear is in pack/comm; "
             "direct total includes both clear placements.",
             fontsize=5.8, ha="left", va="bottom", color="#333333")
    fig.text(0.075, 0.040,
             "Middle labels = total reduction vs reference; bottom labels = opt-only change "
             "in % vs reference (positive = slower).",
             fontsize=5.8, ha="left", va="bottom", color="#333333")
    fig.text(0.075, 0.015,
             "45/45 runs exceed frozen targets; 44/45 resolve beyond same-run A/A; "
             "strict cells = 14/15. * Llama r40 run 3 valid but unresolved.",
             fontsize=5.8, ha="left", va="bottom", color="#333333")

    outbase.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for patch, color in baseline_bar_patches:
        add_diagonal_hatch(fig, patch, color)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig, json_out=f"{outbase}.alignment.json",
        overlay_svg=f"{outbase}.alignment.svg", tolerance_pt=1.5,
        gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    fig.savefig(f"{outbase}.svg")
    fig.savefig(f"{outbase}.pdf", metadata={
        "Title": "V2-AlignedOpt versus writeback slice=1, dp32",
        "Subject": "Three-model five-ratio communication and optimizer microbenchmark",
        "Keywords": "V2-AlignedOpt, dp32, sparse allreduce, direct total",
    })
    fig.savefig(f"{outbase}.png", dpi=300)
    fig.savefig(f"{outbase}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verdict", type=Path,
                        default=DATA_ROOT / "aligned_confirmation_verdict.json")
    parser.add_argument("--run-csv", type=Path,
                        default=DATA_ROOT / "aligned_confirmation_45run.csv")
    parser.add_argument("--outbase", type=Path,
                        default=DATA_ROOT / "figures" / "fig_ours_vs_baseline")
    args = parser.parse_args()
    verdict, records = load_evidence(args.verdict, args.run_csv)
    summaries = summarize(records)
    source_path = DATA_ROOT / "aligned_figure_source_45run.csv"
    summary_path = DATA_ROOT / "aligned_figure_cell_summary.csv"
    write_csv(source_path, records)
    write_csv(summary_path, summaries)
    render(summaries, args.outbase)

    unresolved = next(row for row in records if not row["resolvable"])
    outputs = {}
    for path in (source_path, summary_path, Path(__file__),
                 *(Path(f"{args.outbase}{suffix}") for suffix in
                   (".png", ".pdf", ".svg", ".tiff", ".alignment.json", ".alignment.svg"))):
        try:
            key = path.resolve().relative_to(BASE).as_posix()
        except ValueError:
            key = path.name
        outputs[key] = sha256(path)
    manifest = {
        "schema": "tpi-aligned-figure-manifest-v1",
        "figure_data_status": "VALIDATED",
        "experimental_status": verdict["status"],
        "claim": "45/45 target-exceeded; 44/45 A/A-resolvable; 14/15 strict cells",
        "strict_full_matrix_success_claimed": False,
        "unresolved_retained": {key: unresolved[key] for key in
                                ("model", "ratio", "run_id", "same_run_aa",
                                 "candidate_total_improvement_over_reference",
                                 "direct_total_speedup",
                                 "frozen_direct_total_speedup_target")},
        "aggregation": ("arithmetic mean over three independent process-group jobs per cell; "
                        "each job is rank-MAX of per-rank means over sorted[15:105]; "
                        "median/min/max retained in source but not rendered"),
        "bottom_bars": ("middle row: four independently measured direct-total means; "
                        "bottom row: four staged optimizer-only means; dense, baseline, "
                        "same-run reference-v2 reference, aligned-opt; no component stacks or "
                        "cross-run error bars"),
        "communication_ratio_direction": "baseline comm / candidate comm",
        "source_rows": len(records), "summary_rows": len(summaries),
        "outputs_sha256": outputs,
    }
    manifest_path = DATA_ROOT / "aligned_figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": manifest["figure_data_status"],
                      "experimental_status": manifest["experimental_status"],
                      "source_rows": len(records), "strict_cells": "14/15",
                      "figure": f"{args.outbase}.png", "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
