# ============================================================
# E12.07 | PUBLICATION FIGURES AND TABLES
# ============================================================

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

START = time.perf_counter()

WORK = Path("/kaggle/working")
ROOT = WORK / "E12_evaluation"

OUT = ROOT / "publication"
FIG = OUT / "figures"
TAB = OUT / "tables"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

STAT_PATH = (
    ROOT / "paired_statistics/E12_06_PASS.json"
)

EXPECTED_SHA = (
    "e2a4ff9278c750be42dd5baad6d9da225151c45dbf962e2c2079ca18bb6d4c98"
)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

print("=" * 76)
print("E12.07 | PUBLICATION FIGURES AND TABLES")
print("=" * 76)

# ============================================================
# 1. Evidence verification
# ============================================================

require(
    sha(STAT_PATH) == EXPECTED_SHA,
    "E12.06 report SHA mismatch"
)

stats = read_json(STAT_PATH)

require(stats["status"] == "PASS", "E12.06 not passed")

source_path = Path(stats["input_report"])

require(
    sha(source_path) == stats["input_report_sha256"],
    "E12.05 report SHA mismatch"
)

source = read_json(source_path)

for name, report in [
    ("E12.05", source),
    ("E12.06", stats)
]:

    require(report["status"] == "PASS", f"{name} failed")

    for key, item in report["outputs"].items():

        require(
            sha(item["path"]) == item["sha256"],
            f"{name}: SHA mismatch {key}"
        )

    print(
        f"PASS {name} | "
        f"{len(report['outputs'])} verified files"
    )

def load(report, key):
    return pd.read_csv(
        report["outputs"][key]["path"]
    )

individual = load(stats, "individual_ci")
area_ci = load(stats, "area_vs_zero_ci")
main_ci = load(stats, "main_model_pairs_ci")
ranking = load(stats, "ranking_stability")
date_count = load(stats, "date_count_summary")
sensitivity = load(stats, "sensitivity_summary")
removal = load(source, "removal_summary")

require(len(individual) == 2240, "Individual CI mismatch")
require(len(area_ci) == 1680, "Area CI mismatch")
require(len(removal) == 28, "Removal summary mismatch")

ARMS = stats["arms"]
AREAS = stats["area_thresholds"]

require(AREAS == [0, 3, 5, 10], "Threshold mismatch")

LABELS = {
    "no_llr": "No refinement",
    "f1": "Stage-1",
    "encoder_h2": "Encoder H/2",
    "raw_rgb": "RGB",
    "raw_rgb_nir": "RGB + NIR",
    "raw_rgb_re": "RGB + RE",
    "raw_msi": "Direct five-band",
}

COLORS = {
    "no_llr": "#64748B",
    "f1": "#0072B2",
    "encoder_h2": "#56B4E9",
    "raw_rgb": "#009E73",
    "raw_rgb_nir": "#E69F00",
    "raw_rgb_re": "#CC79A7",
    "raw_msi": "#D55E00",
}

MARKERS = {
    "no_llr": "o",
    "f1": "s",
    "encoder_h2": "^",
    "raw_rgb": "D",
    "raw_rgb_nir": "P",
    "raw_rgb_re": "X",
    "raw_msi": "v",
}

DATES = {
    "lodo_2023-05-25": "25 May",
    "lodo_2023-05-30": "30 May",
    "lodo_2023-06-06": "6 June",
    "lodo_2023-06-15": "15 June",
}

print("PASS 7 configurations")
print("PASS 4 area thresholds")
print("PASS 95% paired seed bootstrap")

# ============================================================
# 2. Publication settings
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.unicode_minus": True,
})

figure_files = []

def save_figure(fig, filename):

    for ext in ["png", "pdf", "svg"]:

        path = FIG / f"{filename}.{ext}"

        fig.savefig(
            path,
            dpi=600 if ext == "png" else 300,
            bbox_inches="tight",
            pad_inches=0.08,
        )

        require(
            path.stat().st_size > 1000,
            f"Empty figure: {path}"
        )

        figure_files.append(path)

    print("PASS", filename)

    plt.show()
    plt.close(fig)

def handles():

    return [
        Line2D(
            [0], [0],
            color=COLORS[arm],
            marker=MARKERS[arm],
            markersize=7,
            linewidth=1.6,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=LABELS[arm],
        )
        for arm in ARMS
    ]

def legend_bottom(fig):

    fig.legend(
        handles=handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        frameon=False,
        columnspacing=1.4,
        handlelength=2,
    )

def grid(ax):

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.6,
        alpha=0.27
    )

    ax.set_axisbelow(True)

def metric_matrix(
    metric,
    aggregation="date_macro",
    threshold=0.50
):

    selected = individual.loc[
        individual.dataset.eq("full")
        & individual.aggregation.eq(aggregation)
        & individual.threshold.eq(threshold)
        & individual.metric.eq(metric)
    ]

    table = selected.pivot(
        index="arm",
        columns="min_area",
        values="mean"
    ).loc[ARMS, AREAS]

    require(
        table.shape == (7, 4)
        and np.isfinite(table.to_numpy()).all(),
        f"Invalid matrix: {metric}"
    )

    return table

def line_panel(ax, matrix, title, ylabel):

    for arm in ARMS:

        values = matrix.loc[arm, AREAS].to_numpy()

        ax.plot(
            AREAS,
            values,
            marker=MARKERS[arm],
            color=COLORS[arm],
            linewidth=1.65,
            markersize=6.5,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )

    ax.set_xticks(AREAS)
    ax.set_xlim(-0.35, 10.35)

    ax.set_xlabel(
        "Minimum predicted component area (pixels)"
    )

    ax.set_ylabel(ylabel)

    ax.set_title(
        title,
        loc="left",
        fontweight="bold",
        pad=10
    )

    grid(ax)

# ============================================================
# 3. Figure A: Count MAE
# ============================================================

print("\n[1] PUBLICATION FIGURES")

fig, axes = plt.subplots(
    1, 2,
    figsize=(10.8, 4.9)
)

line_panel(
    axes[0],
    metric_matrix("count_mae", "date_macro"),
    "(a) Equal weighting across dates",
    "Count MAE (plants/image)"
)

line_panel(
    axes[1],
    metric_matrix("count_mae", "pooled"),
    "(b) Equal weighting across images",
    "Count MAE (plants/image)"
)

legend_bottom(fig)

fig.tight_layout(
    rect=[0, 0.15, 1, 1]
)

save_figure(
    fig,
    "Fig_A_Count_MAE_area_sensitivity"
)

# ============================================================
# 4. Figure B: F1 vs small-weed recall
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(10.8, 8.0)
)

line_panel(
    axes[0, 0],
    metric_matrix("f1", "date_macro", 0.50),
    "(a) Object F1 at IoU ≥ 0.50",
    "Date-macro object F1 (%)"
)

line_panel(
    axes[0, 1],
    metric_matrix("recall_small", "date_macro", 0.50),
    "(b) Small-weed recall at IoU ≥ 0.50",
    "Date-macro small-weed recall (%)"
)

line_panel(
    axes[1, 0],
    metric_matrix("f1", "date_macro", 0.25),
    "(c) Object F1 at IoU ≥ 0.25",
    "Date-macro object F1 (%)"
)

line_panel(
    axes[1, 1],
    metric_matrix("recall_small", "date_macro", 0.25),
    "(d) Small-weed recall at IoU ≥ 0.25",
    "Date-macro small-weed recall (%)"
)

legend_bottom(fig)

fig.tight_layout(
    rect=[0, 0.10, 1, 1]
)

save_figure(
    fig,
    "Fig_B_Object_F1_small_weed_tradeoff"
)

# ============================================================
# 5. Figure C: Paired bootstrap confidence intervals
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(12.2, 4.6),
    sharey=True
)

specs = [
    (
        "count_mae",
        "(a) Count MAE",
        "Change (plants/image)"
    ),
    (
        "f1",
        "(b) Object F1",
        "Change (pp)"
    ),
    (
        "recall_small",
        "(c) Small-weed recall",
        "Change (pp)"
    ),
]

positions = np.arange(len(ARMS))

for ax, (metric, title, xlabel) in zip(axes, specs):

    subset = area_ci.loc[
        area_ci.dataset.eq("full")
        & area_ci.aggregation.eq("date_macro")
        & area_ci.threshold.eq(0.50)
        & area_ci.min_area.eq(10)
        & area_ci.metric.eq(metric)
    ].set_index("arm").loc[ARMS]

    for y, arm in enumerate(ARMS):

        row = subset.loc[arm]

        ax.hlines(
            y,
            row.ci_low,
            row.ci_high,
            color=COLORS[arm],
            linewidth=1.8
        )

        ax.vlines(
            [row.ci_low, row.ci_high],
            y - 0.10,
            y + 0.10,
            color=COLORS[arm],
            linewidth=1
        )

        ax.scatter(
            row.mean_delta,
            y,
            marker=MARKERS[arm],
            s=55,
            color=COLORS[arm],
            edgecolor="white",
            linewidth=0.5,
            zorder=3
        )

    ax.axvline(
        0,
        color="#475569",
        linewidth=1,
        linestyle="--"
    )

    ax.set_title(
        title,
        loc="left",
        fontweight="bold"
    )

    ax.set_xlabel(xlabel)

    ax.set_yticks(positions)
    ax.margins(x=0.12, y=0.10)

    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.5,
        alpha=0.25
    )

axes[0].set_yticklabels(
    [LABELS[a] for a in ARMS]
)

axes[0].invert_yaxis()

fig.suptitle(
    "Effect of removing predicted components smaller than 10 pixels",
    fontsize=12,
    fontweight="bold",
    y=1.02
)

fig.text(
    0.5,
    0.01,
    "Points show paired mean differences relative to no filtering. "
    "Bars show 95% seed-bootstrap intervals.",
    ha="center",
    fontsize=9
)

fig.tight_layout(
    rect=[0, 0.06, 1, 0.99]
)

save_figure(
    fig,
    "Fig_C_Paired_bootstrap_area_effect"
)

# ============================================================
# 6. Figure D: Date-specific error
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(10.8, 8.0)
)

for i, (ax, fold) in enumerate(
    zip(axes.flat, DATES)
):

    matrix = date_count.loc[
        date_count.fold.eq(fold)
    ].pivot(
        index="arm",
        columns="min_area",
        values="count_mae"
    ).loc[ARMS, AREAS]

    require(
        matrix.shape == (7, 4),
        f"Missing date table: {fold}"
    )

    label = "abcd"[i]

    line_panel(
        ax,
        matrix,
        f"({label}) {DATES[fold]}",
        "Count MAE (plants/image)"
    )

legend_bottom(fig)

fig.tight_layout(
    rect=[0, 0.10, 1, 1]
)

save_figure(
    fig,
    "Fig_D_Count_MAE_by_acquisition_date"
)

# ============================================================
# 7. Figure E: Components vs pixels removed
# ============================================================

selected = removal.loc[
    removal.min_area.eq(10)
].set_index("arm").loc[ARMS]

fig, axes = plt.subplots(
    1, 2,
    figsize=(10.4, 4.7),
    sharey=True
)

for ax, metric, title, xlabel in [
    (
        axes[0],
        "removed_component_pct",
        "(a) Predicted components removed",
        "Share of predicted components (%)"
    ),
    (
        axes[1],
        "removed_weed_pixel_pct",
        "(b) Predicted weed pixels removed",
        "Share of predicted weed pixels (%)"
    ),
]:

    values = selected[metric].to_numpy()

    bars = ax.barh(
        positions,
        values,
        height=0.58,
        color=[COLORS[a] for a in ARMS]
    )

    for bar, value in zip(bars, values):

        ax.text(
            bar.get_width() + max(values) * 0.025,
            bar.get_y() + bar.get_height()/2,
            f"{value:.3f}" if metric == (
                "removed_weed_pixel_pct"
            ) else f"{value:.2f}",
            va="center",
            fontsize=9
        )

    ax.set_xlim(0, max(values) * 1.23)

    ax.set_xlabel(xlabel)

    ax.set_title(
        title,
        loc="left",
        fontweight="bold",
        pad=10
    )

    ax.set_yticks(positions)

    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.5,
        alpha=0.25
    )

    ax.set_axisbelow(True)

axes[0].set_yticklabels(
    [LABELS[a] for a in ARMS]
)

axes[0].invert_yaxis()

fig.tight_layout()

save_figure(
    fig,
    "Fig_E_Removed_components_and_pixels"
)

# ============================================================
# 8. Publication summary tables
# ============================================================

print("\n[2] PUBLICATION TABLES")

primary = individual.loc[
    individual.dataset.eq("full")
    & individual.threshold.eq(0.50)
].copy()

primary["model"] = primary.arm.map(LABELS)

summary_table = primary.pivot(
    index=[
        "model",
        "aggregation",
        "min_area",
    ],
    columns="metric",
    values="mean"
).reset_index()

# Main threshold comparison table.

comparison_rows = []

for aggregation in ["date_macro", "pooled"]:

    for arm in ARMS:

        sub = primary.loc[
            primary.aggregation.eq(aggregation)
            & primary.arm.eq(arm)
        ]

        for metric in [
            "count_mae",
            "count_bias",
            "precision",
            "recall",
            "f1",
            "recall_small",
        ]:

            row = sub.loc[
                sub.metric.eq(metric)
            ].set_index("min_area")

            v0 = float(row.loc[0, "mean"])
            v10 = float(row.loc[10, "mean"])

            record = {
                "model": LABELS[arm],
                "arm": arm,
                "aggregation": aggregation,
                "metric": metric,
                "area_0": v0,
                "area_3": float(row.loc[3, "mean"]),
                "area_5": float(row.loc[5, "mean"]),
                "area_10": v10,
                "delta_10_minus_0": v10 - v0,
            }

            if metric == "count_mae":

                record["relative_mae_reduction_pct"] = (
                    100 * (v0 - v10) / v0
                )

            comparison_rows.append(record)

comparison = pd.DataFrame(comparison_rows)

effect = area_ci.loc[
    area_ci.dataset.eq("full")
    & area_ci.threshold.eq(0.50)
    & area_ci.metric.isin([
        "count_mae",
        "f1",
        "recall_small",
        "precision",
        "recall",
    ])
].copy()

effect["model"] = effect.arm.map(LABELS)

paired = main_ci.loc[
    main_ci.dataset.eq("full")
    & main_ci.threshold.eq(0.50)
].copy()

paired["model"] = paired.arm.map(LABELS)
paired["reference_model"] = paired.reference.map(LABELS)

rank_table = ranking.loc[
    ranking.dataset.eq("full")
].copy()

rank_table["best_model"] = rank_table.best_arm.map(
    lambda value: ", ".join(
        LABELS.get(a.strip(), a.strip())
        for a in str(value).split(",")
    )
)

removal_table = removal.copy()

removal_table["model"] = (
    removal_table.arm.map(LABELS)
)

date_table = date_count.copy()

date_table["model"] = date_table.arm.map(LABELS)
date_table["date"] = date_table.fold.map(DATES)

# ============================================================
# 9. Display main results
# ============================================================

print("\nCOUNT MAE | AREA 0 VS AREA 10")

print(
    comparison.loc[
        comparison.metric.eq("count_mae"),
        [
            "model",
            "aggregation",
            "area_0",
            "area_10",
            "delta_10_minus_0",
            "relative_mae_reduction_pct",
        ]
    ].round(4).to_string(index=False)
)

print("\nREMOVED COMPONENTS VS WEED PIXELS | AREA 10")

print(
    removal_table.loc[
        removal_table.min_area.eq(10),
        [
            "model",
            "mean_removed_components",
            "removed_component_pct",
            "removed_weed_pixel_pct",
        ]
    ].round(5).to_string(index=False)
)

print("\nBEST MODELS | IoU >= 0.50")

for aggregation in ["date_macro", "pooled"]:

    part = rank_table.loc[
        rank_table.aggregation.eq(aggregation)
        & rank_table.threshold.eq(0.50)
    ]

    table = part.pivot(
        index="metric",
        columns="min_area",
        values="best_model"
    )

    print("\n", aggregation)
    print(table.to_string())

# ============================================================
# 10. Save tables
# ============================================================

tables = {
    "Table_A_primary_results": summary_table,
    "Table_B_area_comparison": comparison,
    "Table_C_individual_confidence_intervals": primary,
    "Table_D_paired_area_effects": effect,
    "Table_E_paired_model_comparisons": paired,
    "Table_F_ranking_stability": rank_table,
    "Table_G_component_removal": removal_table,
    "Table_H_date_specific_count_error": date_table,
    "Table_I_four_image_sensitivity": sensitivity,
}

outputs = {}

for key, table in tables.items():

    path = TAB / f"{key}.csv"

    table.to_csv(path, index=False)

    outputs[key] = {
        "path": str(path),
        "rows": len(table),
        "sha256": sha(path),
    }

    print(f"PASS {key} | {len(table)} rows")

for path in figure_files:

    outputs[path.name] = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha(path),
    }

# ============================================================
# 11. Reporting notes and figure captions
# ============================================================

captions = {
    "Fig_A": (
        "Sensitivity of weed-count mean absolute error "
        "to the minimum predicted component area. "
        "Panel (a) weights acquisition dates equally. "
        "Panel (b) weights individual images equally. "
        "Results are averaged across five training seeds."
    ),
    "Fig_B": (
        "Changes in object-level F1 and small-weed "
        "recall across four minimum component areas "
        "at matching IoU thresholds of 0.50 and 0.25. "
        "Each acquisition date receives equal weight."
    ),
    "Fig_C": (
        "Paired differences between minimum predicted "
        "component areas of 10 and 0 pixels. "
        "Intervals represent 95% percentile bootstrap "
        "intervals across five paired training seeds "
        "conditional on the observed acquisition dates. "
        "Object metrics use an IoU threshold of 0.50."
    ),
    "Fig_D": (
        "Date-specific weed-count mean absolute error "
        "under increasing minimum component areas. "
        "Vertical scales differ across panels."
    ),
    "Fig_E": (
        "Proportions of predicted connected components "
        "and predicted weed pixels removed by excluding "
        "components smaller than 10 pixels. "
        "Proportions are calculated from pooled totals "
        "across images and seeds for each configuration."
    ),
    "method": (
        "Predicted weed regions were extracted using "
        "eight-connected components within valid image "
        "regions. Components smaller than 3, 5 or 10 "
        "pixels were removed in separate sensitivity "
        "analyses. The unfiltered predictions formed "
        "the primary evaluation. Ground-truth instances "
        "and their size categories remained unchanged."
    ),
    "limitations": (
        "Thresholds were evaluated for sensitivity "
        "analysis. No deployment threshold was selected "
        "using held-out results. Confidence intervals "
        "represent seed variability on fixed observed "
        "dates and are not adjusted for multiple comparisons."
    ),
}

notes_path = OUT / "E12_07_publication_notes.json"

notes_path.write_text(
    json.dumps(
        captions,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

outputs["publication_notes"] = {
    "path": str(notes_path),
    "sha256": sha(notes_path),
}

# ============================================================
# 12. Save notebook source
# ============================================================

try:

    cell_source = (
        get_ipython()
        .history_manager
        .input_hist_raw[-1]
    )

    if (
        "E12.07 | PUBLICATION FIGURES AND TABLES"
        in cell_source
    ):

        script_path = OUT / "e12_07_publication.py"

        script_path.write_text(
            cell_source,
            encoding="utf-8"
        )

        outputs["source"] = {
            "path": str(script_path),
            "sha256": sha(script_path),
        }

except Exception as error:

    print("Source capture skipped:", error)

# ============================================================
# 13. Final integrity checks
# ============================================================

require(len(figure_files) == 15, "Expected 15 figure files")
require(len(tables) == 9, "Expected nine tables")

for key, item in outputs.items():

    require(
        sha(item["path"]) == item["sha256"],
        f"Output verification failed: {key}"
    )

final_report = {
    "status": "PASS",
    "experiment": "E12.07",
    "statistics_report": str(STAT_PATH),
    "statistics_report_sha256": sha(STAT_PATH),
    "evaluation_report": str(source_path),
    "evaluation_report_sha256": sha(source_path),
    "arms": ARMS,
    "area_thresholds": AREAS,
    "iou_thresholds": [0.50, 0.25],
    "figure_count": 5,
    "figure_files": len(figure_files),
    "table_count": len(tables),
    "figure_formats": ["PNG", "PDF", "SVG"],
    "png_dpi": 600,
    "ground_truth_filtered": False,
    "outputs": outputs,
    "elapsed_s": time.perf_counter() - START,
}

final_path = OUT / "E12_07_PASS.json"

final_path.write_text(
    json.dumps(
        final_report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 76)
print("FINAL PUBLICATION EXPORT")
print("=" * 76)

print("Figures: 5")
print("Figure files: 15")
print("Tables: 9")
print("Formats: PNG 600 DPI, PDF, SVG")
print("Output:", OUT)
print("Report:", final_path)
print("SHA-256:", sha(final_path))

print(
    f"Elapsed: {time.perf_counter()-START:.1f} s"
)

print(
    "E12.07 PUBLICATION PASS | "
    "5 figures | 9 tables | "
    "component area sensitivity"
)