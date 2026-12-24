# ============================================================
# E10.08 | PUBLICATION FIGURES AND MANUSCRIPT TABLES
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import hashlib
import json
import time

t0 = time.time()

W = Path("/kaggle/working")

ROOT = W / "E10_evaluation"

SEM = ROOT / "semantic_aggregation"
AGR = ROOT / "agricultural_metrics"
STAT = ROOT / "paired_statistics"
ROB = ROOT / "aggregation_robustness"
CORR = ROOT / "metric_correlations"
DATE = ROOT / "date_influence"

OUT = ROOT / "publication"

FIG = OUT / "figures"
TAB = OUT / "tables"

for p in [OUT, FIG, TAB]:
    p.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("E10.08 | PUBLICATION FIGURES AND TABLES")
print("=" * 76)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def verify(folder, filename):

    r = json.loads(
        (folder / filename).read_text()
    )

    require(
        r["status"] == "PASS",
        f"Invalid report: {filename}"
    )

    for name, expected in r["outputs"].items():

        p = folder / name

        require(
            p.exists() and sha(p) == expected,
            f"SHA mismatch: {name}"
        )

    print("PASS", filename)

# ------------------------------------------------------------
# 1. Validate all source evidence
# ------------------------------------------------------------

for folder, name in [
    (SEM, "E10_02_PASS.json"),
    (AGR, "E10_03_PASS.json"),
    (STAT, "E10_04_PASS.json"),
    (ROB, "E10_05_PASS.json"),
    (CORR, "E10_06_PASS.json"),
    (DATE, "E10_07_PASS.json")
]:
    verify(folder, name)

# ------------------------------------------------------------
# 2. Publication settings
# ------------------------------------------------------------

arms = [
    "no_llr",
    "f1",
    "encoder_h2",
    "raw_rgb",
    "raw_rgb_nir",
    "raw_rgb_re",
    "raw_msi"
]

names = {
    "no_llr": "No refinement",
    "f1": "Stage-1",
    "encoder_h2": "Encoder H/2",
    "raw_rgb": "RGB",
    "raw_rgb_nir": "RGB + NIR",
    "raw_rgb_re": "RGB + RE",
    "raw_msi": "Direct five-band"
}

colors = {
    "no_llr": "#64748B",
    "f1": "#0072B2",
    "encoder_h2": "#56B4E9",
    "raw_rgb": "#009E73",
    "raw_rgb_nir": "#E69F00",
    "raw_rgb_re": "#CC79A7",
    "raw_msi": "#D55E00"
}

metric_names = {
    "miou": "mIoU (%)",
    "iou_weed": "Weed IoU (%)",
    "cover_mae_pp": "Cover MAE (pp)",
    "count_mae": "Count MAE (plants/image)"
}

metrics = list(metric_names)

dates = [
    "2023-05-25",
    "2023-05-30",
    "2023-06-06",
    "2023-06-15"
]

date_labels = [
    "25 May", "30 May", "6 June", "15 June"
]

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})

saved_figures = []

def save_figure(fig, name):

    for ext in ["png", "pdf", "svg"]:

        path = FIG / f"{name}.{ext}"

        fig.savefig(
            path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.12
        )

        require(
            path.exists() and path.stat().st_size > 1000,
            f"Figure export failed: {path}"
        )

        saved_figures.append(path)

    plt.show()
    plt.close(fig)

    print("PASS", name)

# ------------------------------------------------------------
# 3. Load results
# ------------------------------------------------------------

ci = pd.read_csv(
    STAT / "E10_04_individual_ci.csv"
)

paired = pd.read_csv(
    STAT / "E10_04_paired_ci.csv"
)

sem = pd.read_csv(
    SEM / "E10_02_fold_by_seed.csv"
)

agr = pd.read_csv(
    AGR / "E10_03_by_date_seed.csv"
)

gt = pd.read_csv(
    AGR / "E10_03_gt_by_date.csv"
).set_index("date").reindex(dates)

date_ci = pd.read_csv(
    DATE / "E10_07_paired_bootstrap.csv"
)

corr = pd.read_csv(
    CORR / "E10_06_model_correlations.csv"
)

macro = (
    ci[ci.aggregation == "date_macro"]
    .pivot(
        index="arm",
        columns="metric",
        values="mean"
    )
    .reindex(arms)
)

pooled = (
    ci[ci.aggregation == "pooled"]
    .pivot(
        index="arm",
        columns="metric",
        values="mean"
    )
    .reindex(arms)
)

require(
    np.isfinite(macro[metrics].to_numpy()).all(),
    "Missing macro results"
)

# ============================================================
# FIGURE A | Aggregation comparison
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 7.2),
    constrained_layout=True
)

y = np.arange(len(arms))

for i, (ax, metric) in enumerate(
    zip(axes.flat, metrics)
):

    for j, arm in enumerate(arms):

        v1 = macro.loc[arm, metric]
        v2 = pooled.loc[arm, metric]

        ax.plot(
            [v1, v2],
            [j, j],
            color="#BBC6D1",
            linewidth=1.5,
            zorder=1
        )

    ax.scatter(
        macro[metric],
        y,
        s=38,
        color="#0072B2",
        marker="o",
        label="Date-macro",
        zorder=3
    )

    ax.scatter(
        pooled[metric],
        y,
        s=38,
        color="#D55E00",
        marker="s",
        label="Pooled",
        zorder=3
    )

    ax.set_yticks(
        y,
        [names[a] for a in arms]
    )

    ax.invert_yaxis()

    ax.set_xlabel(metric_names[metric])

    ax.set_title(
        f"({chr(97+i)}) {metric_names[metric]}",
        loc="left",
        fontweight="bold"
    )

    ax.grid(
        axis="x",
        alpha=0.25,
        linestyle="--"
    )

    ax.margins(x=0.15, y=0.13)

    if i == 0:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.23),
            ncol=2,
            frameon=False
        )

save_figure(
    fig,
    "Fig_A_Aggregation_comparison"
)

# ============================================================
# FIGURE B | Task-specific trade-offs
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.6)
)

markers = ["o", "s", "^", "D", "P", "X", "v"]

for i, (ax, metric) in enumerate(
    zip(axes, ["cover_mae_pp", "count_mae"])
):

    for j, arm in enumerate(arms):

        ax.scatter(
            macro.loc[arm, "miou"],
            macro.loc[arm, metric],
            s=85,
            color=colors[arm],
            marker=markers[j],
            edgecolor="white",
            linewidth=0.7,
            label=names[arm],
            zorder=3
        )

    ax.set_xlabel("Date-macro mIoU (%)")

    ax.set_ylabel(metric_names[metric])

    ax.set_title(
        f"({chr(97+i)}) "
        + (
            "Weed-cover estimation"
            if i == 0
            else "Weed counting"
        ),
        loc="left",
        fontweight="bold"
    )

    ax.grid(alpha=0.25, linestyle="--")

    ax.margins(x=0.12, y=0.14)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.01),
    ncol=4,
    frameon=False
)

fig.tight_layout(rect=[0, 0.14, 1, 1])

save_figure(
    fig,
    "Fig_B_Segmentation_agricultural_tradeoffs"
)

# ============================================================
# FIGURE C | Acquisition-date heatmaps
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 8),
    constrained_layout=True
)

for i, (ax, metric) in enumerate(
    zip(axes.flat, metrics)
):

    source = (
        sem
        if metric in ["miou", "iou_weed"]
        else agr
    )

    table = (
        source.pivot_table(
            index="arm",
            columns="date",
            values=metric,
            aggfunc="mean"
        )
        .reindex(index=arms, columns=dates)
    )

    values = table.to_numpy()

    cmap = (
        "Blues"
        if metric in ["miou", "iou_weed"]
        else "Oranges"
    )

    im = ax.imshow(
        values,
        cmap=cmap,
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(4),
        date_labels
    )

    ax.set_yticks(
        np.arange(7),
        [names[a] for a in arms]
    )

    for row in range(7):

        for col in range(4):

            value = values[row, col]

            rgba = im.cmap(im.norm(value))

            luminance = (
                0.2126 * rgba[0]
                + 0.7152 * rgba[1]
                + 0.0722 * rgba[2]
            )

            text_color = (
                "white"
                if luminance < 0.5
                else "#152536"
            )

            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8
            )

    ax.set_title(
        f"({chr(97+i)}) {metric_names[metric]}",
        loc="left",
        fontweight="bold"
    )

    fig.colorbar(
        im,
        ax=ax,
        shrink=0.82,
        pad=0.025
    )

save_figure(
    fig,
    "Fig_C_Acquisition_date_heatmaps"
)

# ============================================================
# FIGURE D | Date omission forest plot
# ============================================================

scenarios = ["none"] + dates

scenario_labels = [
    "All dates",
    "Omit 25 May",
    "Omit 30 May",
    "Omit 6 June",
    "Omit 15 June"
]

contrasts = [
    (
        "raw_msi",
        "no_llr",
        "Direct five-band vs. no refinement"
    ),
    (
        "raw_rgb_nir",
        "raw_msi",
        "RGB + NIR vs. direct five-band"
    )
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.4),
    constrained_layout=True
)

for i, (arm, ref, title) in enumerate(contrasts):

    ax = axes[i]

    d = (
        date_ci[
            (date_ci.arm == arm)
            & (date_ci.reference == ref)
            & (date_ci.metric == "miou")
        ]
        .set_index("excluded_date")
        .reindex(scenarios)
    )

    require(
        d.mean_delta.notna().all(),
        "Missing date omission contrast"
    )

    y = np.arange(len(d))

    for j, (_, row) in enumerate(d.iterrows()):

        color = (
            "#D55E00"
            if j == 4
            else "#0072B2"
        )

        ax.errorbar(
            row.mean_delta,
            j,
            xerr=np.array([[
                row.mean_delta - row.ci_low
            ], [
                row.ci_high - row.mean_delta
            ]]),
            fmt="o",
            color=color,
            capsize=4,
            markersize=6,
            linewidth=1.6
        )

    ax.axvline(
        0,
        color="#333333",
        linestyle="--",
        linewidth=1
    )

    ax.set_yticks(y, scenario_labels)

    ax.invert_yaxis()

    ax.set_xlabel("Paired mIoU difference (pp)")

    ax.set_title(
        f"({chr(97+i)}) {title}",
        loc="left",
        fontsize=9,
        fontweight="bold"
    )

    ax.grid(axis="x", alpha=0.25)

    ax.margins(x=0.15, y=0.2)

save_figure(
    fig,
    "Fig_D_Date_omission_bootstrap"
)

# ============================================================
# FIGURE E | Dataset composition
# ============================================================

fig, ax = plt.subplots(
    figsize=(8.5, 4.6),
    constrained_layout=True
)

x = np.arange(4)
width = 0.24

columns = [
    ("image_share_pct", "Images", "#0072B2"),
    ("object_share_pct", "Weed instances", "#009E73"),
    ("weed_pixel_share_pct", "Weed pixels", "#D55E00")
]

for i, (col, label, color) in enumerate(columns):

    bars = ax.bar(
        x + (i-1) * width,
        gt[col],
        width=width,
        label=label,
        color=color
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        fontsize=8,
        padding=3
    )

ax.set_xticks(x, date_labels)

ax.set_ylabel("Share of dataset total (%)")

ax.set_ylim(0, 65)

ax.legend(
    ncol=3,
    frameon=False,
    loc="upper left"
)

ax.grid(axis="y", alpha=0.2)

ax.set_axisbelow(True)

save_figure(
    fig,
    "Fig_E_Dataset_composition"
)

# ============================================================
# FIGURE F | Correlation between metrics
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(8.5, 3.7),
    constrained_layout=True
)

for i, aggregation in enumerate([
    "date_macro", "pooled"
]):

    ax = axes[i]

    d = (
        corr[corr.aggregation == aggregation]
        .pivot(
            index="pixel_metric",
            columns="agricultural_metric",
            values="spearman_rho"
        )
        .reindex(
            index=["miou", "iou_weed"],
            columns=["cover_mae_pp", "count_mae"]
        )
    )

    values = d.to_numpy()

    im = ax.imshow(
        values,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        [0, 1],
        ["Cover MAE", "Count MAE"]
    )

    ax.set_yticks(
        [0, 1],
        ["mIoU", "Weed IoU"]
    )

    for row in range(2):

        for col in range(2):

            v = values[row, col]

            ax.text(
                col,
                row,
                f"{v:.3f}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=(
                    "white"
                    if abs(v) > 0.6
                    else "#182433"
                )
            )

    ax.set_title(
        "(a) Date-macro"
        if i == 0
        else "(b) Pooled",
        loc="left",
        fontweight="bold"
    )

fig.colorbar(
    im,
    ax=axes,
    label="Spearman correlation",
    shrink=0.85
)

save_figure(
    fig,
    "Fig_F_Pixel_agricultural_correlations"
)

# ============================================================
# 11. Publication-ready tables
# ============================================================

tables = {}

for aggregation in ["date_macro", "pooled"]:

    d = ci[
        (ci.aggregation == aggregation)
        & ci.metric.isin(metrics)
    ].copy()

    d["estimate"] = d.apply(
        lambda row: (
            f"{row['mean']:.3f} "
            f"[{row.ci_low:.3f}, {row.ci_high:.3f}]"
        ),
        axis=1
    )

    table = d.pivot(
        index="arm",
        columns="metric",
        values="estimate"
    ).reindex(
        index=arms,
        columns=metrics
    )

    table = table.rename(
        index=names,
        columns=metric_names
    )

    table.index.name = "Configuration"

    tables[
        f"Table_{aggregation}_95CI.csv"
    ] = table.reset_index()

for metric in metrics:

    source = (
        sem if metric in ["miou", "iou_weed"]
        else agr
    )

    table = source.pivot_table(
        index="arm",
        columns="date",
        values=metric,
        aggfunc="mean"
    ).reindex(
        index=arms,
        columns=dates
    )

    table = table.rename(index=names)

    table.columns = date_labels

    table.index.name = "Configuration"

    tables[
        f"Table_by_date_{metric}.csv"
    ] = table.round(4).reset_index()

focus = paired[
    paired.metric.isin(metrics)
].copy()

focus["arm"] = focus.arm.map(names)
focus["reference"] = focus.reference.map(names)

tables["Table_paired_contrasts.csv"] = focus

tables["Table_dataset_composition.csv"] = (
    gt.reset_index()
)

for filename, table in tables.items():

    table.to_csv(
        TAB / filename,
        index=False,
        encoding="utf-8-sig"
    )

# ============================================================
# 12. Figure captions
# ============================================================

captions = {
    "Figure A":
        "Comparison of date-macro and pooled estimates "
        "across seven refinement configurations. "
        "Pooled segmentation scores use accumulated confusion "
        "matrices. Pooled agricultural errors assign equal "
        "weight to each image.",

    "Figure B":
        "Relationship between date-macro segmentation accuracy "
        "and agricultural estimation errors. Each point represents "
        "the mean performance of one configuration across five seeds.",

    "Figure C":
        "Segmentation and agricultural estimation performance "
        "by held-out acquisition date. Values are averaged across "
        "five random seeds.",

    "Figure D":
        "Sensitivity of paired mIoU differences to the omission "
        "of individual acquisition dates from the aggregation. "
        "Error bars represent 95% paired seed-bootstrap intervals. "
        "Models were not retrained for this analysis.",

    "Figure E":
        "Contribution of each acquisition date to the total "
        "number of images, annotated weed instances and annotated "
        "weed pixels in WeedsGalore.",

    "Figure F":
        "Spearman rank correlations between segmentation scores "
        "and agricultural estimation errors across seven model "
        "configurations. Negative values indicate that higher "
        "segmentation scores tend to accompany lower errors."
}

(OUT / "Figure_captions.json").write_text(
    json.dumps(captions, indent=2)
)

# ============================================================
# 13. Verify exported files
# ============================================================

require(
    len(saved_figures) == 18,
    "Expected six figures in three formats"
)

require(
    len(tables) == 8,
    "Expected eight manuscript tables"
)

all_files = (
    saved_figures
    + [TAB / name for name in tables]
    + [OUT / "Figure_captions.json"]
)

report = {
    "status": "PASS",
    "figures": 6,
    "figure_formats": ["PNG", "PDF", "SVG"],
    "png_dpi": 600,
    "tables": len(tables),
    "model_labels": names,
    "outputs": {
        p.relative_to(OUT).as_posix(): sha(p)
        for p in all_files
    },
    "elapsed_seconds": time.time() - t0
}

report_path = OUT / "E10_08_PASS.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    )
)

print("\n" + "=" * 76)

print("Figures:", len(saved_figures))
print("Tables:", len(tables))
print("Output:", OUT)
print("Report:", report_path)
print(f"Elapsed: {time.time()-t0:.1f} s")

print(
    "E10.08 PUBLICATION EXPORT PASS"
    " | 6 figures"
    " | PNG 600 DPI + PDF + SVG"
    " | 8 tables"
)