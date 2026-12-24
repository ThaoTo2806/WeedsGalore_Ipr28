# ============================================================
# E11.07 | PARETO ANALYSIS AND PUBLICATION FIGURES
# ============================================================

from pathlib import Path
import hashlib
import json
import time
import string

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

START = time.perf_counter()

WORK = Path("/kaggle/working")
ROOT = WORK / "E11_evaluation"
OUT = ROOT / "publication"

FIG = OUT / "figures"
TAB = OUT / "tables"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

EXPECTED_AUDIT_SHA = (
    "dc8a05b974a78e601548903dd62ffc2ebb6eebec91f4081260ee9a19dd0000b8"
)

ARMS = [
    "no_llr",
    "f1",
    "encoder_h2",
    "raw_rgb",
    "raw_rgb_nir",
    "raw_rgb_re",
    "raw_msi",
]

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

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )

print("=" * 76)
print("E11.07 | PARETO ANALYSIS AND PUBLICATION FIGURES")
print("=" * 76)

# ============================================================
# 1. Verify evidence
# ============================================================

audit_path = ROOT / "validation/E11_06_PASS.json"

require(
    sha(audit_path) == EXPECTED_AUDIT_SHA,
    "E11.06 report SHA mismatch"
)

audit = read_json(audit_path)

require(audit["status"] == "PASS", "E11.06 not passed")

for key, item in audit["outputs"].items():

    require(
        sha(item["path"]) == item["sha256"],
        f"Audit evidence mismatch: {key}"
    )

timing_path = Path(audit["timing_report"])

require(
    sha(timing_path) == audit["timing_report_sha256"],
    "E11.05 report mismatch"
)

timing_report = read_json(timing_path)

complexity_path = ROOT / "complexity/E11_04_PASS.json"

require(
    sha(complexity_path)
    == audit["complexity_report_sha256"],
    "E11.04 report mismatch"
)

complexity_report = read_json(complexity_path)

for report in [timing_report, complexity_report]:

    require(report["status"] == "PASS", "Invalid report")

    for key, item in report["outputs"].items():

        require(
            sha(item["path"]) == item["sha256"],
            f"Output mismatch: {key}"
        )

protocol_path = Path(timing_report["protocol"])

require(
    sha(protocol_path) == audit["protocol_sha256"],
    "Protocol mismatch"
)

protocol = read_json(protocol_path)

quality_path = Path(protocol["quality_reference"])

require(
    sha(quality_path)
    == protocol["quality_reference_sha256"],
    "Quality reference mismatch"
)

print("PASS E11.04 complexity")
print("PASS E11.05 timing")
print("PASS E11.06 validation")
print("PASS locked E10 quality references")

# ============================================================
# 2. Load tables
# ============================================================

def load_output(report, key):
    return pd.read_csv(
        report["outputs"][key]["path"]
    )

timing = load_output(timing_report, "summary")
rounds = load_output(timing_report, "rounds")

complexity = load_output(
    complexity_report, "summary"
)

stability = load_output(audit, "round_stability")
thermal = load_output(audit, "thermal_audit")

quality = pd.read_csv(quality_path)

print("\n[1] QUALITY REFERENCE SCHEMA")
print("Columns:", quality.columns.tolist())

# Support long-format quality references.
if (
    "metric" in quality.columns
    and "arm" in quality.columns
    and "miou" not in quality.columns
):

    if "aggregation" in quality.columns:
        quality = quality.loc[
            quality.aggregation.eq("date_macro")
        ].copy()

    value_candidates = [
        c for c in [
            "mean", "value", "mean_value", "estimate"
        ]
        if c in quality.columns
    ]

    require(
        len(value_candidates) > 0,
        "Cannot identify quality value column"
    )

    quality = quality.pivot(
        index="arm",
        columns="metric",
        values=value_candidates[0]
    ).reset_index()

if "aggregation" in quality.columns:

    quality = quality.loc[
        quality.aggregation.eq("date_macro")
    ].copy()

required_quality = [
    "arm",
    "miou",
    "iou_weed",
    "cover_mae_pp",
    "count_mae",
]

require(
    set(required_quality).issubset(quality.columns),
    f"Unexpected quality schema: {quality.columns.tolist()}"
)

quality = quality[required_quality].copy()

for table in [quality, timing, complexity, stability]:

    require(
        len(table) == 7
        and set(table.arm) == set(ARMS)
        and table.arm.nunique() == 7,
        "Incomplete model coverage"
    )

# ============================================================
# 3. Merge E10 quality and E11 efficiency
# ============================================================

data = quality.merge(
    timing[[
        "arm",
        "samples",
        "mean_ms",
        "median_ms",
        "p95_ms",
        "fps",
        "peak_allocated_MiB",
        "peak_reserved_MiB",
    ]],
    on="arm",
    validate="one_to_one"
)

data = data.merge(
    complexity[[
        "arm",
        "total_params",
        "params_M",
        "mac_based_gmacs",
        "counted_gflops",
    ]],
    on="arm",
    validate="one_to_one"
)

data = data.merge(
    stability[[
        "arm",
        "round_1_ms",
        "round_2_ms",
        "round_3_ms",
        "mean_round_median_ms",
        "round_sd_ms",
        "round_cv_pct",
        "round3_minus_round1_pct",
    ]],
    on="arm",
    validate="one_to_one"
)

data = data.set_index("arm").loc[ARMS].reset_index()

data.insert(
    1, "model",
    data.arm.map(LABELS)
)

require(
    data.samples.eq(300).all(),
    "Timing coverage mismatch"
)

require(
    np.isfinite(
        data.select_dtypes(include=np.number).to_numpy()
    ).all(),
    "Non-finite metric"
)

# Numerical cross-check against E10.03/E10.04.
expected_quality = {
    "no_llr": [72.9001, 55.4298, 2.18268, 33.2823],
    "f1": [74.3231, 58.8583, 1.46503, 27.7365],
    "encoder_h2": [73.9486, 57.7755, 1.99792, 36.3250],
    "raw_rgb": [74.5544, 58.3140, 2.23213, 31.7188],
    "raw_rgb_nir": [75.1232, 58.9329, 1.91398, 28.4406],
    "raw_rgb_re": [74.4037, 57.4928, 3.03953, 51.9271],
    "raw_msi": [74.8008, 58.0629, 2.62896, 45.9552],
}

for arm, expected in expected_quality.items():

    observed = data.loc[
        data.arm.eq(arm),
        required_quality[1:]
    ].to_numpy(dtype=float)[0]

    require(
        np.allclose(
            observed,
            expected,
            rtol=0,
            atol=0.0002
        ),
        f"{arm}: E10 quality mismatch"
    )

print("\n[2] MERGED PUBLICATION TABLE")

print(
    data[[
        "model",
        "miou",
        "iou_weed",
        "cover_mae_pp",
        "count_mae",
        "params_M",
        "mac_based_gmacs",
        "median_ms",
        "p95_ms",
        "fps",
        "peak_allocated_MiB",
    ]].round(4).to_string(index=False)
)

# ============================================================
# 4. Pareto analysis
# ============================================================

OBJECTIVES = {
    "miou": "max",
    "iou_weed": "max",
    "cover_mae_pp": "min",
    "count_mae": "min",
}

LATENCIES = [
    "median_ms",
    "mean_round_median_ms",
    "mean_ms",
    "p95_ms",
    "round_1_ms",
    "round_2_ms",
    "round_3_ms",
]

def pareto_table(df, metric, direction, latency):

    rows = []

    for _, a in df.iterrows():

        dominated_by = []

        for _, b in df.iterrows():

            if a.arm == b.arm:
                continue

            faster_or_equal = b[latency] <= a[latency]

            if direction == "max":

                quality_or_equal = b[metric] >= a[metric]

                strictly_better = (
                    b[latency] < a[latency]
                    or b[metric] > a[metric]
                )

            else:

                quality_or_equal = b[metric] <= a[metric]

                strictly_better = (
                    b[latency] < a[latency]
                    or b[metric] < a[metric]
                )

            if (
                faster_or_equal
                and quality_or_equal
                and strictly_better
            ):
                dominated_by.append(b.arm)

        rows.append({
            "arm": a.arm,
            "model": a.model,
            "metric": metric,
            "direction": direction,
            "latency_definition": latency,
            "quality_value": a[metric],
            "latency_ms": a[latency],
            "pareto": len(dominated_by) == 0,
            "dominated_by": ", ".join(dominated_by),
        })

    return pd.DataFrame(rows)

pareto = pd.concat([
    pareto_table(data, metric, direction, latency)
    for metric, direction in OBJECTIVES.items()
    for latency in LATENCIES
], ignore_index=True)

require(
    len(pareto) == 7 * 4 * 7,
    "Pareto evaluation coverage mismatch"
)

primary = pareto.loc[
    pareto.latency_definition.eq("median_ms")
].copy()

print("\n" + "=" * 76)
print("[3] PRIMARY PARETO FRONTS")
print("=" * 76)

for metric in OBJECTIVES:

    g = primary.loc[
        primary.metric.eq(metric)
    ].sort_values("latency_ms")

    print(f"\n{metric}")

    print(
        g[[
            "model",
            "quality_value",
            "latency_ms",
            "pareto",
            "dominated_by",
        ]].round(4).to_string(index=False)
    )

    print(
        "Pareto front:",
        " | ".join(g.loc[g.pareto, "model"])
    )

# ============================================================
# 5. Pareto sensitivity across latency definitions
# ============================================================

print("\n" + "=" * 76)
print("[4] PARETO SENSITIVITY")
print("=" * 76)

sensitivity = pareto.pivot(
    index=["arm", "metric"],
    columns="latency_definition",
    values="pareto"
).reset_index()

sensitivity["pareto_rounds"] = (
    sensitivity[[
        "round_1_ms",
        "round_2_ms",
        "round_3_ms"
    ]].sum(axis=1)
)

sensitivity["all_three_rounds"] = (
    sensitivity.pareto_rounds.eq(3)
)

sensitivity["same_median_and_mean_round"] = (
    sensitivity.median_ms
    == sensitivity.mean_round_median_ms
)

for metric in OBJECTIVES:

    g = sensitivity.loc[
        sensitivity.metric.eq(metric)
    ].set_index("arm").loc[ARMS]

    print(f"\n{metric}")

    print(
        g[[
            "median_ms",
            "mean_round_median_ms",
            "p95_ms",
            "pareto_rounds",
            "all_three_rounds",
        ]].to_string()
    )

# ============================================================
# 6. Main scientific contrasts
# ============================================================

pairs = [
    ("raw_msi", "no_llr"),
    ("raw_rgb_nir", "no_llr"),
    ("raw_rgb_nir", "raw_msi"),
    ("raw_rgb_nir", "f1"),
    ("raw_rgb_nir", "raw_rgb"),
    ("raw_msi", "f1"),
    ("raw_rgb_re", "f1"),
]

indexed = data.set_index("arm")

contrast_rows = []

for arm, ref in pairs:

    a = indexed.loc[arm]
    b = indexed.loc[ref]

    contrast_rows.append({
        "arm": arm,
        "reference": ref,
        "delta_miou_pp": a.miou - b.miou,
        "delta_weed_iou_pp": a.iou_weed - b.iou_weed,
        "delta_cover_mae_pp": (
            a.cover_mae_pp - b.cover_mae_pp
        ),
        "delta_count_mae": (
            a.count_mae - b.count_mae
        ),
        "delta_params": int(
            a.total_params - b.total_params
        ),
        "delta_gmacs_pct": 100 * (
            a.mac_based_gmacs / b.mac_based_gmacs - 1
        ),
        "delta_median_ms": (
            a.median_ms - b.median_ms
        ),
        "delta_median_pct": 100 * (
            a.median_ms / b.median_ms - 1
        ),
        "delta_mean_round_median_ms": (
            a.mean_round_median_ms
            - b.mean_round_median_ms
        ),
        "delta_p95_ms": (
            a.p95_ms - b.p95_ms
        ),
        "delta_peak_MiB": (
            a.peak_allocated_MiB
            - b.peak_allocated_MiB
        ),
    })

contrasts = pd.DataFrame(contrast_rows)

print("\n[5] SCIENTIFIC CONTRASTS")

print(
    contrasts.round(4).to_string(index=False)
)

# ============================================================
# 7. Publication figure settings
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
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

def save_figure(fig, name):

    for ext in ["png", "pdf", "svg"]:

        path = FIG / f"{name}.{ext}"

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

    print("PASS", name)

    plt.show()
    plt.close(fig)

def model_handles():

    return [
        Line2D(
            [0], [0],
            marker=MARKERS[arm],
            color="none",
            markerfacecolor=COLORS[arm],
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=9,
            label=LABELS[arm]
        )
        for arm in ARMS
    ]

# ============================================================
# 8. Three primary Pareto figures
# ============================================================

print("\n[6] PUBLICATION FIGURES")

plot_specs = [
    (
        "miou",
        "Date-macro mIoU (%)",
        "Segmentation accuracy and inference latency",
        "Fig_A_mIoU_latency_Pareto"
    ),
    (
        "cover_mae_pp",
        "Date-macro cover MAE (pp)",
        "Weed-cover estimation and inference latency",
        "Fig_B_Cover_MAE_latency_Pareto"
    ),
    (
        "count_mae",
        "Date-macro count MAE (plants/image)",
        "Weed counting and inference latency",
        "Fig_C_Count_MAE_latency_Pareto"
    ),
]

for metric, ylabel, title, filename in plot_specs:

    fig, ax = plt.subplots(figsize=(8.3, 4.8))

    subset = primary.loc[
        primary.metric.eq(metric)
    ].copy()

    front = subset.loc[
        subset.pareto
    ].sort_values("latency_ms")

    ax.plot(
        front.latency_ms,
        front.quality_value,
        color="#64748B",
        linewidth=1.3,
        linestyle="--",
        zorder=1,
    )

    for arm in ARMS:

        row = indexed.loc[arm]

        x = row.median_ms
        y = row[metric]

        ax.scatter(
            x, y,
            marker=MARKERS[arm],
            color=COLORS[arm],
            s=105,
            edgecolor="white",
            linewidth=0.7,
            zorder=4
        )

    ax.set_title(
        title,
        loc="left",
        fontweight="bold",
        pad=13
    )

    ax.set_xlabel("Median forward latency (ms/image)")
    ax.set_ylabel(ylabel)

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.6,
        alpha=0.26
    )

    ax.set_axisbelow(True)

    ax.margins(x=0.08, y=0.12)

    handles = model_handles()

    handles.append(
        Line2D(
            [0], [0],
            color="#64748B",
            linewidth=1.3,
            linestyle="--",
            label="Observed Pareto front"
        )
    )

    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
    )

    fig.tight_layout()

    save_figure(fig, filename)

# ============================================================
# 9. Round stability figure
# ============================================================

fig, ax = plt.subplots(figsize=(8.4, 4.9))

for arm in ARMS:

    row = indexed.loc[arm]

    values = [
        row.round_1_ms,
        row.round_2_ms,
        row.round_3_ms,
    ]

    ax.plot(
        [1, 2, 3],
        values,
        color=COLORS[arm],
        marker=MARKERS[arm],
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=0.5,
        linewidth=1.6,
        label=LABELS[arm]
    )

ax.set_xticks([1, 2, 3])
ax.set_xticklabels(["Round 1", "Round 2", "Round 3"])

ax.set_ylabel("Median forward latency (ms/image)")

ax.set_title(
    "Inference latency across measurement rounds",
    loc="left",
    fontweight="bold",
    pad=12
)

ax.grid(
    True,
    linestyle="--",
    linewidth=0.6,
    alpha=0.28
)

ax.legend(
    loc="center left",
    bbox_to_anchor=(1.01, 0.5),
    frameon=False
)

fig.tight_layout()

save_figure(
    fig,
    "Fig_D_Latency_round_stability"
)

# ============================================================
# 10. Temperature and latency drift
# ============================================================

thermal = thermal.sort_values("sequence")

fig, axes = plt.subplots(
    2, 1,
    figsize=(9.0, 6.0),
    sharex=True
)

ax = axes[0]

ax.plot(
    thermal.sequence,
    thermal["after_temperature.gpu"],
    color="#B45309",
    linewidth=1.6,
    marker="o",
    markersize=4,
)

ax.set_ylabel("GPU temperature (°C)")

ax.set_title(
    "(a) GPU temperature after each timing block",
    loc="left",
    fontweight="bold"
)

ax = axes[1]

for arm in ARMS:

    g = thermal.loc[
        thermal.arm.eq(arm)
    ]

    ax.scatter(
        g.sequence,
        g.relative_latency_pct,
        color=COLORS[arm],
        marker=MARKERS[arm],
        s=65,
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
    )

ax.axhline(
    0,
    color="#64748B",
    linewidth=0.9,
    linestyle="--"
)

ax.set_ylabel("Relative latency (%)")
ax.set_xlabel("Measurement block")

ax.set_title(
    "(b) Latency relative to each model's mean round median",
    loc="left",
    fontweight="bold"
)

for ax in axes:

    for boundary in [7.5, 14.5]:

        ax.axvline(
            boundary,
            color="#94A3B8",
            linewidth=1,
            linestyle=":"
        )

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.5,
        alpha=0.25
    )

    ax.set_xlim(0.5, 21.5)

axes[1].set_xticks(range(1, 22))

fig.legend(
    handles=model_handles(),
    loc="lower center",
    bbox_to_anchor=(0.5, -0.045),
    ncol=4,
    frameon=False,
)

fig.tight_layout(rect=[0, 0.08, 1, 1])

save_figure(
    fig,
    "Fig_E_Temperature_latency_drift"
)

# ============================================================
# 11. Export publication tables
# ============================================================

paper_table = data[[
    "model",
    "miou",
    "iou_weed",
    "cover_mae_pp",
    "count_mae",
    "params_M",
    "mac_based_gmacs",
    "counted_gflops",
    "median_ms",
    "p95_ms",
    "fps",
    "peak_allocated_MiB",
]].copy()

pareto_matrix = primary.pivot(
    index="arm",
    columns="metric",
    values="pareto"
).loc[ARMS].reset_index()

tables = {
    "Table_A_full_results": data,
    "Table_B_publication_summary": paper_table,
    "Table_C_primary_pareto": primary,
    "Table_D_pareto_matrix": pareto_matrix,
    "Table_E_pareto_sensitivity": sensitivity,
    "Table_F_all_pareto_evaluations": pareto,
    "Table_G_scientific_contrasts": contrasts,
    "Table_H_round_stability": stability,
}

outputs = {}

for name, table in tables.items():

    path = TAB / f"{name}.csv"

    table.to_csv(path, index=False)

    outputs[name] = {
        "path": str(path),
        "sha256": sha(path),
        "rows": len(table),
    }

for path in figure_files:

    outputs[path.name] = {
        "path": str(path),
        "sha256": sha(path),
        "bytes": path.stat().st_size,
    }

# ============================================================
# 12. Reporting notes
# ============================================================

notes = {
    "quality": (
        "Date-macro estimates across four acquisition "
        "dates and five training seeds."
    ),
    "timing": (
        "Tesla T4, FP32, batch size 1, "
        "5 x 600 x 600 input, no TTA, "
        "300 timed forwards per configuration."
    ),
    "timing_checkpoint": (
        "One verified checkpoint per configuration "
        "from the 25 May fold and seed 0."
    ),
    "primary_latency": (
        "Median of all 300 timed forward passes."
    ),
    "pareto_definition": (
        "A configuration is non-dominated when no other "
        "configuration is at least as good on both "
        "objectives and strictly better on at least one."
    ),
    "pareto_limit": (
        "Pareto membership is based on point estimates. "
        "It does not establish statistically reliable "
        "speed superiority."
    ),
    "sensitivity": (
        "Pareto fronts are recomputed using individual "
        "round medians, mean round medians, mean latency "
        "and p95 latency."
    ),
    "thermal_limit": (
        "Latency increased across rounds. Temperature "
        "and measurement order were associated with "
        "relative latency."
    ),
    "memory": (
        "Maximum PyTorch peak allocated GPU memory "
        "across three measurement rounds."
    ),
    "flops": (
        "Counted GFLOPs use two FLOPs per MAC. "
        "Unsupported arithmetic operations are excluded."
    ),
    "jetson": "Not measured.",
}

notes_path = OUT / "E11_07_reporting_notes.json"

notes_path.write_text(
    json.dumps(notes, indent=2),
    encoding="utf-8"
)

outputs["reporting_notes"] = {
    "path": str(notes_path),
    "sha256": sha(notes_path),
}

# ============================================================
# 13. Final verification
# ============================================================

require(len(figure_files) == 15, "Expected 15 figure files")
require(len(tables) == 8, "Expected 8 tables")
require(len(primary) == 28, "Expected 28 primary results")

fronts = {}

for metric in OBJECTIVES:

    g = primary.loc[
        primary.metric.eq(metric)
        & primary.pareto
    ].sort_values("latency_ms")

    require(len(g) >= 1, f"Missing front: {metric}")

    fronts[metric] = g.arm.tolist()

for key, item in outputs.items():

    require(
        sha(item["path"]) == item["sha256"],
        f"Export verification failed: {key}"
    )

report = {
    "status": "PASS",
    "experiment": "E11.07",
    "audit_sha256": sha(audit_path),
    "timing_report_sha256": sha(timing_path),
    "complexity_report_sha256": sha(complexity_path),
    "quality_reference_sha256": sha(quality_path),
    "arms": ARMS,
    "quality_aggregation": "date_macro",
    "primary_latency": "median_ms",
    "pareto_fronts": fronts,
    "pareto_evaluations": len(pareto),
    "primary_pareto_records": len(primary),
    "figure_count": 5,
    "figure_files": len(figure_files),
    "table_count": len(tables),
    "outputs": outputs,
    "elapsed_s": time.perf_counter() - START,
}

report_path = OUT / "E11_07_PASS.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 76)
print("FINAL PARETO SUMMARY")
print("=" * 76)

print(pareto_matrix.to_string(index=False))

for metric, arms in fronts.items():

    print(
        f"{metric:16s}:",
        " | ".join(LABELS[a] for a in arms)
    )

print("\nFigures:", len(figure_files))
print("Tables:", len(tables))
print("Output:", OUT)
print("Report:", report_path)
print("SHA-256:", sha(report_path))
print(f"Elapsed: {time.perf_counter()-START:.1f} s")

print(
    "E11.07 PUBLICATION PASS | "
    "7 arms | 4 objectives | "
    "5 figures | 8 tables | Pareto sensitivity"
)