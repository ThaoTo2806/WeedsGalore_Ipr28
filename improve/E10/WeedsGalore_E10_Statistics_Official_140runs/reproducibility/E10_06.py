# ============================================================
# E10.06 | PIXEL METRICS VS AGRICULTURAL METRICS
# ============================================================

from pathlib import Path
from scipy.stats import spearmanr, kendalltau
import pandas as pd
import numpy as np
import hashlib
import json
import time

t0 = time.time()

W = Path("/kaggle/working")

AGR = W / "E10_evaluation/agricultural_metrics"
STAT = W / "E10_evaluation/paired_statistics"
ROB = W / "E10_evaluation/aggregation_robustness"

OUT = W / "E10_evaluation/metric_correlations"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("E10.06 | PIXEL VS AGRICULTURAL METRICS")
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

    report = json.loads(
        (folder / filename).read_text()
    )

    require(
        report["status"] == "PASS",
        f"Invalid report: {filename}"
    )

    for name, expected in report["outputs"].items():

        p = folder / name

        require(
            p.exists() and sha(p) == expected,
            f"SHA mismatch: {name}"
        )

    print(f"PASS {filename}")

    return report

# ============================================================
# 1. Verify previous results
# ============================================================

agr_report = verify(AGR, "E10_03_PASS.json")

stat_report = verify(STAT, "E10_04_PASS.json")

rob_report = verify(ROB, "E10_05_PASS.json")

arms = stat_report["arms"]

seed_df = pd.read_csv(
    STAT / "E10_04_all_metrics_by_seed.csv"
)

df = pd.read_csv(
    AGR / "E10_03_per_image.csv"
)

require(len(seed_df) == 70, "Expected 70 seed records")

require(len(df) == 5460, "Expected 5460 image records")

require(
    not df.duplicated(
        ["arm", "seed", "name"]
    ).any(),
    "Duplicate image records"
)

require(
    df.name.nunique() == 156,
    "Expected 156 unique images"
)

print("\nPASS 7 arms | 5 seeds | 156 images")

# ============================================================
# 2. Correlation helper
# ============================================================

def correlation(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    n = len(x)

    if (
        n < 3
        or np.unique(x).size < 2
        or np.unique(y).size < 2
    ):
        return {
            "n": n,
            "spearman_rho": np.nan,
            "kendall_tau": np.nan
        }

    return {
        "n": n,
        "spearman_rho": float(
            spearmanr(x, y).statistic
        ),
        "kendall_tau": float(
            kendalltau(x, y).statistic
        )
    }

pairs = [
    ("miou", "cover_mae_pp"),
    ("miou", "count_mae"),
    ("iou_weed", "cover_mae_pp"),
    ("iou_weed", "count_mae")
]

# ============================================================
# 3. Model-level association
# ============================================================

print("\n[1] MODEL-LEVEL CORRELATION")
print("Unit: 7 model configurations")
print("Negative rho: higher IoU associated with lower error")

model_rows = []
model_means = []

metrics = [
    "miou",
    "iou_weed",
    "cover_mae_pp",
    "count_mae"
]

for aggregation in ["date_macro", "pooled"]:

    d = seed_df[
        seed_df.aggregation == aggregation
    ]

    means = (
        d.groupby("arm")[metrics]
        .mean()
        .reindex(arms)
    )

    require(
        not means.isna().any().any(),
        "Missing model metrics"
    )

    tmp = means.reset_index()
    tmp["aggregation"] = aggregation

    model_means.append(tmp)

    print(f"\n{aggregation}")
    print(means.round(4).to_string())

    for x, y in pairs:

        result = correlation(
            means[x],
            means[y]
        )

        model_rows.append({
            "aggregation": aggregation,
            "pixel_metric": x,
            "agricultural_metric": y,
            **result
        })

model_corr = pd.DataFrame(model_rows)

model_means = pd.concat(
    model_means,
    ignore_index=True
)

require(len(model_corr) == 8, "Wrong correlation count")

print("\nMODEL-LEVEL RESULTS")

print(
    model_corr.round(4).to_string(index=False)
)

# ============================================================
# 4. Seed-specific association across configurations
# ============================================================

print("\n[2] SEED-SPECIFIC CORRELATIONS")

seed_rows = []

for (aggregation, seed), group in seed_df.groupby(
    ["aggregation", "seed"]
):

    require(
        group.arm.nunique() == 7,
        "Incomplete arm list"
    )

    for x, y in pairs:

        result = correlation(
            group[x],
            group[y]
        )

        seed_rows.append({
            "aggregation": aggregation,
            "seed": int(seed),
            "pixel_metric": x,
            "agricultural_metric": y,
            **result
        })

seed_corr = pd.DataFrame(seed_rows)

require(len(seed_corr) == 40, "Expected 40 correlations")

seed_summary = (
    seed_corr.groupby([
        "aggregation",
        "pixel_metric",
        "agricultural_metric"
    ])
    .agg(
        rho_mean=("spearman_rho", "mean"),
        rho_min=("spearman_rho", "min"),
        rho_max=("spearman_rho", "max"),
        tau_mean=("kendall_tau", "mean"),
        negative_seeds=(
            "spearman_rho",
            lambda x: int((x < 0).sum())
        ),
        defined_seeds=("spearman_rho", "count")
    )
    .reset_index()
)

print(
    seed_summary.round(4).to_string(index=False)
)

# ============================================================
# 5. Per-image semantic metrics
# ============================================================

print("\n[3] CALCULATING IMAGE-LEVEL IoU")

CM = [
    f"cm_{i}{j}"
    for i in range(3)
    for j in range(3)
]

cm = (
    df[CM]
    .to_numpy(dtype=np.float64)
    .reshape(-1, 3, 3)
)

tp = np.diagonal(
    cm,
    axis1=1,
    axis2=2
)

union = (
    cm.sum(axis=1)
    + cm.sum(axis=2)
    - tp
)

iou = np.divide(
    tp,
    union,
    out=np.full_like(tp, np.nan),
    where=union > 0
) * 100

# Image mIoU averages classes with nonzero union.
# Image-level metrics are used for correlation analysis only.

df["image_miou"] = np.nanmean(iou, axis=1)

df["image_weed_iou"] = iou[:, 2]

df["defined_classes"] = (
    np.isfinite(iou).sum(axis=1)
)

require(
    df.image_miou.between(0, 100).all(),
    "Invalid image mIoU"
)

require(
    df.image_weed_iou.between(0, 100).all(),
    "Invalid image weed IoU"
)

print(
    "Defined class counts:",
    df.defined_classes.value_counts().to_dict()
)

print("PASS image-level semantic metrics")

# ============================================================
# 6. Average five seeds per image within model
# ============================================================

image_average = (
    df.groupby(
        ["arm", "date", "name"],
        as_index=False
    )
    .agg(
        seeds=("seed", "nunique"),
        miou=("image_miou", "mean"),
        iou_weed=("image_weed_iou", "mean"),
        cover_mae_pp=("cover_abs_error_pp", "mean"),
        count_mae=("count_abs_error", "mean"),
        gt_cover_pct=("gt_cover_pct", "first"),
        gt_objects=("n_gt", "first")
    )
)

require(
    len(image_average) == 1092,
    "Expected 7 x 156 image averages"
)

require(
    image_average.seeds.eq(5).all(),
    "Incomplete five-seed averages"
)

print("PASS 1092 model-image averages")
print("PASS 156 independent image IDs per model")

# ============================================================
# 7. Per-model image associations
# ============================================================

print("\n[4] WITHIN-MODEL IMAGE CORRELATION")
print("Each model uses 156 images")

image_pairs = pairs + [
    ("gt_cover_pct", "count_mae"),
    ("gt_cover_pct", "cover_mae_pp"),
    ("gt_objects", "count_mae")
]

image_rows = []

for arm, group in image_average.groupby("arm"):

    require(len(group) == 156, "Wrong image count")

    for x, y in image_pairs:

        result = correlation(
            group[x],
            group[y]
        )

        image_rows.append({
            "arm": arm,
            "x_metric": x,
            "y_metric": y,
            **result
        })

image_corr = pd.DataFrame(image_rows)

image_table = image_corr[
    image_corr.x_metric.isin([
        "miou", "iou_weed"
    ])
].pivot(
    index="arm",
    columns=["x_metric", "y_metric"],
    values="spearman_rho"
).reindex(arms)

print(image_table.round(4).to_string())

# ============================================================
# 8. Within-date correlations
# ============================================================

print("\n[5] WITHIN-DATE CORRELATIONS")

date_rows = []

for (arm, date), group in image_average.groupby(
    ["arm", "date"]
):

    for x, y in image_pairs:

        result = correlation(
            group[x],
            group[y]
        )

        date_rows.append({
            "arm": arm,
            "date": date,
            "x_metric": x,
            "y_metric": y,
            **result
        })

date_corr = pd.DataFrame(date_rows)

require(
    len(date_corr) == 196,
    "Expected 196 within-date associations"
)

for x, y in pairs:

    print(f"\n{x} vs {y}")

    table = date_corr[
        (date_corr.x_metric == x)
        & (date_corr.y_metric == y)
    ].pivot(
        index="arm",
        columns="date",
        values="spearman_rho"
    ).reindex(arms)

    print(table.round(4).to_string())

# ============================================================
# 9. Control acquisition date using centered ranks
# ============================================================

print("\n[6] DATE-ADJUSTED RANK ASSOCIATIONS")

# Within each date, rank the images.
# Center and standardize ranks separately for each date.
# Correlate the standardized ranks across images.

adjusted_rows = []

def standardized_rank(series):

    ranks = series.rank(method="average")

    sd = ranks.std(ddof=0)

    if not np.isfinite(sd) or sd == 0:
        return pd.Series(
            np.nan,
            index=series.index
        )

    return (ranks - ranks.mean()) / sd

for arm, group in image_average.groupby("arm"):

    g = group.copy()

    for x, y in image_pairs:

        rx = g.groupby("date")[x].transform(
            standardized_rank
        )

        ry = g.groupby("date")[y].transform(
            standardized_rank
        )

        valid = rx.notna() & ry.notna()

        value = (
            float(rx[valid].corr(ry[valid]))
            if valid.sum() >= 3
            else np.nan
        )

        raw = correlation(
            g[x],
            g[y]
        )["spearman_rho"]

        adjusted_rows.append({
            "arm": arm,
            "x_metric": x,
            "y_metric": y,
            "unadjusted_spearman": raw,
            "within_date_rank_correlation": value,
            "n_images": int(valid.sum()),
            "n_dates": int(
                g.loc[valid, "date"].nunique()
            )
        })

adjusted = pd.DataFrame(adjusted_rows)

for x, y in pairs:

    print(f"\n{x} vs {y}")

    selection = adjusted[
        (adjusted.x_metric == x)
        & (adjusted.y_metric == y)
    ]

    print(
        selection[[
            "arm",
            "unadjusted_spearman",
            "within_date_rank_correlation",
            "n_images"
        ]].round(4).to_string(index=False)
    )

# ============================================================
# 10. GT difficulty indicators
# ============================================================

print("\n[7] GT CHARACTERISTICS VS COUNT ERROR")

difficulty = image_corr[
    image_corr.x_metric.isin([
        "gt_cover_pct",
        "gt_objects"
    ])
    & (image_corr.y_metric == "count_mae")
]

print(
    difficulty.pivot(
        index="arm",
        columns="x_metric",
        values="spearman_rho"
    )
    .reindex(arms)
    .round(4)
    .to_string()
)

# ============================================================
# 11. Exclusion sensitivity
# ============================================================

print("\n[8] FOUR-IMAGE EXCLUSION SENSITIVITY")

excluded = set(
    df.loc[
        df.excluded_sensitivity_image.astype(
            str
        ).str.lower().eq("true"),
        "name"
    ]
)

require(
    len(excluded) == 4,
    "Expected four excluded images"
)

reduced = image_average[
    ~image_average.name.isin(excluded)
]

require(
    len(reduced) == 7 * 152,
    "Wrong reduced image count"
)

sensitivity_rows = []

for arm in arms:

    full_group = image_average[
        image_average.arm == arm
    ]

    reduced_group = reduced[
        reduced.arm == arm
    ]

    for x, y in pairs:

        full_rho = correlation(
            full_group[x],
            full_group[y]
        )["spearman_rho"]

        reduced_rho = correlation(
            reduced_group[x],
            reduced_group[y]
        )["spearman_rho"]

        sensitivity_rows.append({
            "arm": arm,
            "pixel_metric": x,
            "agricultural_metric": y,
            "rho_full": full_rho,
            "rho_reduced": reduced_rho,
            "delta_rho": reduced_rho - full_rho,
            "same_direction": bool(
                np.sign(full_rho)
                == np.sign(reduced_rho)
            )
        })

sensitivity = pd.DataFrame(sensitivity_rows)

print(
    "Same correlation direction:",
    int(sensitivity.same_direction.sum()),
    "/",
    len(sensitivity)
)

print(
    "Maximum absolute rho change:",
    round(sensitivity.delta_rho.abs().max(), 5)
)

# ============================================================
# 12. Export
# ============================================================

outputs = {
    "E10_06_model_means.csv": model_means,
    "E10_06_model_correlations.csv": model_corr,
    "E10_06_seed_correlations.csv": seed_corr,
    "E10_06_seed_summary.csv": seed_summary,
    "E10_06_image_seed_average.csv": image_average,
    "E10_06_image_correlations.csv": image_corr,
    "E10_06_date_correlations.csv": date_corr,
    "E10_06_date_adjusted_correlations.csv": adjusted,
    "E10_06_exclusion_sensitivity.csv": sensitivity
}

for name, frame in outputs.items():

    frame.to_csv(
        OUT / name,
        index=False
    )

audit = {
    "status": "PASS",
    "arms": arms,
    "seeds": 5,
    "folds": 4,
    "unique_images": 156,
    "model_image_averages": 1092,
    "model_level_correlations": len(model_corr),
    "seed_level_correlations": len(seed_corr),
    "image_level_correlations": len(image_corr),
    "within_date_correlations": len(date_corr),
    "exclusion_sensitivity_pairs": len(sensitivity),
    "association_methods": [
        "Spearman rank correlation",
        "Kendall tau-b",
        "Within-date standardized rank correlation"
    ],
    "interpretation": [
        "Descriptive associations only",
        "Model-level analysis uses seven configurations",
        "Image-level analysis averages five seeds first",
        "Repeated predictions are not independent images",
        "Within-date ranks are standardized and image-weighted",
        "Associations do not establish causality",
        "Spatial dependence between images is not excluded"
    ],
    "outputs": {
        name: sha(OUT / name)
        for name in outputs
    },
    "elapsed_seconds": time.time() - t0
}

report_path = OUT / "E10_06_PASS.json"

report_path.write_text(
    json.dumps(audit, indent=2)
)

print("\n" + "=" * 76)
print("Output:", OUT)
print("Report:", report_path)
print(f"Elapsed: {time.time()-t0:.1f} s")

print(
    "E10.06 CORRELATION PASS"
    " | 7 arms"
    " | 156 images"
    " | 5 seeds"
    " | model and image associations"
)