# ============================================================
# E10.03 | WEED COVER AND COUNT ERROR BY ACQUISITION DATE
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import json
import time

t0 = time.time()

W = Path("/kaggle/working")

SRC = W / "e10_checks/E10_01_inventory"

E9 = W / "E9_evaluation/seven_arm_analysis"

OUT = W / "E10_evaluation/agricultural_metrics"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("E10.03 | WEED COVER AND COUNT ERROR")
print("=" * 76)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

# ============================================================
# 1. Verify input evidence
# ============================================================

report = json.loads(
    (SRC / "E10_01_PASS.json").read_text()
)

for filename, expected in report["outputs"].items():

    p = SRC / filename

    require(
        p.exists() and sha(p) == expected,
        f"Input SHA mismatch: {filename}"
    )

print("PASS E10.01 input hashes")

df = pd.read_csv(
    SRC / "E10_01_paired_per_image.csv"
)

arms = report["arms"]

require(len(df) == 5460, "Expected 5460 records")

require(
    not df.duplicated(
        ["arm", "seed", "name"]
    ).any(),
    "Duplicate image records"
)

require(
    df.valid_pixels.gt(0).all(),
    "Invalid pixel support"
)

require(
    df.groupby(["arm", "seed"])
    .name.nunique().eq(156).all(),
    "Incomplete image support"
)

# ============================================================
# 2. Calculate per-image agricultural metrics
# ============================================================

print("\n[1] PER-IMAGE AGRICULTURAL METRICS")

df["gt_cover_pct"] = (
    100.0 * df.gt_weed_pixels
    / df.valid_pixels
)

df["pred_cover_pct"] = (
    100.0 * df.pred_weed_pixels
    / df.valid_pixels
)

df["cover_error_pp"] = (
    df.pred_cover_pct - df.gt_cover_pct
)

df["cover_abs_error_pp"] = (
    df.cover_error_pp.abs()
)

df["count_error"] = (
    df.n_pred - df.n_gt
)

df["count_abs_error"] = (
    df.count_error.abs()
)

require(
    df.gt_cover_pct.between(0, 100).all(),
    "Invalid GT cover"
)

require(
    df.pred_cover_pct.between(0, 100).all(),
    "Invalid predicted cover"
)

require(
    np.array_equal(
        df.count_abs_error.to_numpy(),
        df.abs_count_error.to_numpy()
    ),
    "Count MAE mismatch with E9"
)

require(
    df.groupby("name")
    .gt_cover_pct.nunique().eq(1).all(),
    "Inconsistent GT cover"
)

# Independent check using FP and FN weed pixels

weed_fp = df.cm_02 + df.cm_12
weed_fn = df.cm_20 + df.cm_21

independent_cover_error = (
    100.0 * (weed_fp - weed_fn)
    / df.valid_pixels
)

require(
    np.allclose(
        df.cover_error_pp,
        independent_cover_error,
        atol=1e-10,
        rtol=0
    ),
    "Weed cover error identity failed"
)

print("PASS 5460 image-level cover records")
print("PASS 5460 image-level count records")
print("PASS cover error = 100 x (FP - FN) / valid pixels")

# ============================================================
# 3. GT descriptive statistics by date
# ============================================================

print("\n[2] GT DISTRIBUTION BY DATE")

gt_unique = df.drop_duplicates("name").copy()

require(
    len(gt_unique) == 156,
    "Expected 156 unique images"
)

gt_stats = (
    gt_unique.groupby("date")
    .agg(
        images=("name", "nunique"),
        gt_objects=("n_gt", "sum"),
        mean_plants_per_image=("n_gt", "mean"),
        gt_weed_pixels=("gt_weed_pixels", "sum"),
        mean_cover_pct=("gt_cover_pct", "mean"),
        median_cover_pct=("gt_cover_pct", "median"),
        max_cover_pct=("gt_cover_pct", "max")
    )
)

gt_stats["image_share_pct"] = (
    100 * gt_stats.images
    / gt_stats.images.sum()
)

gt_stats["weed_pixel_share_pct"] = (
    100 * gt_stats.gt_weed_pixels
    / gt_stats.gt_weed_pixels.sum()
)

gt_stats["object_share_pct"] = (
    100 * gt_stats.gt_objects
    / gt_stats.gt_objects.sum()
)

require(
    gt_stats.gt_objects.sum() == 10029,
    "GT object count mismatch"
)

require(
    gt_stats.gt_weed_pixels.sum() == 2511440,
    "GT weed pixel count mismatch"
)

print(gt_stats.round(4).to_string())

# ============================================================
# 4. Aggregation functions
# ============================================================

def agricultural_metrics(frame, group_keys):

    result = (
        frame.groupby(
            group_keys,
            as_index=False
        )
        .agg(
            n_images=("name", "nunique"),
            n_gt=("n_gt", "sum"),
            n_pred=("n_pred", "sum"),
            gt_cover_pct=("gt_cover_pct", "mean"),
            pred_cover_pct=("pred_cover_pct", "mean"),
            cover_mae_pp=("cover_abs_error_pp", "mean"),
            cover_bias_pp=("cover_error_pp", "mean"),
            count_mae=("count_abs_error", "mean"),
            count_bias=("count_error", "mean")
        )
    )

    return result

metrics = [
    "cover_mae_pp",
    "cover_bias_pp",
    "count_mae",
    "count_bias"
]

def aggregate_scenario(frame, scenario):

    by_date = agricultural_metrics(
        frame,
        ["arm", "seed", "fold", "date"]
    )

    require(
        len(by_date) == 140,
        f"Wrong fold count: {scenario}"
    )

    macro = (
        by_date.groupby(
            ["arm", "seed"],
            as_index=False
        )[metrics]
        .mean()
    )

    macro["aggregation"] = "date_macro"

    pooled = agricultural_metrics(
        frame,
        ["arm", "seed"]
    )

    pooled["aggregation"] = "image_pooled"

    require(len(macro) == 35, "Wrong macro count")
    require(len(pooled) == 35, "Wrong pooled count")

    for metric in metrics:

        weighted = by_date.copy()

        weighted["weighted_value"] = (
            weighted[metric] * weighted.n_images
        )

        weighted = (
            weighted.groupby(["arm", "seed"])
            .agg(
                total=("weighted_value", "sum"),
                n=("n_images", "sum")
            )
        )

        weighted["check"] = (
            weighted.total / weighted.n
        )

        test = (
            pooled.set_index(["arm", "seed"])
            .sort_index()
        )

        require(
            np.allclose(
                test[metric],
                weighted.sort_index()["check"],
                atol=1e-10,
                rtol=0
            ),
            f"Weighted aggregation mismatch: {metric}"
        )

    by_date["scenario"] = scenario
    macro["scenario"] = scenario
    pooled["scenario"] = scenario

    return by_date, macro, pooled

# ============================================================
# 5. Primary analysis
# ============================================================

print("\n[3] PRIMARY ANALYSIS | 156 IMAGES")

by_date, macro, pooled = aggregate_scenario(
    df,
    "full_156"
)

require(
    pooled.n_images.eq(156).all(),
    "Wrong primary image count"
)

require(
    pooled.n_gt.eq(10029).all(),
    "Wrong primary GT support"
)

# ============================================================
# 6. Cross-check against E9 Count MAE
# ============================================================

e9_report = json.loads(
    (E9 / "E9_07_PASS.json").read_text()
)

reference_path = E9 / "E9_07_full_by_seed.csv"

require(
    sha(reference_path)
    == e9_report["outputs"][reference_path.name],
    "E9 reference SHA mismatch"
)

ref = pd.read_csv(reference_path)

ref = ref[
    ref.threshold == 0.50
].copy()

check = pooled.merge(
    ref[[
        "arm",
        "seed",
        "count_mae",
        "count_bias"
    ]],
    on=["arm", "seed"],
    suffixes=("_new", "_ref"),
    validate="one_to_one"
)

require(len(check) == 35, "Missing E9 seed records")

for metric in ["count_mae", "count_bias"]:

    diff = np.abs(
        check[metric + "_new"]
        - check[metric + "_ref"]
    )

    require(
        diff.max() < 1e-9,
        f"E9 metric mismatch: {metric}"
    )

    print(
        f"PASS E9 {metric}"
        f" | 35/35"
        f" | max error={diff.max():.10f}"
    )

# ============================================================
# 7. Common exclusion sensitivity
# ============================================================

excluded = report["sensitivity_excluded_images"]

reduced_df = df[
    ~df.name.isin(excluded)
].copy()

require(
    len(reduced_df) == 5320,
    "Expected 152 x 35 records"
)

date_reduced, macro_reduced, pooled_reduced = (
    aggregate_scenario(
        reduced_df,
        "exclude_4"
    )
)

require(
    pooled_reduced.n_images.eq(152).all(),
    "Wrong sensitivity image count"
)

require(
    pooled_reduced.n_gt.eq(9695).all(),
    "Wrong sensitivity GT count"
)

print("PASS sensitivity | 152 images | 9695 GT")

# ============================================================
# 8. Summary statistics
# ============================================================

all_seed = pd.concat([
    macro,
    pooled,
    macro_reduced,
    pooled_reduced
], ignore_index=True)

all_dates = pd.concat([
    by_date,
    date_reduced
], ignore_index=True)

summary_rows = []

for (scenario, agg, arm), group in all_seed.groupby(
    ["scenario", "aggregation", "arm"]
):

    require(len(group) == 5, "Expected five seeds")

    for metric in metrics:

        values = group[metric]

        summary_rows.append({
            "scenario": scenario,
            "aggregation": agg,
            "arm": arm,
            "metric": metric,
            "mean": values.mean(),
            "sd": values.std(ddof=1),
            "min": values.min(),
            "max": values.max(),
            "seeds": len(values)
        })

summary = pd.DataFrame(summary_rows)

def comparison_table(metric):

    a = (
        macro.groupby("arm")[metric]
        .agg(["mean", "std"])
        .rename(columns={
            "mean": "macro_mean",
            "std": "macro_sd"
        })
    )

    b = (
        pooled.groupby("arm")[metric]
        .agg(["mean", "std"])
        .rename(columns={
            "mean": "pooled_mean",
            "std": "pooled_sd"
        })
    )

    table = a.join(b).reindex(arms)

    table["delta"] = (
        table.pooled_mean - table.macro_mean
    )

    table["macro_rank"] = (
        table.macro_mean
        .rank(ascending=True, method="min")
        .astype(int)
    )

    table["pooled_rank"] = (
        table.pooled_mean
        .rank(ascending=True, method="min")
        .astype(int)
    )

    return table

cover_table = comparison_table("cover_mae_pp")
count_table = comparison_table("count_mae")

print("\n" + "=" * 76)
print("[4] WEED COVER MAE | percentage points | lower is better")
print("=" * 76)

print(cover_table.round(5).to_string())

print("\n" + "=" * 76)
print("[5] COUNT MAE | plants/image | lower is better")
print("=" * 76)

print(count_table.round(4).to_string())

# ============================================================
# 9. Per-date results
# ============================================================

date_cover = (
    by_date.pivot_table(
        index="arm",
        columns="date",
        values="cover_mae_pp",
        aggfunc="mean"
    )
    .reindex(arms)
)

date_count = (
    by_date.pivot_table(
        index="arm",
        columns="date",
        values="count_mae",
        aggfunc="mean"
    )
    .reindex(arms)
)

date_cover_bias = (
    by_date.pivot_table(
        index="arm",
        columns="date",
        values="cover_bias_pp",
        aggfunc="mean"
    )
    .reindex(arms)
)

date_count_bias = (
    by_date.pivot_table(
        index="arm",
        columns="date",
        values="count_bias",
        aggfunc="mean"
    )
    .reindex(arms)
)

print("\n[6] COVER MAE BY DATE | pp")
print(date_cover.round(5).to_string())

print("\n[7] COUNT MAE BY DATE | plants/image")
print(date_count.round(4).to_string())

print("\n[8] COVER BIAS BY DATE | pp")
print(date_cover_bias.round(5).to_string())

print("\n[9] COUNT BIAS BY DATE | plants/image")
print(date_count_bias.round(4).to_string())

# ============================================================
# 10. Contrast stability
# ============================================================

pairs = [
    ("raw_msi", "no_llr"),
    ("raw_msi", "f1"),
    ("raw_rgb_nir", "raw_msi"),
    ("raw_rgb_nir", "f1"),
    ("raw_rgb_nir", "raw_rgb"),
    ("raw_rgb_re", "f1")
]

contrasts = []

for arm, reference in pairs:

    for metric in ["cover_mae_pp", "count_mae"]:

        row = {
            "arm": arm,
            "reference": reference,
            "metric": metric
        }

        for label, table in [
            ("macro", macro),
            ("pooled", pooled)
        ]:

            wide = table.pivot(
                index="seed",
                columns="arm",
                values=metric
            )

            delta = wide[arm] - wide[reference]

            row[f"{label}_delta"] = delta.mean()
            row[f"{label}_better_seeds"] = int(
                (delta < 0).sum()
            )

        row["same_direction"] = bool(
            np.sign(row["macro_delta"])
            == np.sign(row["pooled_delta"])
        )

        contrasts.append(row)

contrast_table = pd.DataFrame(contrasts)

print("\n[10] CONTRAST STABILITY")
print("Negative delta = lower error")

print(contrast_table.round(5).to_string(index=False))

# ============================================================
# 11. Save evidence
# ============================================================

outputs = {
    "E10_03_per_image.csv": df,
    "E10_03_gt_by_date.csv": gt_stats.reset_index(),
    "E10_03_by_date_seed.csv": by_date,
    "E10_03_date_macro_by_seed.csv": macro,
    "E10_03_image_pooled_by_seed.csv": pooled,
    "E10_03_all_scenario_by_seed.csv": all_seed,
    "E10_03_all_scenario_by_date.csv": all_dates,
    "E10_03_summary.csv": summary,
    "E10_03_cover_mae_comparison.csv":
        cover_table.reset_index(),
    "E10_03_count_mae_comparison.csv":
        count_table.reset_index(),
    "E10_03_cover_mae_by_date.csv":
        date_cover.reset_index(),
    "E10_03_count_mae_by_date.csv":
        date_count.reset_index(),
    "E10_03_cover_bias_by_date.csv":
        date_cover_bias.reset_index(),
    "E10_03_count_bias_by_date.csv":
        date_count_bias.reset_index(),
    "E10_03_contrast_stability.csv": contrast_table
}

for filename, frame in outputs.items():

    frame.to_csv(
        OUT / filename,
        index=False
    )

audit = {
    "status": "PASS",
    "arms": arms,
    "seeds": 5,
    "folds": 4,
    "runs": 140,
    "images": 156,
    "image_evaluations": 5460,
    "gt_objects": 10029,
    "cover_source": "Official E1 confusion matrices",
    "count_source": "E7 and E9 connected components",
    "cover_unit": "percentage points",
    "count_unit": "plants per image",
    "date_macro": "Equal weight for each acquisition date",
    "image_pooled": "Equal weight for each image",
    "best_macro_cover_mae": str(
        cover_table.macro_mean.idxmin()
    ),
    "best_pooled_cover_mae": str(
        cover_table.pooled_mean.idxmin()
    ),
    "best_macro_count_mae": str(
        count_table.macro_mean.idxmin()
    ),
    "best_pooled_count_mae": str(
        count_table.pooled_mean.idxmin()
    ),
    "same_cover_ranking": bool(
        cover_table.macro_rank.equals(
            cover_table.pooled_rank
        )
    ),
    "same_count_ranking": bool(
        count_table.macro_rank.equals(
            count_table.pooled_rank
        )
    ),
    "outputs": {
        name: sha(OUT / name)
        for name in outputs
    },
    "elapsed_seconds": time.time() - t0
}

report_path = OUT / "E10_03_PASS.json"

report_path.write_text(
    json.dumps(audit, indent=2)
)

print("\n" + "=" * 76)

print("Best date-macro Cover MAE:",
      audit["best_macro_cover_mae"])

print("Best image-pooled Cover MAE:",
      audit["best_pooled_cover_mae"])

print("Best date-macro Count MAE:",
      audit["best_macro_count_mae"])

print("Best image-pooled Count MAE:",
      audit["best_pooled_count_mae"])

print("Same cover ranking:",
      audit["same_cover_ranking"])

print("Same count ranking:",
      audit["same_count_ranking"])

print("\nOutput:", OUT)
print("Report:", report_path)

print(f"Elapsed: {time.time()-t0:.1f} s")

print(
    "E10.03 AGRICULTURAL METRICS PASS"
    " | 7 arms"
    " | 140 runs"
    " | 5460 image evaluations"
)