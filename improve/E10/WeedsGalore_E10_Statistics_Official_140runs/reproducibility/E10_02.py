# ============================================================
# E10.02 | DATE-MACRO VS POOLED SEMANTIC METRICS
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

OUT = W / "E10_evaluation/semantic_aggregation"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("E10.02 | DATE-MACRO VS POOLED SEMANTIC METRICS")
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
# 1. Validate E10.01 evidence
# ============================================================

report = json.loads(
    (SRC / "E10_01_PASS.json").read_text()
)

require(report["status"] == "PASS", "E10.01 not verified")

for filename, expected in report["outputs"].items():

    p = SRC / filename

    require(
        p.exists() and sha(p) == expected,
        f"SHA mismatch: {filename}"
    )

print("PASS E10.01 output hashes")

df = pd.read_csv(
    SRC / "E10_01_paired_per_image.csv"
)

arms = report["arms"]

CM = [
    f"cm_{i}{j}"
    for i in range(3)
    for j in range(3)
]

metrics = [
    "miou",
    "iou_bg",
    "iou_crop",
    "iou_weed"
]

require(len(df) == 5460, "Expected 5460 records")

require(
    df.groupby(["arm", "seed"])
    .name.nunique().eq(156).all(),
    "Incomplete image support"
)

# ============================================================
# 2. Load verified official E1 tables
# ============================================================

def reference(filename):

    info = report["official_references"][filename]

    p = Path(info["path"])

    require(
        sha(p) == info["sha256"],
        f"Reference SHA mismatch: {filename}"
    )

    return pd.read_csv(p)

ref_fold = reference(
    "E1_all_runs_with_instance_recall.csv"
)

ref_seed = reference(
    "E1_macro_by_seed.csv"
)

ref_mean = reference(
    "E1_macro_mean.csv"
)

ref_sd = reference(
    "E1_macro_sd.csv"
)

print("PASS official E1 accuracy references")

# ============================================================
# 3. Calculate IoU from confusion matrix
# ============================================================

def calculate_metrics(cm):

    cm = np.asarray(
        cm,
        dtype=np.int64
    ).reshape(3, 3)

    tp = np.diag(cm).astype(np.float64)

    gt = cm.sum(axis=1)
    pred = cm.sum(axis=0)

    union = gt + pred - tp

    require(
        (union > 0).all(),
        f"Undefined class IoU: {union}"
    )

    iou = tp / union * 100

    return {
        "miou": float(iou.mean()),
        "iou_bg": float(iou[0]),
        "iou_crop": float(iou[1]),
        "iou_weed": float(iou[2]),
        "valid_pixels": int(cm.sum()),
        "gt_weed_pixels": int(gt[2]),
        "pred_weed_pixels": int(pred[2])
    }

# ============================================================
# 4. Compute each held-out date separately
# ============================================================

print("\n[1] DATE-SPECIFIC EVALUATION")

fold_rows = []

for (arm, seed, fold, date), group in df.groupby(
    ["arm", "seed", "fold", "date"]
):

    cm = (
        group[CM]
        .sum()
        .to_numpy(dtype=np.int64)
        .reshape(3, 3)
    )

    values = calculate_metrics(cm)

    fold_rows.append({
        "arm": arm,
        "seed": int(seed),
        "fold": fold,
        "date": date,
        "n_images": len(group),
        **values
    })

fold_results = pd.DataFrame(fold_rows)

require(
    len(fold_results) == 140,
    "Expected 140 fold evaluations"
)

# ============================================================
# 5. Validate against official E1 fold results
# ============================================================

def verify_metrics(
    calculated,
    reference_df,
    keys,
    expected_rows,
    label
):

    merged = calculated.merge(
        reference_df[keys + metrics],
        on=keys,
        suffixes=("_new", "_ref"),
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    require(
        len(merged) == expected_rows,
        f"{label}: incorrect row count"
    )

    require(
        merged["_merge"].eq("both").all(),
        f"{label}: unmatched keys"
    )

    errors = {}

    for metric in metrics:

        x = merged[metric + "_new"].to_numpy()
        y = merged[metric + "_ref"].to_numpy()

        diff = np.abs(x - y)

        errors[metric] = float(diff.max())

        require(
            np.allclose(
                x, y,
                atol=1e-5,
                rtol=0
            ),
            f"{label}: {metric} mismatch "
            f"| max error={diff.max()}"
        )

    print(
        f"PASS {label}"
        f" | {expected_rows}/{expected_rows}"
        f" | max error={max(errors.values()):.10f} pp"
    )

    return errors

fold_errors = verify_metrics(
    fold_results,
    ref_fold,
    ["arm", "fold", "seed"],
    140,
    "E1 fold metrics"
)

# ============================================================
# 6. Compute date-macro
# ============================================================

macro = (
    fold_results
    .groupby(["arm", "seed"], as_index=False)[metrics]
    .mean()
)

macro["aggregation"] = "date_macro"

require(len(macro) == 35, "Wrong macro rows")

macro_errors = verify_metrics(
    macro,
    ref_seed,
    ["arm", "seed"],
    35,
    "E1 macro-by-seed"
)

macro_mean = (
    macro.groupby("arm", as_index=False)[metrics]
    .mean()
)

macro_sd = (
    macro.groupby("arm", as_index=False)[metrics]
    .std(ddof=1)
)

mean_errors = verify_metrics(
    macro_mean,
    ref_mean,
    ["arm"],
    7,
    "E1 macro mean"
)

sd_errors = verify_metrics(
    macro_sd,
    ref_sd,
    ["arm"],
    7,
    "E1 macro SD"
)

# ============================================================
# 7. Compute pooled confusion metrics
# ============================================================

print("\n[2] POOLED CONFUSION MATRICES")

pooled_rows = []

for (arm, seed), group in df.groupby(
    ["arm", "seed"]
):

    require(
        group.name.nunique() == 156,
        f"Missing images: {arm} seed {seed}"
    )

    cm = (
        group[CM]
        .sum()
        .to_numpy(dtype=np.int64)
        .reshape(3, 3)
    )

    values = calculate_metrics(cm)

    pooled_rows.append({
        "arm": arm,
        "seed": int(seed),
        "aggregation": "pooled",
        "n_images": len(group),
        **values
    })

pooled = pd.DataFrame(pooled_rows)

require(len(pooled) == 35, "Wrong pooled rows")

require(
    pooled.valid_pixels.nunique() == 1,
    "Unequal pooled pixel support"
)

require(
    pooled.gt_weed_pixels.nunique() == 1,
    "Unequal weed GT support"
)

print("PASS 35 pooled semantic evaluations")

print(
    "Valid pixels per arm/seed:",
    f"{pooled.valid_pixels.iloc[0]:,}"
)

print(
    "GT weed pixels per arm/seed:",
    f"{pooled.gt_weed_pixels.iloc[0]:,}"
)

# ============================================================
# 8. Compare date-macro vs pooled
# ============================================================

combined = pd.concat([
    macro[["arm", "seed", "aggregation"] + metrics],
    pooled[["arm", "seed", "aggregation"] + metrics]
], ignore_index=True)

summary_rows = []

for (aggregation, arm), group in combined.groupby(
    ["aggregation", "arm"]
):

    require(len(group) == 5, "Expected 5 seeds")

    for metric in metrics:

        summary_rows.append({
            "aggregation": aggregation,
            "arm": arm,
            "metric": metric,
            "mean_pct": group[metric].mean(),
            "sd_pp": group[metric].std(ddof=1),
            "min_pct": group[metric].min(),
            "max_pct": group[metric].max(),
            "seeds": 5
        })

summary = pd.DataFrame(summary_rows)

comparison = macro.merge(
    pooled,
    on=["arm", "seed"],
    suffixes=("_macro", "_pooled"),
    validate="one_to_one"
)

for metric in metrics:

    comparison[f"delta_{metric}_pp"] = (
        comparison[f"{metric}_pooled"]
        - comparison[f"{metric}_macro"]
    )

print("\n[3] DATE-MACRO VS POOLED | mIoU (%)")

miou_table = (
    comparison.groupby("arm")
    .agg(
        macro_mean=("miou_macro", "mean"),
        macro_sd=("miou_macro", "std"),
        pooled_mean=("miou_pooled", "mean"),
        pooled_sd=("miou_pooled", "std"),
        delta_pp=("delta_miou_pp", "mean")
    )
    .reindex(arms)
)

miou_table["macro_rank"] = (
    miou_table.macro_mean
    .rank(ascending=False, method="min")
    .astype(int)
)

miou_table["pooled_rank"] = (
    miou_table.pooled_mean
    .rank(ascending=False, method="min")
    .astype(int)
)

print(miou_table.round(4).to_string())

print("\n[4] DATE-MACRO VS POOLED | WEED IoU (%)")

weed_table = (
    comparison.groupby("arm")
    .agg(
        macro_mean=("iou_weed_macro", "mean"),
        macro_sd=("iou_weed_macro", "std"),
        pooled_mean=("iou_weed_pooled", "mean"),
        pooled_sd=("iou_weed_pooled", "std"),
        delta_pp=("delta_iou_weed_pp", "mean")
    )
    .reindex(arms)
)

weed_table["macro_rank"] = (
    weed_table.macro_mean
    .rank(ascending=False, method="min")
    .astype(int)
)

weed_table["pooled_rank"] = (
    weed_table.pooled_mean
    .rank(ascending=False, method="min")
    .astype(int)
)

print(weed_table.round(4).to_string())

# ============================================================
# 9. Date-specific accuracy tables
# ============================================================

print("\n[5] mIoU BY HELD-OUT DATE (%)")

date_miou = (
    fold_results.pivot_table(
        index="arm",
        columns="date",
        values="miou",
        aggfunc="mean"
    )
    .reindex(arms)
)

print(date_miou.round(3).to_string())

print("\n[6] WEED IoU BY HELD-OUT DATE (%)")

date_weed = (
    fold_results.pivot_table(
        index="arm",
        columns="date",
        values="iou_weed",
        aggfunc="mean"
    )
    .reindex(arms)
)

print(date_weed.round(3).to_string())

date_summary = (
    fold_results.groupby(["arm", "date"])[metrics]
    .agg(["mean", "std"])
)

date_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in date_summary.columns
]

date_summary = date_summary.reset_index()

# ============================================================
# 10. Paired contrast stability
# ============================================================

pairs = [
    ("raw_msi", "no_llr"),
    ("raw_rgb_nir", "raw_msi"),
    ("raw_rgb_nir", "f1"),
    ("raw_rgb_nir", "raw_rgb"),
    ("raw_msi", "f1"),
    ("raw_rgb_re", "raw_rgb")
]

contrast_rows = []

for arm, ref in pairs:

    for metric in ["miou", "iou_weed"]:

        values = {}

        for name, table in [
            ("macro", macro),
            ("pooled", pooled)
        ]:

            wide = table.pivot(
                index="seed",
                columns="arm",
                values=metric
            )

            delta = wide[arm] - wide[ref]

            values[name] = {
                "mean": float(delta.mean()),
                "sd": float(delta.std(ddof=1)),
                "positive": int((delta > 0).sum())
            }

        contrast_rows.append({
            "arm": arm,
            "reference": ref,
            "metric": metric,
            "macro_delta_pp": values["macro"]["mean"],
            "pooled_delta_pp": values["pooled"]["mean"],
            "macro_positive_seeds":
                values["macro"]["positive"],
            "pooled_positive_seeds":
                values["pooled"]["positive"],
            "same_direction": bool(
                np.sign(values["macro"]["mean"])
                == np.sign(values["pooled"]["mean"])
            )
        })

contrasts = pd.DataFrame(contrast_rows)

print("\n[7] PAIRED CONTRAST STABILITY")

print(contrasts.round(4).to_string(index=False))

# ============================================================
# 11. Save outputs
# ============================================================

outputs = {
    "E10_02_fold_by_seed.csv": fold_results,
    "E10_02_date_macro_by_seed.csv": macro,
    "E10_02_pooled_by_seed.csv": pooled,
    "E10_02_aggregation_summary.csv": summary,
    "E10_02_aggregation_comparison.csv": comparison,
    "E10_02_miou_ranking.csv":
        miou_table.reset_index(),
    "E10_02_weed_iou_ranking.csv":
        weed_table.reset_index(),
    "E10_02_date_summary.csv": date_summary,
    "E10_02_date_miou.csv": date_miou.reset_index(),
    "E10_02_date_weed_iou.csv": date_weed.reset_index(),
    "E10_02_contrast_stability.csv": contrasts
}

for filename, frame in outputs.items():

    frame.to_csv(
        OUT / filename,
        index=False
    )

audit = {
    "status": "PASS",
    "primary_aggregation": "date_macro",
    "secondary_aggregation": "pooled_confusion",
    "accuracy_source": "E1 official per-image confusion matrices",
    "arms": arms,
    "seeds": 5,
    "folds": 4,
    "unique_images": 156,
    "fold_evaluations": 140,
    "pooled_evaluations": 35,
    "semantic_records": 5460,
    "best_macro_miou": str(
        miou_table.macro_mean.idxmax()
    ),
    "best_pooled_miou": str(
        miou_table.pooled_mean.idxmax()
    ),
    "best_macro_weed_iou": str(
        weed_table.macro_mean.idxmax()
    ),
    "best_pooled_weed_iou": str(
        weed_table.pooled_mean.idxmax()
    ),
    "same_miou_ranking": bool(
        miou_table.macro_rank.equals(
            miou_table.pooled_rank
        )
    ),
    "same_weed_iou_ranking": bool(
        weed_table.macro_rank.equals(
            weed_table.pooled_rank
        )
    ),
    "reference_max_errors_pp": {
        "fold": fold_errors,
        "seed": macro_errors,
        "mean": mean_errors,
        "sd": sd_errors
    },
    "outputs": {
        name: sha(OUT / name)
        for name in outputs
    },
    "elapsed_seconds": time.time() - t0
}

report_path = OUT / "E10_02_PASS.json"

report_path.write_text(
    json.dumps(audit, indent=2)
)

print("\n" + "=" * 76)

print("Best macro mIoU:", audit["best_macro_miou"])
print("Best pooled mIoU:", audit["best_pooled_miou"])

print("Best macro Weed IoU:", audit["best_macro_weed_iou"])
print("Best pooled Weed IoU:", audit["best_pooled_weed_iou"])

print("Same mIoU ranking:", audit["same_miou_ranking"])
print("Same Weed IoU ranking:", audit["same_weed_iou_ranking"])

print("\nOutput:", OUT)
print("Report:", report_path)

print(f"Elapsed: {time.time()-t0:.1f} s")

print(
    "E10.02 AGGREGATION PASS"
    " | 7 arms"
    " | 140 fold evaluations"
    " | 35 pooled evaluations"
)