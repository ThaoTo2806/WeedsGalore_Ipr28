# ============================================================
# E10.07 | ACQUISITION DATE INFLUENCE ANALYSIS
# Leave-one-date-out sensitivity of aggregated results
# No retraining
# ============================================================

from pathlib import Path
from itertools import product

import pandas as pd
import numpy as np
import hashlib
import json
import time

t0 = time.time()

W = Path("/kaggle/working")

SEM = W / "E10_evaluation/semantic_aggregation"
AGR = W / "E10_evaluation/agricultural_metrics"
STAT = W / "E10_evaluation/paired_statistics"
CORR = W / "E10_evaluation/metric_correlations"

INV = W / "e10_checks/E10_01_inventory"

OUT = W / "E10_evaluation/date_influence"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("E10.07 | ACQUISITION DATE INFLUENCE")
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

    return r

# ============================================================
# 1. Verify source evidence
# ============================================================

sem_report = verify(SEM, "E10_02_PASS.json")
agr_report = verify(AGR, "E10_03_PASS.json")
stat_report = verify(STAT, "E10_04_PASS.json")
corr_report = verify(CORR, "E10_06_PASS.json")

inventory = json.loads(
    (INV / "E10_01_PASS.json").read_text()
)

arms = sem_report["arms"]

dates = [
    "2023-05-25",
    "2023-05-30",
    "2023-06-06",
    "2023-06-15"
]

metrics = [
    "miou",
    "iou_weed",
    "cover_mae_pp",
    "count_mae"
]

errors = ["cover_mae_pp", "count_mae"]

# ============================================================
# 2. Combine date-level metrics
# ============================================================

sem = pd.read_csv(
    SEM / "E10_02_fold_by_seed.csv"
)

agr = pd.read_csv(
    AGR / "E10_03_by_date_seed.csv"
)

keys = ["arm", "seed", "fold", "date"]

df = sem[
    keys + ["miou", "iou_weed", "n_images"]
].merge(
    agr[
        keys + [
            "cover_mae_pp",
            "count_mae",
            "cover_bias_pp",
            "count_bias"
        ]
    ],
    on=keys,
    validate="one_to_one",
    how="outer",
    indicator=True
)

require(
    df["_merge"].eq("both").all(),
    "Date-level metric mismatch"
)

df = df.drop(columns="_merge")

require(len(df) == 140, "Expected 140 records")

require(
    df.groupby(["arm", "seed"])
    .date.nunique().eq(4).all(),
    "Incomplete date support"
)

require(
    set(df.date) == set(dates),
    "Unexpected dates"
)

require(
    np.isfinite(df[metrics].to_numpy()).all(),
    "Non-finite values"
)

print("\nPASS 140 date-level observations")

# ============================================================
# 3. Date contribution and GT support
# ============================================================

gt = pd.read_csv(
    AGR / "E10_03_gt_by_date.csv"
)

gt["macro_weight_pct"] = 25.0

gt["weight_ratio_macro_to_image"] = (
    gt.macro_weight_pct / gt.image_share_pct
)

print("\n[1] ACQUISITION DATE CHARACTERISTICS")

print(
    gt[[
        "date",
        "images",
        "gt_objects",
        "mean_plants_per_image",
        "mean_cover_pct",
        "image_share_pct",
        "weed_pixel_share_pct",
        "macro_weight_pct"
    ]].round(4).to_string(index=False)
)

# ============================================================
# 4. Leave-one-date-out aggregation sensitivity
# ============================================================

scenario_rows = []

for excluded in ["none"] + dates:

    if excluded == "none":
        d = df.copy()
        expected_dates = 4
    else:
        d = df[df.date != excluded].copy()
        expected_dates = 3

    require(
        d.groupby(["arm", "seed"])
        .date.nunique().eq(expected_dates).all(),
        f"Incorrect support: {excluded}"
    )

    grouped = (
        d.groupby(["arm", "seed"], as_index=False)
        [metrics + ["cover_bias_pp", "count_bias"]]
        .mean()
    )

    grouped["excluded_date"] = excluded
    grouped["included_dates"] = expected_dates

    grouped["included_images"] = int(
        d.groupby(["arm", "seed"])
        .n_images.sum().iloc[0]
    )

    scenario_rows.append(grouped)

scenarios = pd.concat(
    scenario_rows,
    ignore_index=True
)

require(
    len(scenarios) == 175,
    "Expected 175 sensitivity results"
)

# ============================================================
# 5. Verify full results against E10.04
# ============================================================

official = pd.read_csv(
    STAT / "E10_04_all_metrics_by_seed.csv"
)

official = official[
    official.aggregation == "date_macro"
]

full = scenarios[
    scenarios.excluded_date == "none"
]

check = full.merge(
    official[["arm", "seed"] + metrics],
    on=["arm", "seed"],
    suffixes=("_calc", "_ref"),
    validate="one_to_one"
)

require(len(check) == 35, "Missing full records")

for metric in metrics:

    require(
        np.allclose(
            check[metric + "_calc"],
            check[metric + "_ref"],
            atol=1e-9,
            rtol=0
        ),
        f"Full reference mismatch: {metric}"
    )

print("PASS E10.04 full date-macro reference")

# ============================================================
# 6. Verify historical E1 date omission results
# ============================================================

ref_info = inventory["official_references"][
    "E1_leave_one_date_out_by_seed.csv"
]

ref_path = Path(ref_info["path"])

require(
    sha(ref_path) == ref_info["sha256"],
    "E1 date sensitivity file changed"
)

e1 = pd.read_csv(ref_path)

e1["excluded_date"] = (
    e1.excluded_date.astype(str)
    .str.replace("lodo_", "", regex=False)
)

excluded_only = scenarios[
    scenarios.excluded_date != "none"
]

check_e1 = excluded_only.merge(
    e1[[
        "arm",
        "seed",
        "excluded_date",
        "miou",
        "iou_weed"
    ]],
    on=["arm", "seed", "excluded_date"],
    suffixes=("_calc", "_ref"),
    validate="one_to_one"
)

require(
    len(check_e1) == 140,
    "Missing E1 omission results"
)

for metric in ["miou", "iou_weed"]:

    diff = np.abs(
        check_e1[metric + "_calc"]
        - check_e1[metric + "_ref"]
    )

    require(
        diff.max() < 1e-5,
        f"E1 omission mismatch: {metric}"
    )

    print(
        f"PASS E1 historical omission {metric}"
        f" | 140/140"
        f" | max error={diff.max():.10f}"
    )

# ============================================================
# 7. Mean and ranking per scenario
# ============================================================

summary_rows = []

for excluded, group in scenarios.groupby("excluded_date"):

    for metric in metrics:

        table = (
            group.groupby("arm")[metric]
            .agg(["mean", "std"])
            .reindex(arms)
        )

        table["rank"] = table["mean"].rank(
            ascending=metric in errors,
            method="min"
        )

        for arm, row in table.iterrows():

            summary_rows.append({
                "excluded_date": excluded,
                "arm": arm,
                "metric": metric,
                "mean": row["mean"],
                "sd": row["std"],
                "rank": int(row["rank"])
            })

summary = pd.DataFrame(summary_rows)

require(len(summary) == 140, "Wrong summary length")

order = ["none"] + dates

for metric in metrics:

    print("\n" + "=" * 76)
    print("DATE OMISSION |", metric)
    print("Column date = excluded date")
    print("=" * 76)

    table = summary[
        summary.metric == metric
    ].pivot(
        index="arm",
        columns="excluded_date",
        values="mean"
    ).reindex(
        index=arms,
        columns=order
    )

    print(table.round(4).to_string())

print("\n[2] BEST CONFIGURATION BY SCENARIO")

best = summary[
    summary["rank"] == 1
].copy()

best_table = best.pivot_table(
    index="metric",
    columns="excluded_date",
    values="arm",
    aggfunc=lambda x: ", ".join(x)
).reindex(columns=order)

print(best_table.to_string())

# ============================================================
# 8. Influence of each date
# ============================================================

baseline = summary[
    summary.excluded_date == "none"
][["arm", "metric", "mean", "rank"]].rename(
    columns={
        "mean": "full_mean",
        "rank": "full_rank"
    }
)

influence = summary[
    summary.excluded_date != "none"
].merge(
    baseline,
    on=["arm", "metric"],
    validate="many_to_one"
)

influence["delta_after_exclusion"] = (
    influence["mean"] - influence.full_mean
)

influence["absolute_change"] = (
    influence.delta_after_exclusion.abs()
)

influence["rank_change"] = (
    influence["rank"] - influence.full_rank
)

influence["same_rank"] = (
    influence.rank_change == 0
)

date_influence = (
    influence.groupby(
        ["metric", "excluded_date"],
        as_index=False
    )
    .agg(
        mean_abs_change=("absolute_change", "mean"),
        max_abs_change=("absolute_change", "max"),
        unchanged_ranks=("same_rank", "sum")
    )
)

print("\n[3] ABSOLUTE INFLUENCE OF EACH DATE")

print(
    date_influence.round(4).to_string(index=False)
)

print("\n[4] EFFECT OF EXCLUDING 15 JUNE")

june15 = influence[
    influence.excluded_date == "2023-06-15"
]

print(
    june15.pivot(
        index="arm",
        columns="metric",
        values="delta_after_exclusion"
    )
    .reindex(arms)
    .round(4)
    .to_string()
)

# ============================================================
# 9. Exact paired bootstrap by scenario
# ============================================================

indices = np.asarray(
    list(product(range(5), repeat=5)),
    dtype=np.int64
)

def ci(values):

    x = np.asarray(values, dtype=float)

    require(x.shape == (5,), "Expected five seeds")

    boot = x[indices].mean(axis=1)

    lo, hi = np.quantile(
        boot, [0.025, 0.975],
        method="linear"
    )

    return float(lo), float(hi)

pairs = [
    ("raw_msi", "no_llr"),
    ("raw_rgb_nir", "raw_msi"),
    ("raw_rgb_nir", "f1"),
    ("raw_rgb_nir", "raw_rgb"),
    ("raw_msi", "f1"),
    ("raw_rgb_re", "f1")
]

contrast_rows = []

for excluded in order:

    d = scenarios[
        scenarios.excluded_date == excluded
    ]

    for metric in metrics:

        wide = d.pivot(
            index="seed",
            columns="arm",
            values=metric
        ).reindex(
            index=range(5),
            columns=arms
        )

        for arm, ref in pairs:

            delta = (
                wide[arm] - wide[ref]
            ).to_numpy()

            lo, hi = ci(delta)

            better = (
                int((delta < 0).sum())
                if metric in errors
                else int((delta > 0).sum())
            )

            contrast_rows.append({
                "excluded_date": excluded,
                "arm": arm,
                "reference": ref,
                "metric": metric,
                "mean_delta": delta.mean(),
                "sd_delta": delta.std(ddof=1),
                "ci_low": lo,
                "ci_high": hi,
                "better_seeds": better,
                "ci_excludes_zero": bool(
                    lo > 0 or hi < 0
                )
            })

contrasts = pd.DataFrame(contrast_rows)

require(len(contrasts) == 120, "Expected 120 contrasts")

# ============================================================
# 10. Identify direction reversals
# ============================================================

base_contrasts = contrasts[
    contrasts.excluded_date == "none"
][[
    "arm",
    "reference",
    "metric",
    "mean_delta",
    "ci_excludes_zero"
]].rename(columns={
    "mean_delta": "full_delta",
    "ci_excludes_zero": "full_ci_excludes_zero"
})

stability = contrasts[
    contrasts.excluded_date != "none"
].merge(
    base_contrasts,
    on=["arm", "reference", "metric"],
    validate="many_to_one"
)

stability["same_direction"] = (
    np.sign(stability.mean_delta)
    == np.sign(stability.full_delta)
)

stability["same_ci_status"] = (
    stability.ci_excludes_zero
    == stability.full_ci_excludes_zero
)

print("\n[5] RGB + NIR MINUS DIRECT FIVE-BAND")

focus = contrasts[
    (contrasts.arm == "raw_rgb_nir")
    & (contrasts.reference == "raw_msi")
]

print(
    focus[[
        "excluded_date",
        "metric",
        "mean_delta",
        "ci_low",
        "ci_high",
        "better_seeds"
    ]].round(4).to_string(index=False)
)

print("\n[6] DIRECT FIVE-BAND MINUS NO REFINEMENT")

focus2 = contrasts[
    (contrasts.arm == "raw_msi")
    & (contrasts.reference == "no_llr")
]

print(
    focus2[[
        "excluded_date",
        "metric",
        "mean_delta",
        "ci_low",
        "ci_high",
        "better_seeds"
    ]].round(4).to_string(index=False)
)

print("\n[7] DIRECTION REVERSALS")

reversals = stability[
    ~stability.same_direction
]

if len(reversals):

    print(
        reversals[[
            "excluded_date",
            "arm",
            "reference",
            "metric",
            "full_delta",
            "mean_delta"
        ]].round(4).to_string(index=False)
    )

else:
    print("No direction reversals")

# ============================================================
# 11. Estimate contribution of 15 June to MAE
# ============================================================

contribution_rows = []

for arm in arms:

    d = df[df.arm == arm]

    for metric in errors:

        date_mean = d.groupby("date")[metric].mean()

        n_images = d.groupby("date").n_images.first()

        macro_share = (
            100 * date_mean.loc["2023-06-15"]
            / date_mean.sum()
        )

        weighted = date_mean * n_images

        pooled_share = (
            100 * weighted.loc["2023-06-15"]
            / weighted.sum()
        )

        contribution_rows.append({
            "arm": arm,
            "metric": metric,
            "june15_macro_error_share_pct": macro_share,
            "june15_pooled_error_share_pct": pooled_share
        })

contribution = pd.DataFrame(contribution_rows)

print("\n[8] 15 JUNE CONTRIBUTION TO TOTAL ABSOLUTE ERROR")

print(
    contribution.round(3).to_string(index=False)
)

# ============================================================
# 12. Export evidence
# ============================================================

outputs = {
    "E10_07_gt_characteristics.csv": gt,
    "E10_07_all_scenarios_by_seed.csv": scenarios,
    "E10_07_scenario_summary.csv": summary,
    "E10_07_best_models.csv": best,
    "E10_07_model_date_influence.csv": influence,
    "E10_07_date_influence_summary.csv": date_influence,
    "E10_07_paired_bootstrap.csv": contrasts,
    "E10_07_contrast_stability.csv": stability,
    "E10_07_direction_reversals.csv": reversals,
    "E10_07_june15_error_contribution.csv": contribution
}

for name, frame in outputs.items():

    frame.to_csv(
        OUT / name,
        index=False
    )

report = {
    "status": "PASS",
    "analysis": "Post-hoc date omission sensitivity",
    "training_repeated": False,
    "arms": arms,
    "seeds": 5,
    "observed_dates": dates,
    "scenarios": 5,
    "metrics": metrics,
    "seed_results": len(scenarios),
    "paired_contrasts": len(contrasts),
    "bootstrap_samples": 3125,
    "direction_reversals": len(reversals),
    "E1_historical_omissions_verified": 140,
    "limitations": [
        "Omission from metric aggregation only",
        "No retraining after date omission",
        "Four observed acquisition dates",
        "No causal attribution to growth stage",
        "June 15 contains only twelve images"
    ],
    "outputs": {
        name: sha(OUT / name)
        for name in outputs
    },
    "elapsed_seconds": time.time() - t0
}

report_path = OUT / "E10_07_PASS.json"

report_path.write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 76)
print("Output:", OUT)
print("Report:", report_path)
print(f"Elapsed: {time.time()-t0:.1f} s")

print(
    "E10.07 DATE INFLUENCE PASS"
    " | 5 scenarios"
    " | 175 seed-level results"
    " | 120 paired contrasts"
)