# ============================================================
# E10.05 | AGGREGATION ROBUSTNESS AND RANK STABILITY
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

SRC = W / "E10_evaluation/paired_statistics"

OUT = W / "E10_evaluation/aggregation_robustness"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("E10.05 | AGGREGATION ROBUSTNESS")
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
# 1. Verify E10.04 results
# ============================================================

report = json.loads(
    (SRC / "E10_04_PASS.json").read_text()
)

require(report["status"] == "PASS", "E10.04 not verified")

for name, expected in report["outputs"].items():

    p = SRC / name

    require(
        p.exists() and sha(p) == expected,
        f"SHA mismatch: {name}"
    )

print("PASS E10.04 output hashes")

individual = pd.read_csv(
    SRC / "E10_04_individual_ci.csv"
)

paired = pd.read_csv(
    SRC / "E10_04_paired_ci.csv"
)

seed_data = pd.read_csv(
    SRC / "E10_04_all_metrics_by_seed.csv"
)

arms = report["arms"]

metrics = [
    "miou",
    "iou_weed",
    "cover_mae_pp",
    "count_mae"
]

lower_metrics = [
    "cover_mae_pp",
    "count_mae"
]

require(len(individual) == 84, "Wrong individual rows")
require(len(paired) == 252, "Wrong paired rows")
require(len(seed_data) == 70, "Wrong seed rows")

print("PASS 7 arms | 21 contrasts | 5 seeds")

# ============================================================
# 2. Rank stability across aggregation methods
# ============================================================

print("\n[1] MODEL RANKING STABILITY")

ranking_rows = []
correlation_rows = []

for metric in metrics:

    ascending = metric in lower_metrics

    tab = individual[
        individual.metric == metric
    ].pivot(
        index="arm",
        columns="aggregation",
        values="mean"
    ).reindex(arms)

    require(
        not tab.isna().any().any(),
        f"Missing metric: {metric}"
    )

    tab["macro_rank"] = tab.date_macro.rank(
        ascending=ascending,
        method="average"
    )

    tab["pooled_rank"] = tab.pooled.rank(
        ascending=ascending,
        method="average"
    )

    tab["rank_change"] = (
        tab.pooled_rank - tab.macro_rank
    )

    tab["abs_rank_change"] = tab.rank_change.abs()

    rho = spearmanr(
        tab.macro_rank,
        tab.pooled_rank
    ).statistic

    tau = kendalltau(
        tab.macro_rank,
        tab.pooled_rank
    ).statistic

    best_macro = tab.macro_rank.idxmin()
    best_pooled = tab.pooled_rank.idxmin()

    correlation_rows.append({
        "metric": metric,
        "spearman_rho": float(rho),
        "kendall_tau": float(tau),
        "best_macro": best_macro,
        "best_pooled": best_pooled,
        "same_best": best_macro == best_pooled,
        "unchanged_ranks": int(
            (tab.rank_change == 0).sum()
        ),
        "max_abs_rank_change": float(
            tab.abs_rank_change.max()
        )
    })

    tab["metric"] = metric

    ranking_rows.append(tab.reset_index())

    print(f"\n{metric}")

    print(
        tab[[
            "date_macro",
            "pooled",
            "macro_rank",
            "pooled_rank",
            "rank_change"
        ]].round(4).to_string()
    )

ranking = pd.concat(
    ranking_rows,
    ignore_index=True
)

correlations = pd.DataFrame(correlation_rows)

print("\n[2] RANK CORRELATIONS")

print(correlations.round(5).to_string(index=False))

# ============================================================
# 3. Seed-specific rank stability
# ============================================================

seed_rank_rows = []

for metric in metrics:

    ascending = metric in lower_metrics

    for seed in range(5):

        d = seed_data[
            seed_data.seed == seed
        ].pivot(
            index="arm",
            columns="aggregation",
            values=metric
        ).reindex(arms)

        a = d.date_macro.rank(
            ascending=ascending
        )

        b = d.pooled.rank(
            ascending=ascending
        )

        seed_rank_rows.append({
            "metric": metric,
            "seed": seed,
            "spearman_rho": float(
                spearmanr(a, b).statistic
            ),
            "kendall_tau": float(
                kendalltau(a, b).statistic
            ),
            "best_macro": a.idxmin(),
            "best_pooled": b.idxmin(),
            "same_best": a.idxmin() == b.idxmin()
        })

seed_ranking = pd.DataFrame(seed_rank_rows)

print("\n[3] RANK STABILITY ACROSS INDIVIDUAL SEEDS")

seed_summary = (
    seed_ranking.groupby("metric")
    .agg(
        rho_mean=("spearman_rho", "mean"),
        rho_min=("spearman_rho", "min"),
        rho_max=("spearman_rho", "max"),
        tau_mean=("kendall_tau", "mean"),
        same_best_seeds=("same_best", "sum")
    )
    .reset_index()
)

print(seed_summary.round(4).to_string(index=False))

# ============================================================
# 4. Pairwise contrast stability
# ============================================================

p = paired[
    paired.metric.isin(metrics)
].copy()

a = p[p.aggregation == "date_macro"]
b = p[p.aggregation == "pooled"]

keys = ["arm", "reference", "metric"]

stability = a.merge(
    b,
    on=keys,
    suffixes=("_macro", "_pooled"),
    validate="one_to_one"
)

require(len(stability) == 84, "Expected 84 comparisons")

stability["same_direction"] = (
    np.sign(stability.mean_delta_macro)
    == np.sign(stability.mean_delta_pooled)
)

stability["same_ci_status"] = (
    stability.ci_excludes_zero_macro
    == stability.ci_excludes_zero_pooled
)

stability["both_ci_exclude_zero"] = (
    stability.ci_excludes_zero_macro
    & stability.ci_excludes_zero_pooled
)

stability["consistent_nonzero_direction"] = (
    stability.same_direction
    & stability.both_ci_exclude_zero
)

stability["absolute_delta_change"] = (
    stability.mean_delta_pooled
    - stability.mean_delta_macro
).abs()

# ------------------------------------------------------------
# Classify descriptive robustness
# ------------------------------------------------------------

def classify(row):

    if not row["same_direction"]:
        return "direction_changed"

    if row["both_ci_exclude_zero"]:
        return "both_intervals_exclude_zero"

    if not row["same_ci_status"]:
        return "interval_status_changed"

    return "both_intervals_include_zero"

stability["classification"] = stability.apply(
    classify,
    axis=1
)

# ============================================================
# 5. Summarize all 21 model pairs
# ============================================================

summary_rows = []

for metric in metrics:

    d = stability[
        stability.metric == metric
    ]

    require(len(d) == 21, "Expected 21 comparisons")

    summary_rows.append({
        "metric": metric,
        "pairs": len(d),
        "same_direction": int(
            d.same_direction.sum()
        ),
        "same_direction_pct": float(
            100 * d.same_direction.mean()
        ),
        "same_ci_status": int(
            d.same_ci_status.sum()
        ),
        "same_ci_status_pct": float(
            100 * d.same_ci_status.mean()
        ),
        "both_ci_exclude_zero_same_direction": int(
            d.consistent_nonzero_direction.sum()
        ),
        "direction_changes": int(
            (~d.same_direction).sum()
        ),
        "interval_status_changes": int(
            (~d.same_ci_status).sum()
        )
    })

summary = pd.DataFrame(summary_rows)

print("\n[4] PAIRWISE AGGREGATION ROBUSTNESS")

print(summary.round(3).to_string(index=False))

# ============================================================
# 6. Identify reversals
# ============================================================

reversals = stability[
    ~stability.same_direction
].copy()

print("\n[5] DIRECTION REVERSALS")

display_cols = [
    "arm",
    "reference",
    "metric",
    "mean_delta_macro",
    "mean_delta_pooled",
    "ci_low_macro",
    "ci_high_macro",
    "ci_low_pooled",
    "ci_high_pooled"
]

if len(reversals):

    print(
        reversals[display_cols]
        .round(4)
        .to_string(index=False)
    )

else:
    print("No direction reversals")

# ============================================================
# 7. Identify changes in bootstrap interval status
# ============================================================

ci_changes = stability[
    ~stability.same_ci_status
].copy()

print("\n[6] CHANGES IN CI STATUS")

if len(ci_changes):

    print(
        ci_changes[display_cols + [
            "ci_excludes_zero_macro",
            "ci_excludes_zero_pooled"
        ]]
        .round(4)
        .to_string(index=False)
    )

else:
    print("No changes in interval status")

# ============================================================
# 8. Focus on paper-relevant contrasts
# ============================================================

focus_pairs = [
    ("raw_msi", "no_llr"),
    ("raw_rgb_nir", "raw_msi"),
    ("raw_rgb_nir", "f1"),
    ("raw_rgb_nir", "raw_rgb"),
    ("raw_msi", "f1"),
    ("raw_rgb_re", "f1")
]

focus_frames = []

for arm, ref in focus_pairs:

    d = stability[
        (stability.arm == arm)
        & (stability.reference == ref)
    ].copy()

    require(
        len(d) == 4,
        f"Missing contrast: {arm} vs {ref}"
    )

    focus_frames.append(d)

focus = pd.concat(
    focus_frames,
    ignore_index=True
)

print("\n[7] MANUSCRIPT CONTRASTS")

print(
    focus[[
        "arm",
        "reference",
        "metric",
        "mean_delta_macro",
        "mean_delta_pooled",
        "classification"
    ]]
    .round(4)
    .to_string(index=False)
)

# ============================================================
# 9. Verify against E10.04
# ============================================================

reference = pd.read_csv(
    SRC / "E10_04_aggregation_sensitivity.csv"
)

reference = reference[
    reference.metric.isin(metrics)
]

verification = stability.merge(
    reference[keys + [
        "same_direction",
        "same_ci_status"
    ]],
    on=keys,
    suffixes=("", "_ref"),
    validate="one_to_one"
)

require(len(verification) == 84, "Missing comparisons")

require(
    (
        verification.same_direction
        == verification.same_direction_ref
    ).all(),
    "Direction stability mismatch"
)

require(
    (
        verification.same_ci_status
        == verification.same_ci_status_ref
    ).all(),
    "CI stability mismatch"
)

print("\nPASS 84/84 comparisons matched E10.04")

# ============================================================
# 10. Save outputs
# ============================================================

outputs = {
    "E10_05_model_ranking.csv": ranking,
    "E10_05_rank_correlations.csv": correlations,
    "E10_05_seed_rank_correlations.csv": seed_ranking,
    "E10_05_seed_rank_summary.csv": seed_summary,
    "E10_05_all_contrasts.csv": stability,
    "E10_05_robustness_summary.csv": summary,
    "E10_05_direction_reversals.csv": reversals,
    "E10_05_ci_status_changes.csv": ci_changes,
    "E10_05_manuscript_contrasts.csv": focus
}

for name, frame in outputs.items():

    frame.to_csv(
        OUT / name,
        index=False
    )

audit = {
    "status": "PASS",
    "arms": arms,
    "metrics": metrics,
    "seeds": 5,
    "pairs_per_metric": 21,
    "total_comparisons": 84,
    "direction_reversals": len(reversals),
    "ci_status_changes": len(ci_changes),
    "same_best_all_metrics": bool(
        correlations.same_best.all()
    ),
    "reference_comparisons_verified": 84,
    "interpretation": (
        "Descriptive stability under equal-date and pooled "
        "aggregation. Rank correlations use seven configurations."
    ),
    "outputs": {
        name: sha(OUT / name)
        for name in outputs
    },
    "elapsed_seconds": time.time() - t0
}

report_path = OUT / "E10_05_PASS.json"

report_path.write_text(
    json.dumps(audit, indent=2)
)

print("\n" + "=" * 76)

print("Direction reversals:", len(reversals))
print("CI status changes:", len(ci_changes))

print(
    "Same best model across all four metrics:",
    audit["same_best_all_metrics"]
)

print("\nOutput:", OUT)
print("Report:", report_path)
print(f"Elapsed: {time.time()-t0:.1f} s")

print(
    "E10.05 ROBUSTNESS PASS"
    " | 7 arms"
    " | 4 metrics"
    " | 84 paired comparisons"
)