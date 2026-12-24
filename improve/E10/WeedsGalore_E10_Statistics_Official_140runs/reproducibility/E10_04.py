# ============================================================
# E10.04 | PAIRED BOOTSTRAP CONFIDENCE INTERVALS
# Semantic and agricultural metrics
# ============================================================

from pathlib import Path
from itertools import product, combinations
import pandas as pd
import numpy as np
import hashlib
import json
import time

t0 = time.time()

W = Path("/kaggle/working")

SEM = W / "E10_evaluation/semantic_aggregation"
AGR = W / "E10_evaluation/agricultural_metrics"
E9 = W / "E9_evaluation/paired_statistics"

OUT = W / "E10_evaluation/paired_statistics"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("E10.04 | PAIRED BOOTSTRAP 95% CI")
print("=" * 76)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def verify_report(folder, filename):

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

    print(
        f"PASS {filename}"
        f" | {len(report['outputs'])} files"
    )

    return report

# ============================================================
# 1. Verify all source files
# ============================================================

sem_report = verify_report(
    SEM, "E10_02_PASS.json"
)

agr_report = verify_report(
    AGR, "E10_03_PASS.json"
)

e9_report = verify_report(
    E9, "E9_08_PASS.json"
)

arms = sem_report["arms"]

require(
    set(arms) == set(agr_report["arms"]),
    "Arm list mismatch"
)

# ============================================================
# 2. Load seed-level tables
# ============================================================

sem_macro = pd.read_csv(
    SEM / "E10_02_date_macro_by_seed.csv"
)

sem_pooled = pd.read_csv(
    SEM / "E10_02_pooled_by_seed.csv"
)

agr_macro = pd.read_csv(
    AGR / "E10_03_date_macro_by_seed.csv"
)

agr_pooled = pd.read_csv(
    AGR / "E10_03_image_pooled_by_seed.csv"
)

semantic_metrics = [
    "miou",
    "iou_weed",
    "iou_crop",
    "iou_bg"
]

agricultural_metrics = [
    "cover_mae_pp",
    "count_mae"
]

metrics = semantic_metrics + agricultural_metrics

def merge_metrics(s, a, aggregation):

    keys = ["arm", "seed"]

    require(
        not s.duplicated(keys).any(),
        "Duplicate semantic records"
    )

    require(
        not a.duplicated(keys).any(),
        "Duplicate agricultural records"
    )

    d = s[keys + semantic_metrics].merge(
        a[keys + agricultural_metrics],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    require(
        d["_merge"].eq("both").all(),
        "Unmatched seed records"
    )

    d = d.drop(columns="_merge")

    require(len(d) == 35, "Expected 35 records")

    require(
        set(d.arm) == set(arms),
        "Unexpected arms"
    )

    require(
        set(d.seed) == set(range(5)),
        "Unexpected seeds"
    )

    require(
        d.groupby("arm").seed.nunique().eq(5).all(),
        "Incomplete seed coverage"
    )

    require(
        np.isfinite(d[metrics].to_numpy()).all(),
        "Non-finite metrics"
    )

    d["aggregation"] = aggregation

    return d

macro = merge_metrics(
    sem_macro,
    agr_macro,
    "date_macro"
)

pooled = merge_metrics(
    sem_pooled,
    agr_pooled,
    "pooled"
)

combined = pd.concat(
    [macro, pooled],
    ignore_index=True
)

print("\nPASS 70 complete seed-level records")
print("PASS 7 arms | 5 seeds | 2 aggregation methods")

# ============================================================
# 3. Enumerate paired bootstrap samples
# ============================================================

indices = np.asarray(
    list(product(range(5), repeat=5)),
    dtype=np.int64
)

require(
    indices.shape == (3125, 5),
    "Bootstrap enumeration error"
)

print("\nBOOTSTRAP SETTINGS")
print("Resampling unit: paired seed")
print("Resamples: 3125")
print("Confidence level: 95%")
print("Method: percentile")
print("Dates: fixed observed acquisition dates")

def bootstrap(values):

    x = np.asarray(values, dtype=np.float64)

    require(
        x.shape == (5,),
        "Bootstrap requires five seeds"
    )

    require(
        np.isfinite(x).all(),
        "Undefined values"
    )

    boot = x[indices].mean(axis=1)

    lo, hi = np.quantile(
        boot,
        [0.025, 0.975],
        method="linear"
    )

    return {
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "min": float(x.min()),
        "max": float(x.max())
    }

# ============================================================
# 4. Define contrasts
# ============================================================

priority_pairs = [
    ("raw_msi", "no_llr"),
    ("raw_rgb_nir", "raw_msi"),
    ("raw_rgb_nir", "f1"),
    ("raw_rgb_nir", "raw_rgb"),
    ("raw_msi", "f1"),
    ("raw_rgb_re", "f1"),
    ("raw_rgb_re", "raw_rgb"),
    ("encoder_h2", "raw_msi"),
    ("f1", "no_llr")
]

pairs = list(priority_pairs)

covered = {
    frozenset(pair)
    for pair in priority_pairs
}

for a, b in combinations(arms, 2):

    if frozenset((a, b)) not in covered:
        pairs.append((a, b))

require(len(pairs) == 21, "Expected 21 pairs")

# ============================================================
# 5. Individual and paired bootstrap intervals
# ============================================================

individual_rows = []
paired_rows = []
seed_rows = []

for aggregation, frame in [
    ("date_macro", macro),
    ("pooled", pooled)
]:

    for metric in metrics:

        wide = (
            frame.pivot(
                index="seed",
                columns="arm",
                values=metric
            )
            .reindex(index=range(5), columns=arms)
        )

        require(
            not wide.isna().any().any(),
            f"Missing observations: {metric}"
        )

        lower_better = metric in agricultural_metrics

        unit = (
            "plants_per_image"
            if metric == "count_mae"
            else "percentage_points"
        )

        # Individual CI

        for arm in arms:

            values = wide[arm].to_numpy()

            s = bootstrap(values)

            individual_rows.append({
                "aggregation": aggregation,
                "arm": arm,
                "metric": metric,
                "unit": (
                    "percent"
                    if metric in semantic_metrics
                    else unit
                ),
                **s,
                "seeds": 5
            })

        # Paired contrasts

        for arm, reference in pairs:

            delta = (
                wide[arm] - wide[reference]
            ).to_numpy()

            s = bootstrap(delta)

            better = (
                int((delta < 0).sum())
                if lower_better
                else int((delta > 0).sum())
            )

            excludes_zero = bool(
                s["ci_low"] > 0
                or s["ci_high"] < 0
            )

            paired_rows.append({
                "aggregation": aggregation,
                "arm": arm,
                "reference": reference,
                "metric": metric,
                "unit": unit,
                "mean_delta": s["mean"],
                "sd_delta": s["sd"],
                "ci_low": s["ci_low"],
                "ci_high": s["ci_high"],
                "min_delta": s["min"],
                "max_delta": s["max"],
                "better_seeds": better,
                "positive_seeds": int((delta > 0).sum()),
                "negative_seeds": int((delta < 0).sum()),
                "zero_seeds": int((delta == 0).sum()),
                "ci_excludes_zero": excludes_zero,
                "lower_is_better": lower_better,
                "seeds": 5
            })

            for seed, value in enumerate(delta):

                seed_rows.append({
                    "aggregation": aggregation,
                    "arm": arm,
                    "reference": reference,
                    "metric": metric,
                    "seed": seed,
                    "arm_value": wide.loc[seed, arm],
                    "reference_value":
                        wide.loc[seed, reference],
                    "delta": float(value)
                })

individual = pd.DataFrame(individual_rows)
paired = pd.DataFrame(paired_rows)
seed_delta = pd.DataFrame(seed_rows)

require(len(individual) == 84, "Wrong individual CI count")
require(len(paired) == 252, "Wrong paired CI count")
require(len(seed_delta) == 1260, "Wrong seed delta count")

print("\nPASS 84 individual confidence intervals")
print("PASS 252 paired confidence intervals")
print("PASS 1260 seed-level differences")

# ============================================================
# 6. Cross-check Count MAE CI against E9.08
# ============================================================

print("\n[1] E9 COUNT MAE REPRODUCTION")

e9_individual = pd.read_csv(
    E9 / "E9_08_individual_bootstrap_ci.csv"
)

e9_individual = e9_individual[
    (e9_individual.scenario == "full_156")
    & (e9_individual.threshold == 0.50)
    & (e9_individual.metric == "count_mae")
]

current = individual[
    (individual.aggregation == "pooled")
    & (individual.metric == "count_mae")
]

check = current.merge(
    e9_individual,
    on="arm",
    suffixes=("_new", "_e9"),
    validate="one_to_one"
)

require(len(check) == 7, "Missing E9 count reference")

for col in ["mean", "sd", "ci_low", "ci_high"]:

    error = np.abs(
        check[col + "_new"]
        - check[col + "_e9"]
    ).max()

    require(
        error < 1e-9,
        f"E9 count CI mismatch: {col}"
    )

    print(
        f"PASS {col:10s}"
        f" | max error={error:.10f}"
    )

# ============================================================
# 7. Print individual estimates
# ============================================================

focus_metrics = [
    "miou",
    "iou_weed",
    "cover_mae_pp",
    "count_mae"
]

for aggregation in ["date_macro", "pooled"]:

    print("\n" + "=" * 76)
    print("INDIVIDUAL 95% CI |", aggregation)
    print("=" * 76)

    selected = individual[
        (individual.aggregation == aggregation)
        & individual.metric.isin(focus_metrics)
    ].copy()

    selected["formatted"] = selected.apply(
        lambda r: (
            f"{r['mean']:.3f} "
            f"[{r.ci_low:.3f}, {r.ci_high:.3f}]"
        ),
        axis=1
    )

    table = selected.pivot(
        index="arm",
        columns="metric",
        values="formatted"
    )

    print(
        table.reindex(
            index=arms,
            columns=focus_metrics
        ).to_string()
    )

# ============================================================
# 8. Main contrasts
# ============================================================

focus_pairs = [
    ("raw_msi", "no_llr"),
    ("raw_rgb_nir", "raw_msi"),
    ("raw_rgb_nir", "f1"),
    ("raw_rgb_nir", "raw_rgb"),
    ("raw_msi", "f1"),
    ("raw_rgb_re", "f1")
]

focus_rows = []

print("\n" + "=" * 76)
print("MAIN PAIRED COMPARISONS")
print("Semantic metrics: positive = better")
print("MAE metrics: negative = better")
print("=" * 76)

for a, b in focus_pairs:

    sub = paired[
        (paired.arm == a)
        & (paired.reference == b)
        & paired.metric.isin(focus_metrics)
    ].copy()

    focus_rows.append(sub)

    print(f"\n{a} minus {b}")

    print(
        sub[[
            "aggregation",
            "metric",
            "mean_delta",
            "ci_low",
            "ci_high",
            "better_seeds",
            "ci_excludes_zero"
        ]].round(4).to_string(index=False)
    )

focus = pd.concat(
    focus_rows,
    ignore_index=True
)

# ============================================================
# 9. Aggregation sensitivity of paired CIs
# ============================================================

primary = paired[
    paired.aggregation == "date_macro"
]

secondary = paired[
    paired.aggregation == "pooled"
]

keys = ["arm", "reference", "metric"]

stability = primary.merge(
    secondary,
    on=keys,
    suffixes=("_macro", "_pooled"),
    validate="one_to_one"
)

stability["same_direction"] = (
    np.sign(stability.mean_delta_macro)
    == np.sign(stability.mean_delta_pooled)
)

stability["same_ci_status"] = (
    stability.ci_excludes_zero_macro
    == stability.ci_excludes_zero_pooled
)

print("\n[2] AGGREGATION SENSITIVITY")

for metric in focus_metrics:

    s = stability[stability.metric == metric]

    print(
        f"{metric:16s}"
        f" | same direction "
        f"{int(s.same_direction.sum())}/{len(s)}"
        f" | same CI status "
        f"{int(s.same_ci_status.sum())}/{len(s)}"
    )

# ============================================================
# 10. Save results
# ============================================================

outputs = {
    "E10_04_all_metrics_by_seed.csv": combined,
    "E10_04_individual_ci.csv": individual,
    "E10_04_paired_ci.csv": paired,
    "E10_04_paired_seed_differences.csv": seed_delta,
    "E10_04_main_contrasts.csv": focus,
    "E10_04_aggregation_sensitivity.csv": stability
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
    "arm_pairs": 21,
    "metrics": metrics,
    "bootstrap_unit": "paired seed",
    "bootstrap_samples": 3125,
    "bootstrap_method":
        "Exhaustive enumeration with replacement",
    "confidence_level": 0.95,
    "interval_method": "percentile",
    "quantile_method": "linear",
    "individual_ci_rows": len(individual),
    "paired_ci_rows": len(paired),
    "seed_delta_rows": len(seed_delta),
    "E9_count_CI_reproduced": True,
    "primary_aggregation": "date_macro",
    "secondary_aggregation": {
        "semantic": "pooled confusion matrices",
        "agricultural": "equal image weighting"
    },
    "limitations": [
        "Conditional on four observed acquisition dates",
        "Five independent seed-level observations",
        "Exploratory comparisons without multiplicity correction"
    ],
    "outputs": {
        name: sha(OUT / name)
        for name in outputs
    },
    "elapsed_seconds": time.time() - t0
}

report_path = OUT / "E10_04_PASS.json"

report_path.write_text(
    json.dumps(audit, indent=2)
)

print("\n" + "=" * 76)
print("Output:", OUT)
print("Report:", report_path)
print(f"Elapsed: {time.time()-t0:.1f} s")

print(
    "E10.04 BOOTSTRAP PASS"
    " | 7 arms"
    " | 21 pairs"
    " | 252 paired CI"
    " | 3125 resamples"
)