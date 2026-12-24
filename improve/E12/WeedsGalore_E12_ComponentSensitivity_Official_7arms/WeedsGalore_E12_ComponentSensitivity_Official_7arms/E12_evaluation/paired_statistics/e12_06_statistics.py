# ============================================================
# E12.06 | PAIRED BOOTSTRAP AND RANKING STABILITY
# ============================================================

from pathlib import Path
from itertools import product, combinations
import hashlib
import json
import time

import numpy as np
import pandas as pd

from scipy.stats import spearmanr

START = time.perf_counter()

WORK = Path("/kaggle/working")
ROOT = WORK / "E12_evaluation"

OUT = ROOT / "paired_statistics"
OUT.mkdir(parents=True, exist_ok=True)

REPORT_PATH = (
    ROOT / "area_sensitivity/E12_05_PASS.json"
)

EXPECTED_SHA = (
    "902557b31604f5dcb4acc0a0c164a25b86a9bdb2883462a3b7098bc86a2f7d86"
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
print("E12.06 | PAIRED BOOTSTRAP AND RANKING STABILITY")
print("=" * 76)

# ============================================================
# 1. Evidence verification
# ============================================================

print("\n[1] EVIDENCE VERIFICATION")

require(
    sha(REPORT_PATH) == EXPECTED_SHA,
    "E12.05 report SHA mismatch"
)

report = read_json(REPORT_PATH)

require(
    report["status"] == "PASS",
    "E12.05 not passed"
)

for key, item in report["outputs"].items():

    require(
        sha(item["path"]) == item["sha256"],
        f"Checksum mismatch: {key}"
    )

    print("PASS", key)

protocol_path = Path(report["protocol"])

require(
    sha(protocol_path) == report["protocol_sha256"],
    "Protocol mismatch"
)

protocol = read_json(protocol_path)

require(
    protocol["status"] == "LOCKED",
    "Protocol not locked"
)

ARMS = protocol["arms"]
AREAS = protocol["area_thresholds_px"]
THRESHOLDS = protocol["iou_thresholds"]
SEEDS = protocol["seeds"]

require(AREAS == [0, 3, 5, 10], "Area mismatch")
require(SEEDS == [0, 1, 2, 3, 4], "Seed mismatch")

def load_table(key):

    return pd.read_csv(
        report["outputs"][key]["path"]
    )

images = load_table("per_image")
sizes = load_table("per_image_size")
filters = load_table("filter_statistics")
reference = load_table("pooled_by_seed")

require(len(images) == 43680, "Image rows mismatch")
require(len(sizes) == 131040, "Size rows mismatch")
require(len(filters) == 21840, "Filter rows mismatch")

excluded = set(report["excluded_images"])

require(len(excluded) == 4, "Exclusion mismatch")

print("PASS 7 arms | 5 seeds | 4 areas | 2 IoU thresholds")

# ============================================================
# 2. Exhaustive paired bootstrap
# ============================================================

BOOT = np.asarray(
    list(product(range(5), repeat=5)),
    dtype=np.int16
)

require(BOOT.shape == (3125, 5), "Bootstrap enumeration error")

def bootstrap(values):

    x = np.asarray(values, dtype=np.float64)

    require(x.shape == (5,), "Expected five seed values")

    require(
        np.isfinite(x).all(),
        "Non-finite bootstrap input"
    )

    means = x[BOOT].mean(axis=1)

    low, high = np.quantile(
        means,
        [0.025, 0.975],
        method="linear"
    )

    return {
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "ci_low": float(low),
        "ci_high": float(high),
    }

print("\n[2] BOOTSTRAP PROTOCOL")
print("Unit: paired seed")
print("Seeds:", SEEDS)
print("Resamples:", len(BOOT))
print("Confidence level: 95%")
print("Method: exhaustive percentile")
print("Dates: fixed observed acquisition dates")

# ============================================================
# 3. Metric aggregation
# ============================================================

BASE = [
    "arm",
    "seed",
    "min_area",
    "threshold"
]

METRICS = [
    "precision",
    "recall",
    "f1",
    "recall_small",
    "recall_medium",
    "recall_large",
    "mean_matched_iou",
    "mean_iou_all_gt",
    "count_mae",
    "count_bias",
]

RANK_METRICS = [
    "precision",
    "recall",
    "f1",
    "recall_small",
    "recall_medium",
    "recall_large",
    "mean_matched_iou",
    "mean_iou_all_gt",
    "count_mae",
]

HIGHER = {
    metric: metric != "count_mae"
    for metric in RANK_METRICS
}

def safe_pct(numerator, denominator):

    return (
        100.0 * numerator
        / denominator.replace(0, np.nan)
    )

def aggregate(im, sz, keys):

    result = im.groupby(keys).agg(
        n_images=("name", "size"),
        n_gt=("n_gt", "sum"),
        n_pred=("n_pred", "sum"),
        tp=("tp", "sum"),
        fp=("fp", "sum"),
        fn=("fn", "sum"),
        matched_iou_sum=("matched_iou_sum", "sum"),
        count_mae=("abs_count_error", "mean"),
        count_bias=("count_error", "mean"),
    ).reset_index()

    result["precision"] = safe_pct(
        result.tp,
        result.tp + result.fp
    )

    result["recall"] = safe_pct(
        result.tp,
        result.tp + result.fn
    )

    result["f1"] = safe_pct(
        2 * result.tp,
        2 * result.tp + result.fp + result.fn
    )

    result["mean_matched_iou"] = safe_pct(
        result.matched_iou_sum,
        result.tp
    )

    result["mean_iou_all_gt"] = safe_pct(
        result.matched_iou_sum,
        result.n_gt
    )

    for size_bin in ["small", "medium", "large"]:

        sub = sz.loc[
            sz.size_bin.eq(size_bin)
        ].groupby(keys)[
            ["tp", "fn"]
        ].sum().reset_index()

        metric = f"recall_{size_bin}"

        sub[metric] = safe_pct(
            sub.tp,
            sub.tp + sub.fn
        )

        result = result.merge(
            sub[keys + [metric]],
            on=keys,
            validate="one_to_one"
        )

    return result

seed_tables = []
date_tables = []
undefined_rows = []

print("\n[3] DATE-MACRO AND POOLED AGGREGATION")

for dataset in ["full", "reduced"]:

    if dataset == "full":

        im = images.copy()
        sz = sizes.copy()

        expected_images = 156
        expected_gt = 10029

    else:

        im = images.loc[
            ~images.name.isin(excluded)
        ].copy()

        sz = sizes.loc[
            ~sizes.name.isin(excluded)
        ].copy()

        expected_images = 152
        expected_gt = 9695

    pooled = aggregate(im, sz, BASE)

    dated = aggregate(
        im,
        sz,
        BASE + ["fold"]
    )

    require(
        len(pooled) == 280,
        f"{dataset}: pooled coverage mismatch"
    )

    require(
        len(dated) == 1120,
        f"{dataset}: date coverage mismatch"
    )

    require(
        pooled.n_images.eq(expected_images).all(),
        f"{dataset}: image support mismatch"
    )

    require(
        pooled.n_gt.eq(expected_gt).all(),
        f"{dataset}: GT support mismatch"
    )

    for metric in METRICS:

        missing = dated[metric].isna()

        if missing.any():

            missing_df = dated.loc[
                missing,
                BASE + ["fold"]
            ].copy()

            missing_df["metric"] = metric
            missing_df["dataset"] = dataset

            undefined_rows.append(missing_df)

    # Undefined per-date metrics are excluded from their
    # macro average and their support is reported explicitly.

    macro = dated.groupby(BASE)[
        METRICS
    ].mean().reset_index()

    date_support = dated.groupby(BASE)[
        METRICS
    ].count().add_prefix(
        "defined_dates_"
    ).reset_index()

    macro = macro.merge(
        date_support,
        on=BASE,
        validate="one_to_one"
    )

    macro["aggregation"] = "date_macro"
    pooled["aggregation"] = "pooled"

    macro["dataset"] = dataset
    pooled["dataset"] = dataset
    dated["dataset"] = dataset

    seed_tables.extend([macro, pooled])
    date_tables.append(dated)

    print(
        f"PASS {dataset:8s} | "
        f"{expected_images} images | "
        f"{expected_gt} GT | "
        f"{len(dated)} date-level rows"
    )

seed_df = pd.concat(
    seed_tables,
    ignore_index=True
)

date_df = pd.concat(
    date_tables,
    ignore_index=True
)

if undefined_rows:

    undefined_df = pd.concat(
        undefined_rows,
        ignore_index=True
    )

else:

    undefined_df = pd.DataFrame(
        columns=BASE + [
            "fold", "metric", "dataset"
        ]
    )

print("\nUndefined date-level metrics:", len(undefined_df))

if len(undefined_df):

    print(
        undefined_df.groupby(
            ["dataset", "metric", "fold"]
        ).size().to_string()
    )

require(
    len(seed_df) == 1120,
    "Seed table coverage mismatch"
)

require(
    np.isfinite(
        seed_df[METRICS].to_numpy()
    ).all(),
    "Undefined seed-level metrics"
)

# All four dates must contribute to primary count metrics.

macro_rows = seed_df.loc[
    seed_df.aggregation.eq("date_macro")
]

for metric in [
    "precision", "recall", "f1",
    "count_mae", "count_bias"
]:

    require(
        macro_rows[f"defined_dates_{metric}"].eq(4).all(),
        f"Missing date support: {metric}"
    )

# ============================================================
# 4. Reproduce E12.05 pooled results
# ============================================================

print("\n[4] E12.05 POOLED REPRODUCTION")

full_pooled = seed_df.loc[
    seed_df.dataset.eq("full")
    & seed_df.aggregation.eq("pooled")
]

joined = full_pooled.merge(
    reference,
    on=BASE,
    suffixes=("_new", "_ref"),
    validate="one_to_one"
)

require(len(joined) == 280, "Reference pairing mismatch")

for metric in METRICS:

    error = (
        joined[f"{metric}_new"]
        - joined[f"{metric}_ref"]
    ).abs().max()

    require(
        error < 1e-8,
        f"Reproduction mismatch: {metric}"
    )

    print(
        f"PASS {metric:22s} | "
        f"max error={error:.12g}"
    )

# ============================================================
# 5. Individual confidence intervals
# ============================================================

print("\n[5] INDIVIDUAL CONFIDENCE INTERVALS")

INDEX = [
    "dataset",
    "aggregation",
    "threshold",
    "min_area",
    "arm",
]

seed_lookup = {}
individual_rows = []

for key, group in seed_df.groupby(INDEX):

    dataset, aggregation, threshold, area, arm = key

    group = group.sort_values("seed")

    require(
        group.seed.tolist() == SEEDS,
        f"Seed pairing mismatch: {key}"
    )

    for metric in METRICS:

        values = group[metric].to_numpy(dtype=float)

        seed_lookup[
            (dataset, aggregation, threshold, area, arm, metric)
        ] = values

        stats = bootstrap(values)

        individual_rows.append({
            "dataset": dataset,
            "aggregation": aggregation,
            "threshold": threshold,
            "min_area": area,
            "arm": arm,
            "metric": metric,
            **stats,
        })

individual = pd.DataFrame(individual_rows)

require(
    len(individual) == 2240,
    "Individual CI coverage mismatch"
)

print("PASS individual 95% CI:", len(individual))

# ============================================================
# 6. Area threshold vs baseline
# ============================================================

print("\n[6] AREA THRESHOLD CONTRASTS")

def delta_statistics(values, metric):

    stats = bootstrap(values)

    if metric == "count_mae":

        better = int((values < 0).sum())

    elif metric == "count_bias":

        better = None

    else:

        better = int((values > 0).sum())

    return {
        "mean_delta": stats["mean"],
        "sd_delta": stats["sd"],
        "ci_low": stats["ci_low"],
        "ci_high": stats["ci_high"],
        "positive_seeds": int((values > 0).sum()),
        "negative_seeds": int((values < 0).sum()),
        "zero_seeds": int((values == 0).sum()),
        "better_seeds": better,
        "ci_excludes_zero": bool(
            stats["ci_low"] > 0
            or stats["ci_high"] < 0
        ),
    }

area_rows = []

for dataset in ["full", "reduced"]:
    for aggregation in ["date_macro", "pooled"]:
        for threshold in THRESHOLDS:
            for arm in ARMS:
                for metric in METRICS:

                    baseline = seed_lookup[
                        (
                            dataset, aggregation,
                            threshold, 0, arm, metric
                        )
                    ]

                    for area in [3, 5, 10]:

                        current = seed_lookup[
                            (
                                dataset, aggregation,
                                threshold, area, arm, metric
                            )
                        ]

                        delta = current - baseline

                        area_rows.append({
                            "dataset": dataset,
                            "aggregation": aggregation,
                            "threshold": threshold,
                            "arm": arm,
                            "min_area": area,
                            "reference_area": 0,
                            "metric": metric,
                            **delta_statistics(delta, metric),
                        })

area_ci = pd.DataFrame(area_rows)

require(
    len(area_ci) == 1680,
    "Area CI coverage mismatch"
)

print("PASS paired area contrasts:", len(area_ci))

# ============================================================
# 7. All 21 paired model comparisons
# ============================================================

print("\n[7] PAIRED MODEL CONTRASTS")

model_pairs = list(combinations(ARMS, 2))

require(len(model_pairs) == 21, "Model pair mismatch")

pair_rows = []

for dataset in ["full", "reduced"]:
    for aggregation in ["date_macro", "pooled"]:
        for threshold in THRESHOLDS:
            for area in AREAS:
                for arm_a, arm_b in model_pairs:
                    for metric in METRICS:

                        a = seed_lookup[
                            (
                                dataset, aggregation,
                                threshold, area,
                                arm_a, metric
                            )
                        ]

                        b = seed_lookup[
                            (
                                dataset, aggregation,
                                threshold, area,
                                arm_b, metric
                            )
                        ]

                        pair_rows.append({
                            "dataset": dataset,
                            "aggregation": aggregation,
                            "threshold": threshold,
                            "min_area": area,
                            "arm": arm_a,
                            "reference": arm_b,
                            "metric": metric,
                            **delta_statistics(
                                a - b,
                                metric
                            ),
                        })

pair_ci = pd.DataFrame(pair_rows)

require(
    len(pair_ci) == 6720,
    "Paired CI coverage mismatch"
)

print("PASS 21 model pairs")
print("PASS paired confidence intervals:", len(pair_ci))

# ============================================================
# 8. Ranking stability
# ============================================================

print("\n[8] RANKING STABILITY")

ranking_rows = []
rank_summary_rows = []

for dataset in ["full", "reduced"]:
    for aggregation in ["date_macro", "pooled"]:
        for threshold in THRESHOLDS:
            for metric in RANK_METRICS:

                subset = individual.loc[
                    individual.dataset.eq(dataset)
                    & individual.aggregation.eq(aggregation)
                    & individual.threshold.eq(threshold)
                    & individual.metric.eq(metric)
                ]

                table = subset.pivot(
                    index="arm",
                    columns="min_area",
                    values="mean"
                ).loc[ARMS, AREAS]

                ranks = table.rank(
                    axis=0,
                    ascending=not HIGHER[metric],
                    method="min"
                )

                baseline_best = sorted(
                    ranks.index[ranks[0].eq(1)].tolist()
                )

                for area in AREAS:

                    best = sorted(
                        ranks.index[
                            ranks[area].eq(1)
                        ].tolist()
                    )

                    rho = float(
                        spearmanr(
                            ranks[0],
                            ranks[area]
                        ).statistic
                    )

                    rank_summary_rows.append({
                        "dataset": dataset,
                        "aggregation": aggregation,
                        "threshold": threshold,
                        "metric": metric,
                        "min_area": area,
                        "best_arm": ", ".join(best),
                        "baseline_best": ", ".join(
                            baseline_best
                        ),
                        "same_best": best == baseline_best,
                        "same_full_ranking": bool(
                            ranks[area].equals(ranks[0])
                        ),
                        "spearman_vs_zero": rho,
                    })

                    for arm in ARMS:

                        ranking_rows.append({
                            "dataset": dataset,
                            "aggregation": aggregation,
                            "threshold": threshold,
                            "metric": metric,
                            "min_area": area,
                            "arm": arm,
                            "value": table.loc[arm, area],
                            "rank": ranks.loc[arm, area],
                            "rank_change": (
                                ranks.loc[arm, area]
                                - ranks.loc[arm, 0]
                            ),
                        })

ranking = pd.DataFrame(ranking_rows)

rank_summary = pd.DataFrame(rank_summary_rows)

print("PASS ranking records:", len(ranking))

# ============================================================
# 9. Main numerical results
# ============================================================

print("\n" + "=" * 76)
print("PRIMARY RESULTS | IoU >= 0.50 | FULL DATASET")
print("=" * 76)

for aggregation in ["date_macro", "pooled"]:

    print("\nAGGREGATION:", aggregation)

    for metric in [
        "count_mae",
        "count_bias",
        "f1",
        "recall_small",
    ]:

        selected = individual.loc[
            individual.dataset.eq("full")
            & individual.aggregation.eq(aggregation)
            & individual.threshold.eq(0.50)
            & individual.metric.eq(metric)
        ]

        table = selected.pivot(
            index="arm",
            columns="min_area",
            values="mean"
        ).loc[ARMS, AREAS]

        print(f"\n{metric}")
        print(table.round(4).to_string())

# ============================================================
# 10. Main threshold effects
# ============================================================

print("\n" + "=" * 76)
print("AREA 10 MINUS AREA 0 | PAIRED 95% CI")
print("=" * 76)

for aggregation in ["date_macro", "pooled"]:

    for metric in ["count_mae", "f1", "recall_small"]:

        selected = area_ci.loc[
            area_ci.dataset.eq("full")
            & area_ci.aggregation.eq(aggregation)
            & area_ci.threshold.eq(0.50)
            & area_ci.min_area.eq(10)
            & area_ci.metric.eq(metric)
        ].set_index("arm").loc[ARMS]

        print(f"\n{aggregation} | {metric}")

        print(
            selected[[
                "mean_delta",
                "ci_low",
                "ci_high",
                "better_seeds",
                "ci_excludes_zero",
            ]].round(4).to_string()
        )

# ============================================================
# 11. Main model contrasts in chosen direction
# ============================================================

main_pairs = [
    ("raw_msi", "f1"),
    ("raw_rgb_nir", "f1"),
    ("raw_rgb_nir", "raw_msi"),
    ("raw_msi", "no_llr"),
    ("raw_rgb_re", "f1"),
]

main_rows = []

for dataset in ["full", "reduced"]:
    for aggregation in ["date_macro", "pooled"]:
        for threshold in THRESHOLDS:
            for area in AREAS:
                for arm, ref in main_pairs:
                    for metric in [
                        "f1",
                        "recall_small",
                        "count_mae",
                    ]:

                        a = seed_lookup[
                            (
                                dataset, aggregation,
                                threshold, area, arm, metric
                            )
                        ]

                        b = seed_lookup[
                            (
                                dataset, aggregation,
                                threshold, area, ref, metric
                            )
                        ]

                        main_rows.append({
                            "dataset": dataset,
                            "aggregation": aggregation,
                            "threshold": threshold,
                            "min_area": area,
                            "arm": arm,
                            "reference": ref,
                            "metric": metric,
                            **delta_statistics(
                                a - b,
                                metric
                            ),
                        })

main_ci = pd.DataFrame(main_rows)

print("\n" + "=" * 76)
print("MAIN MODEL CONTRASTS | COUNT MAE")
print("Negative delta = lower error")
print("=" * 76)

for aggregation in ["date_macro", "pooled"]:

    selected = main_ci.loc[
        main_ci.dataset.eq("full")
        & main_ci.aggregation.eq(aggregation)
        & main_ci.threshold.eq(0.50)
        & main_ci.metric.eq("count_mae")
    ]

    print("\n", aggregation)

    print(
        selected[[
            "arm",
            "reference",
            "min_area",
            "mean_delta",
            "ci_low",
            "ci_high",
            "better_seeds",
            "ci_excludes_zero",
        ]].round(4).to_string(index=False)
    )

# ============================================================
# 12. Best-arm stability
# ============================================================

print("\n" + "=" * 76)
print("BEST-ARM STABILITY")
print("=" * 76)

for aggregation in ["date_macro", "pooled"]:

    selected = rank_summary.loc[
        rank_summary.dataset.eq("full")
        & rank_summary.aggregation.eq(aggregation)
        & rank_summary.threshold.eq(0.50)
    ]

    table = selected.pivot(
        index="metric",
        columns="min_area",
        values="best_arm"
    )

    print(f"\n{aggregation}")
    print(table.to_string())

# ============================================================
# 13. Four-image exclusion sensitivity
# ============================================================

print("\n[9] FOUR-IMAGE EXCLUSION SENSITIVITY")

pair_keys = [
    "aggregation",
    "threshold",
    "min_area",
    "arm",
    "reference",
    "metric",
]

sensitivity = main_ci.loc[
    main_ci.dataset.eq("full")
].merge(
    main_ci.loc[
        main_ci.dataset.eq("reduced")
    ],
    on=pair_keys,
    suffixes=("_full", "_reduced"),
    validate="one_to_one"
)

sensitivity["same_direction"] = (
    np.sign(sensitivity.mean_delta_full)
    == np.sign(sensitivity.mean_delta_reduced)
)

sensitivity["same_ci_status"] = (
    sensitivity.ci_excludes_zero_full
    == sensitivity.ci_excludes_zero_reduced
)

sensitivity["absolute_delta_change"] = (
    sensitivity.mean_delta_full
    - sensitivity.mean_delta_reduced
).abs()

sensitivity_summary = sensitivity.groupby(
    ["aggregation", "threshold", "metric"]
).agg(
    contrasts=("arm", "size"),
    stable_direction=("same_direction", "sum"),
    stable_ci=("same_ci_status", "sum"),
    max_abs_change=("absolute_delta_change", "max"),
).reset_index()

print(
    sensitivity_summary.round(5).to_string(index=False)
)

# ============================================================
# 14. Date-specific count response
# ============================================================

print("\n[10] COUNT MAE BY DATE")

date_reference = date_df.loc[
    date_df.dataset.eq("full")
    & date_df.threshold.eq(0.50)
].groupby(
    ["arm", "fold", "min_area"]
).count_mae.mean().reset_index()

for fold in sorted(date_reference.fold.unique()):

    table = date_reference.loc[
        date_reference.fold.eq(fold)
    ].pivot(
        index="arm",
        columns="min_area",
        values="count_mae"
    ).loc[ARMS, AREAS]

    table["delta_10_vs_0"] = table[10] - table[0]

    print(f"\n{fold}")
    print(table.round(4).to_string())

# ============================================================
# 15. Export statistical evidence
# ============================================================

print("\n[11] EXPORT STATISTICAL EVIDENCE")

tables = {
    "metrics_by_seed": seed_df,
    "metrics_by_date_seed": date_df,
    "individual_ci": individual,
    "area_vs_zero_ci": area_ci,
    "all_model_pairs_ci": pair_ci,
    "main_model_pairs_ci": main_ci,
    "model_ranking": ranking,
    "ranking_stability": rank_summary,
    "four_image_sensitivity": sensitivity,
    "sensitivity_summary": sensitivity_summary,
    "date_count_summary": date_reference,
    "undefined_date_metrics": undefined_df,
}

outputs = {}

for key, table in tables.items():

    path = OUT / f"E12_06_{key}.csv"

    table.to_csv(path, index=False)

    outputs[key] = {
        "path": str(path),
        "sha256": sha(path),
        "rows": len(table),
    }

    print(
        f"PASS {path.name:48s} | "
        f"{len(table):6d} rows"
    )

try:

    cell_source = (
        get_ipython()
        .history_manager
        .input_hist_raw[-1]
    )

    if (
        "E12.06 | PAIRED BOOTSTRAP AND RANKING STABILITY"
        in cell_source
    ):

        source_path = OUT / "e12_06_statistics.py"

        source_path.write_text(
            cell_source,
            encoding="utf-8"
        )

        outputs["source"] = {
            "path": str(source_path),
            "sha256": sha(source_path),
        }

except Exception as error:

    print("Source capture skipped:", error)

for key, item in outputs.items():

    require(
        sha(item["path"]) == item["sha256"],
        f"Export verification failed: {key}"
    )

final_report = {
    "status": "PASS",
    "experiment": "E12.06",
    "input_report": str(REPORT_PATH),
    "input_report_sha256": sha(REPORT_PATH),
    "protocol_sha256": sha(protocol_path),
    "arms": ARMS,
    "seeds": SEEDS,
    "area_thresholds": AREAS,
    "iou_thresholds": THRESHOLDS,
    "aggregation": ["date_macro", "pooled"],
    "datasets": ["full", "reduced"],
    "primary_images": 156,
    "sensitivity_images": 152,
    "bootstrap_unit": "paired seed",
    "bootstrap_resamples": 3125,
    "confidence_level": 0.95,
    "bootstrap_method": "exhaustive percentile",
    "dates_fixed": True,
    "individual_ci_rows": len(individual),
    "area_contrast_rows": len(area_ci),
    "model_pair_rows": len(pair_ci),
    "ranking_rows": len(ranking),
    "undefined_date_metric_rows": len(undefined_df),
    "excluded_images": sorted(excluded),
    "interpretation": (
        "Confidence intervals describe variation over "
        "five training seeds conditional on the observed "
        "acquisition dates. Comparisons are exploratory "
        "and intervals are not multiplicity-adjusted."
    ),
    "undefined_metric_policy": (
        "Undefined date-level metrics are excluded "
        "from their respective macro averages. "
        "Defined-date counts are reported."
    ),
    "outputs": outputs,
    "elapsed_s": time.perf_counter() - START,
}

final_path = OUT / "E12_06_PASS.json"

final_path.write_text(
    json.dumps(
        final_report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 76)
print("FINAL STATISTICS")
print("=" * 76)

print("Models:", len(ARMS))
print("Seeds:", len(SEEDS))
print("Bootstrap resamples:", len(BOOT))
print("Individual CI:", len(individual))
print("Area contrasts:", len(area_ci))
print("Model paired contrasts:", len(pair_ci))
print("Ranking records:", len(ranking))
print("Undefined date metrics:", len(undefined_df))
print("Output:", OUT)
print("Report:", final_path)
print("SHA-256:", sha(final_path))

print(
    f"Elapsed: {time.perf_counter()-START:.2f} s"
)

print(
    "E12.06 STATISTICS PASS | "
    "4 area thresholds | "
    "21 model pairs | "
    "3125 paired bootstrap resamples"
)