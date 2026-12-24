# ============================================================
# E12.05 | OFFICIAL COMPONENT AREA SENSITIVITY
# ============================================================

from pathlib import Path
from collections import Counter
import importlib.util
import hashlib
import json
import time
import sys

import numpy as np
import pandas as pd

START = time.perf_counter()

WORK = Path("/kaggle/working")
ROOT = WORK / "E12_evaluation"

OUT = ROOT / "area_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)

ZERO_PATH = (
    ROOT / "zero_reproduction/E12_04_PASS.json"
)

EXPECTED_ZERO_SHA = (
    "b8cdf0489dd95f695c656f1027a73e0e1915505093c7a4fddce772494c07aa71"
)

EXPECTED_PROTOCOL_SHA = (
    "5916efc346c338b3c62acc8e6e830d52618a2b34e1e0ab2396fbc9cb044528b3"
)

EXPECTED_AUDIT_SHA = (
    "cecb440ee828fc419f24ae9a03af8c681cd6f906c55a805d1fdc0ac6e2db874d"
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

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module

print("=" * 76)
print("E12.05 | OFFICIAL COMPONENT AREA SENSITIVITY")
print("=" * 76)

# ============================================================
# 1. Evidence verification
# ============================================================

print("\n[1] EVIDENCE VERIFICATION")

require(
    sha(ZERO_PATH) == EXPECTED_ZERO_SHA,
    "E12.04 report checksum mismatch"
)

zero_report = read_json(ZERO_PATH)

require(
    zero_report["status"] == "PASS",
    "E12.04 not passed"
)

require(
    zero_report["metric_mismatches"] == 0,
    "E12.04 contains mismatches"
)

require(
    zero_report["changed_prediction_pixels"] == 0,
    "Threshold zero changed predictions"
)

protocol_path = Path(zero_report["protocol"])
audit_path = Path(zero_report["mask_audit"])

require(
    sha(protocol_path) == EXPECTED_PROTOCOL_SHA,
    "Protocol checksum mismatch"
)

require(
    sha(audit_path) == EXPECTED_AUDIT_SHA,
    "Mask audit checksum mismatch"
)

protocol = read_json(protocol_path)
audit = read_json(audit_path)

for report in [zero_report, audit]:

    for key, item in report["outputs"].items():

        require(
            sha(item["path"]) == item["sha256"],
            f"Output checksum mismatch: {key}"
        )

for path_key, hash_key in [
    ("matcher", "matcher_sha256"),
    ("component_filter", "component_filter_sha256"),
    ("gt_csv", "gt_sha256"),
]:

    require(
        sha(protocol[path_key]) == protocol[hash_key],
        f"Dependency changed: {path_key}"
    )

print("PASS E12.02 protocol")
print("PASS E12.03 mask audit")
print("PASS E12.04 zero-threshold reproduction")

ARMS = protocol["arms"]
AREAS = protocol["area_thresholds_px"]
THRESHOLDS = protocol["iou_thresholds"]

BINS = ["small", "medium", "large"]

require(AREAS == [0, 3, 5, 10], "Unexpected area settings")

require(
    THRESHOLDS == [0.50, 0.25],
    "Unexpected IoU thresholds"
)

require(
    protocol["connectivity"] == 8,
    "Connectivity mismatch"
)

require(
    protocol["ground_truth_filtered"] is False,
    "GT filtering must remain disabled"
)

matcher = load_module(
    "e12_official_matcher",
    protocol["matcher"]
)

component_filter = load_module(
    "e12_locked_filter",
    protocol["component_filter"]
)

print("PASS official matcher")
print("PASS locked component filter")

# ============================================================
# 2. Read verified references
# ============================================================

def load_table(report, key):

    return pd.read_csv(
        report["outputs"][key]["path"]
    )

masks = load_table(audit, "verified_masks")

zero_image = load_table(
    zero_report,
    "zero_per_image"
)

zero_size = load_table(
    zero_report,
    "zero_per_image_size"
)

cache_manifest = load_table(
    zero_report,
    "gt_cache_manifest"
)

gt_csv = pd.read_csv(protocol["gt_csv"])

require(len(masks) == 140, "Expected 140 mask sets")
require(len(zero_image) == 10920, "Invalid zero image rows")
require(len(zero_size) == 32760, "Invalid zero size rows")
require(len(cache_manifest) == 156, "Invalid GT cache")
require(len(gt_csv) == 10029, "Invalid GT support")

gt_lookup = {
    name: {
        int(r.instance_id): int(r.area_px)
        for r in group.itertuples(index=False)
    }
    for name, group in gt_csv.groupby("image_id")
}

# ============================================================
# 3. Load verified GT cache
# ============================================================

print("\n[2] LOADING VERIFIED GT CACHE")

cache = {}

for row in cache_manifest.itertuples(index=False):

    p = Path(row.cache_path)

    require(
        sha(p) == row.cache_sha256,
        f"GT cache checksum mismatch: {row.name}"
    )

    with np.load(p, allow_pickle=False) as z:

        ids = z["ids"]
        valid = z["valid"]

    require(
        ids.shape == (600, 600)
        and valid.shape == (600, 600),
        f"Invalid GT shape: {row.name}"
    )

    require(
        valid.dtype == np.bool_,
        f"Invalid valid-mask dtype: {row.name}"
    )

    require(
        int(valid.sum()) == row.valid_pixels,
        f"Valid pixel mismatch: {row.name}"
    )

    cache[row.name] = {
        "ids": ids,
        "valid": valid,
    }

require(
    set(cache) == set(gt_lookup),
    "GT cache image support mismatch"
)

print("PASS 156 GT images")
print("PASS 10029 GT objects")

# ============================================================
# 4. Zero-threshold lookup for consistency checks
# ============================================================

ZERO_KEYS = [
    "arm", "fold", "seed", "name", "threshold"
]

require(
    not zero_image.duplicated(ZERO_KEYS).any(),
    "Duplicate zero-threshold records"
)

zero_lookup = {
    (
        row.arm,
        row.fold,
        int(row.seed),
        row.name,
        float(row.threshold)
    ): row
    for row in zero_image.itertuples(index=False)
}

# ============================================================
# 5. Evaluation
# ============================================================

print("\n[3] OFFICIAL AREA SENSITIVITY EVALUATION")
print("Area thresholds:", AREAS)
print("IoU thresholds:", THRESHOLDS)
print("Connectivity: 8")
print("Ground truth filtering: disabled")
print("Baseline: E12.04 verified records")
print()

image_rows = []
size_rows = []
filter_rows = []
equivalence_rows = []

ordered = masks.sort_values(
    ["part", "arm"]
).reset_index(drop=True)

def evaluate_size(result, gt_area, pred_area):

    tp = Counter(
        matcher.area_bin(x["gt_area"])
        for x in result["matches"]
    )

    fn = Counter(
        matcher.area_bin(gt_area[g])
        for g in result["fn_ids"]
    )

    fp = Counter(
        matcher.area_bin(pred_area[p])
        for p in result["fp_ids"]
    )

    return tp, fn, fp

for index, row in enumerate(
    ordered.itertuples(index=False), 1
):

    mask_path = Path(row.mask_path)

    require(
        sha(mask_path) == row.mask_sha256,
        f"Mask checksum mismatch: {mask_path.name}"
    )

    with np.load(
        mask_path,
        allow_pickle=False
    ) as archive:

        names = sorted(archive.files)

        require(
            len(names) == int(row.images),
            "NPZ image count mismatch"
        )

        for image_index, name in enumerate(names):

            pred = archive[name]

            ids = cache[name]["ids"]
            valid = cache[name]["valid"]

            weed = pred == 2

            labels, gt_area, pred_area, edges = (
                matcher.object_geometry(
                    ids,
                    weed,
                    valid
                )
            )

            require(
                gt_area == gt_lookup[name],
                f"GT geometry mismatch: {name}"
            )

            original_count = len(pred_area)
            original_pixels = sum(pred_area.values())

            base = {
                "arm": row.arm,
                "part": int(row.part),
                "fold": row.fold,
                "seed": int(row.seed),
                "name": name,
            }

            for threshold in THRESHOLDS:

                key = (
                    row.arm,
                    row.fold,
                    int(row.seed),
                    name,
                    float(threshold)
                )

                reference = zero_lookup[key]

                require(
                    reference.n_gt == len(gt_area)
                    and reference.n_pred == original_count,
                    f"Zero-threshold support mismatch: {key}"
                )

            # Threshold 0 uses verified E12.04 results.

            filter_rows.append({
                **base,
                "min_area": 0,
                "components_before": original_count,
                "components_after": original_count,
                "removed_components": 0,
                "removed_pixels": 0,
                "weed_pixels_before": original_pixels,
                "weed_pixels_after": original_pixels,
            })

            previous_count = original_count
            previous_pixels = original_pixels

            for min_area in AREAS[1:]:

                # Filtering removes whole connected components.
                # The geometry of retained components is unchanged.

                retained = {
                    pid: area
                    for pid, area in pred_area.items()
                    if area >= min_area
                }

                retained_edges = [
                    edge for edge in edges
                    if edge[0] in retained
                ]

                remaining_count = len(retained)
                remaining_pixels = sum(retained.values())

                removed_count = (
                    original_count - remaining_count
                )

                removed_pixels = (
                    original_pixels - remaining_pixels
                )

                require(
                    remaining_count <= previous_count,
                    "Component count increased after filtering"
                )

                require(
                    remaining_pixels <= previous_pixels,
                    "Weed pixel count increased after filtering"
                )

                require(
                    removed_count >= 0
                    and removed_pixels >= 0,
                    "Negative removal count"
                )

                previous_count = remaining_count
                previous_pixels = remaining_pixels

                filter_rows.append({
                    **base,
                    "min_area": min_area,
                    "components_before": original_count,
                    "components_after": remaining_count,
                    "removed_components": removed_count,
                    "removed_pixels": removed_pixels,
                    "weed_pixels_before": original_pixels,
                    "weed_pixels_after": remaining_pixels,
                })

                # Independent direct validation on the first
                # image of every checkpoint at every threshold.

                direct_check = image_index == 0

                if direct_check:

                    filtered, stats = (
                        component_filter.filter_components(
                            weed,
                            valid,
                            min_area
                        )
                    )

                    keep_ids = np.zeros(
                        int(labels.max()) + 1,
                        dtype=bool
                    )

                    if retained:

                        keep_ids[
                            np.array(
                                list(retained),
                                dtype=int
                            )
                        ] = True

                    fast_mask = keep_ids[labels]

                    require(
                        np.array_equal(filtered, fast_mask),
                        f"Filter equivalence failed: {name}"
                    )

                    require(
                        stats["components_after"]
                        == remaining_count,
                        "Component filter count mismatch"
                    )

                    require(
                        stats["removed_pixels"]
                        == removed_pixels,
                        "Removed pixel mismatch"
                    )

                    _, direct_gt, direct_pred, direct_edges = (
                        matcher.object_geometry(
                            ids,
                            filtered,
                            valid
                        )
                    )

                    require(
                        direct_gt == gt_area,
                        "Direct filtering changed GT geometry"
                    )

                for threshold in THRESHOLDS:

                    result = matcher.match_objects(
                        gt_area,
                        retained,
                        retained_edges,
                        threshold
                    )

                    require(
                        result["tp"] + result["fn"]
                        == len(gt_area),
                        "GT object conservation failed"
                    )

                    require(
                        result["tp"] + result["fp"]
                        == remaining_count,
                        "Prediction conservation failed"
                    )

                    require(
                        result["count_error"]
                        == remaining_count - len(gt_area),
                        "Count error mismatch"
                    )

                    tp_bins, fn_bins, fp_bins = (
                        evaluate_size(
                            result,
                            gt_area,
                            retained
                        )
                    )

                    if direct_check:

                        direct_result = matcher.match_objects(
                            direct_gt,
                            direct_pred,
                            direct_edges,
                            threshold
                        )

                        for field in [
                            "tp", "fp", "fn",
                            "n_gt", "n_pred",
                            "count_error"
                        ]:

                            require(
                                result[field]
                                == direct_result[field],
                                f"Direct equivalence failed: "
                                f"{name}, {field}"
                            )

                        require(
                            abs(
                                result["sum_matched_iou"]
                                - direct_result["sum_matched_iou"]
                            ) <= 1e-9,
                            "Direct matched IoU mismatch"
                        )

                        direct_bins = evaluate_size(
                            direct_result,
                            direct_gt,
                            direct_pred
                        )

                        require(
                            direct_bins
                            == (tp_bins, fn_bins, fp_bins),
                            "Size-bin equivalence failed"
                        )

                        equivalence_rows.append({
                            **base,
                            "min_area": min_area,
                            "threshold": threshold,
                            "pixel_match": True,
                            "object_match": True,
                            "size_match": True,
                        })

                    record = {
                        **base,
                        "threshold": threshold,
                        "min_area": min_area,
                    }

                    image_rows.append({
                        **record,
                        "n_gt": int(result["n_gt"]),
                        "n_pred": int(result["n_pred"]),
                        "tp": int(result["tp"]),
                        "fp": int(result["fp"]),
                        "fn": int(result["fn"]),
                        "matched_iou_sum": float(
                            result["sum_matched_iou"]
                        ),
                        "count_error": int(
                            result["count_error"]
                        ),
                        "abs_count_error": abs(
                            int(result["count_error"])
                        ),
                    })

                    for size_bin in BINS:

                        size_rows.append({
                            **record,
                            "size_bin": size_bin,
                            "tp": int(tp_bins[size_bin]),
                            "fn": int(fn_bins[size_bin]),
                            "fp": int(fp_bins[size_bin]),
                        })

    if index % 7 == 0:

        elapsed = time.perf_counter() - START

        print(
            f"[{index:03d}/140] "
            f"part {row.part:02d} | "
            f"{row.fold} | "
            f"seed {row.seed} | "
            f"{len(image_rows):5d} new rows | "
            f"{elapsed:.1f} s",
            flush=True
        )

# ============================================================
# 6. Merge baseline and filtered results
# ============================================================

print("\n[4] MERGING ALL FOUR AREA THRESHOLDS")

image_df = pd.concat(
    [
        zero_image,
        pd.DataFrame(image_rows)
    ],
    ignore_index=True
)

size_df = pd.concat(
    [
        zero_size,
        pd.DataFrame(size_rows)
    ],
    ignore_index=True
)

filter_df = pd.DataFrame(filter_rows)
equivalence_df = pd.DataFrame(equivalence_rows)

require(
    len(image_df) == 43680,
    f"Expected 43680 rows, got {len(image_df)}"
)

require(
    len(size_df) == 131040,
    f"Expected 131040 rows, got {len(size_df)}"
)

require(
    len(filter_df) == 21840,
    "Expected 21840 filter records"
)

require(
    len(equivalence_df) == 840,
    "Expected 840 direct object equivalence checks"
)

IMAGE_KEYS = [
    "arm", "fold", "seed", "name",
    "min_area", "threshold"
]

SIZE_KEYS = IMAGE_KEYS + ["size_bin"]

FILTER_KEYS = [
    "arm", "fold", "seed", "name", "min_area"
]

require(
    not image_df.duplicated(IMAGE_KEYS).any(),
    "Duplicate image records"
)

require(
    not size_df.duplicated(SIZE_KEYS).any(),
    "Duplicate size records"
)

require(
    not filter_df.duplicated(FILTER_KEYS).any(),
    "Duplicate filter records"
)

print("PASS 43680 image-IoU evaluations")
print("PASS 131040 size-bin records")
print("PASS 21840 filter records")
print("PASS 840 direct equivalence checks")

# ============================================================
# 7. GT conservation and consistency
# ============================================================

print("\n[5] GT AND COUNT CONSERVATION")

GROUP = [
    "arm", "seed", "min_area", "threshold"
]

gt_support = image_df.groupby(GROUP).agg(
    images=("name", "size"),
    gt_objects=("n_gt", "sum"),
).reset_index()

require(len(gt_support) == 280, "Group coverage mismatch")

require(
    gt_support.images.eq(156).all(),
    "Incomplete image support"
)

require(
    gt_support.gt_objects.eq(10029).all(),
    "GT support changed"
)

require(
    (image_df.tp + image_df.fn)
    .eq(image_df.n_gt).all(),
    "GT conservation mismatch"
)

require(
    (image_df.tp + image_df.fp)
    .eq(image_df.n_pred).all(),
    "Prediction conservation mismatch"
)

require(
    image_df.groupby(FILTER_KEYS).n_pred
    .nunique().eq(1).all(),
    "Count must be independent of IoU"
)

size_support = size_df.groupby(
    GROUP + ["size_bin"]
)[["tp", "fn"]].sum().reset_index()

size_support["n_gt"] = (
    size_support.tp + size_support.fn
)

for size_bin, expected in {
    "small": 3430,
    "medium": 3228,
    "large": 3371,
}.items():

    subset = size_support.loc[
        size_support.size_bin.eq(size_bin)
    ]

    require(
        len(subset) == 280
        and subset.n_gt.eq(expected).all(),
        f"GT size support changed: {size_bin}"
    )

print("PASS 10029 GT objects per arm-seed-area-IoU")
print("PASS small=3430 | medium=3228 | large=3371")
print("PASS predicted counts independent of IoU")

# ============================================================
# 8. Four-image exclusion flags
# ============================================================

excluded = set(audit["excluded_images"])

for table in [image_df, size_df, filter_df]:

    table["excluded_in_sensitivity"] = (
        table.name.isin(excluded)
    )

reduced = image_df.loc[
    ~image_df.excluded_in_sensitivity
].copy()

reduced_support = reduced.groupby(GROUP).agg(
    images=("name", "size"),
    gt_objects=("n_gt", "sum"),
)

require(
    reduced_support.images.eq(152).all(),
    "Reduced image support mismatch"
)

require(
    reduced_support.gt_objects.eq(9695).all(),
    "Reduced GT support mismatch"
)

print("PASS common four-image exclusion")
print("PASS 152 images and 9695 GT per reduced group")

# ============================================================
# 9. Preliminary pooled metrics
# ============================================================

print("\n" + "=" * 76)
print("[6] POOLED OBJECT METRICS")
print("=" * 76)

pooled = image_df.groupby(GROUP).agg(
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

pooled["precision"] = (
    100 * pooled.tp / (pooled.tp + pooled.fp)
)

pooled["recall"] = (
    100 * pooled.tp / (pooled.tp + pooled.fn)
)

pooled["f1"] = (
    200 * pooled.tp
    / (2 * pooled.tp + pooled.fp + pooled.fn)
)

pooled["mean_matched_iou"] = (
    100 * pooled.matched_iou_sum
    / pooled.tp.replace(0, np.nan)
)

pooled["mean_iou_all_gt"] = (
    100 * pooled.matched_iou_sum / pooled.n_gt
)

for size_bin in BINS:

    subset = size_support.loc[
        size_support.size_bin.eq(size_bin)
    ].copy()

    metric = f"recall_{size_bin}"

    subset[metric] = (
        100 * subset.tp / subset.n_gt
    )

    pooled = pooled.merge(
        subset[GROUP + [metric]],
        on=GROUP,
        validate="one_to_one"
    )

metrics = [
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

pooled_summary = pooled.groupby(
    ["arm", "min_area", "threshold"]
)[metrics].mean().reset_index()

for threshold in THRESHOLDS:

    print(f"\nIoU >= {threshold:.2f}")

    selected = pooled_summary.loc[
        pooled_summary.threshold.eq(threshold)
    ]

    for metric in [
        "f1",
        "recall_small",
        "precision",
        "recall",
    ]:

        print(f"\n{metric} (%)")

        table = selected.pivot(
            index="arm",
            columns="min_area",
            values=metric
        ).loc[ARMS, AREAS]

        print(table.round(4).to_string())

# ============================================================
# 10. Count error
# ============================================================

print("\n" + "=" * 76)
print("[7] COUNT ERROR | PLANTS PER IMAGE")
print("=" * 76)

primary = pooled_summary.loc[
    pooled_summary.threshold.eq(0.50)
].copy()

for metric in ["count_mae", "count_bias"]:

    table = primary.pivot(
        index="arm",
        columns="min_area",
        values=metric
    ).loc[ARMS, AREAS]

    print(f"\n{metric}")
    print(table.round(4).to_string())

# ============================================================
# 11. Removed component statistics
# ============================================================

print("\n" + "=" * 76)
print("[8] REMOVED COMPONENTS AND PIXELS")
print("=" * 76)

removal = filter_df.groupby(
    ["arm", "min_area"]
).agg(
    mean_removed_components=(
        "removed_components", "mean"
    ),
    mean_removed_pixels=(
        "removed_pixels", "mean"
    ),
    total_removed_components=(
        "removed_components", "sum"
    ),
    total_removed_pixels=(
        "removed_pixels", "sum"
    ),
    components_before=(
        "components_before", "sum"
    ),
    weed_pixels_before=(
        "weed_pixels_before", "sum"
    ),
).reset_index()

removal["removed_component_pct"] = (
    100 * removal.total_removed_components
    / removal.components_before.replace(0, np.nan)
)

removal["removed_weed_pixel_pct"] = (
    100 * removal.total_removed_pixels
    / removal.weed_pixels_before.replace(0, np.nan)
)

for metric in [
    "mean_removed_components",
    "removed_component_pct",
    "removed_weed_pixel_pct",
]:

    table = removal.pivot(
        index="arm",
        columns="min_area",
        values=metric
    ).loc[ARMS, AREAS]

    print(f"\n{metric}")
    print(table.round(5).to_string())

# ============================================================
# 12. Date-specific count error
# ============================================================

print("\n" + "=" * 76)
print("[9] COUNT MAE BY ACQUISITION DATE")
print("=" * 76)

date_count = image_df.loc[
    image_df.threshold.eq(0.50)
].groupby(
    ["arm", "fold", "seed", "min_area"]
).agg(
    count_mae=("abs_count_error", "mean"),
    count_bias=("count_error", "mean"),
).reset_index()

date_summary = date_count.groupby(
    ["arm", "fold", "min_area"]
)[["count_mae", "count_bias"]].mean().reset_index()

for fold in sorted(date_summary.fold.unique()):

    table = date_summary.loc[
        date_summary.fold.eq(fold)
    ].pivot(
        index="arm",
        columns="min_area",
        values="count_mae"
    ).loc[ARMS, AREAS]

    print(f"\n{fold}")
    print(table.round(4).to_string())

# ============================================================
# 13. Preliminary changes from threshold zero
# ============================================================

print("\n" + "=" * 76)
print("[10] CHANGE FROM ZERO THRESHOLD")
print("=" * 76)

delta_rows = []

for arm in ARMS:

    g = primary.loc[
        primary.arm.eq(arm)
    ].set_index("min_area")

    reference = g.loc[0]

    for area in [3, 5, 10]:

        current = g.loc[area]

        delta_rows.append({
            "arm": arm,
            "min_area": area,
            "delta_f1_pp": (
                current.f1 - reference.f1
            ),
            "delta_recall_small_pp": (
                current.recall_small
                - reference.recall_small
            ),
            "delta_precision_pp": (
                current.precision
                - reference.precision
            ),
            "delta_recall_pp": (
                current.recall
                - reference.recall
            ),
            "delta_count_mae": (
                current.count_mae
                - reference.count_mae
            ),
            "delta_count_bias": (
                current.count_bias
                - reference.count_bias
            ),
        })

deltas = pd.DataFrame(delta_rows)

print(deltas.round(5).to_string(index=False))

# ============================================================
# 14. Export
# ============================================================

print("\n[11] EXPORT EVIDENCE")

tables = {
    "per_image": image_df,
    "per_image_size": size_df,
    "filter_statistics": filter_df,
    "direct_equivalence": equivalence_df,
    "gt_support": gt_support,
    "pooled_by_seed": pooled,
    "pooled_summary": pooled_summary,
    "removal_summary": removal,
    "count_by_date_seed": date_count,
    "count_by_date": date_summary,
    "delta_from_zero": deltas,
}

outputs = {}

for key, table in tables.items():

    path = OUT / f"E12_05_{key}.csv"

    table.to_csv(path, index=False)

    outputs[key] = {
        "path": str(path),
        "sha256": sha(path),
        "rows": len(table),
    }

    print(
        f"PASS {path.name:43s} | "
        f"{len(table):7d} rows"
    )

# Save notebook source if available.

try:

    cell_source = (
        get_ipython()
        .history_manager
        .input_hist_raw[-1]
    )

    if (
        "E12.05 | OFFICIAL COMPONENT AREA SENSITIVITY"
        in cell_source
    ):

        source_path = OUT / "e12_05_area_sensitivity.py"

        source_path.write_text(
            cell_source,
            encoding="utf-8"
        )

        outputs["source"] = {
            "path": str(source_path),
            "sha256": sha(source_path),
        }

except Exception as error:

    print("Notebook source capture skipped:", error)

# Verify saved files.

for key, item in outputs.items():

    require(
        sha(item["path"]) == item["sha256"],
        f"Export SHA mismatch: {key}"
    )

report = {
    "status": "PASS",
    "experiment": "E12.05",
    "protocol": str(protocol_path),
    "protocol_sha256": sha(protocol_path),
    "zero_report": str(ZERO_PATH),
    "zero_report_sha256": sha(ZERO_PATH),
    "mask_audit": str(audit_path),
    "mask_audit_sha256": sha(audit_path),
    "arms": ARMS,
    "area_thresholds_px": AREAS,
    "iou_thresholds": THRESHOLDS,
    "connectivity": 8,
    "ground_truth_filtered": False,
    "checkpoint_sets": 140,
    "unique_images": 156,
    "gt_objects": 10029,
    "base_image_evaluations": 5460,
    "area_evaluations": len(filter_df),
    "image_iou_evaluations": len(image_df),
    "size_bin_records": len(size_df),
    "direct_equivalence_checks": len(equivalence_df),
    "zero_threshold_source": "E12.04",
    "historical_discrepancies": 4,
    "excluded_images": sorted(excluded),
    "reduced_images": 152,
    "reduced_gt": 9695,
    "outputs": outputs,
    "elapsed_s": time.perf_counter() - START,
}

report_path = OUT / "E12_05_PASS.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 76)
print("FINAL E12.05 STATUS")
print("=" * 76)

print("Models:", len(ARMS))
print("Area thresholds:", AREAS)
print("IoU thresholds:", THRESHOLDS)
print("Checkpoint sets: 140")
print("Base image evaluations: 5460")
print("Area evaluations:", len(filter_df))
print("Image-IoU evaluations:", len(image_df))
print("Size-bin records:", len(size_df))
print("Direct equivalence checks:", len(equivalence_df))
print("Ground truth unchanged: True")
print("Output:", OUT)
print("Report:", report_path)
print("SHA-256:", sha(report_path))

print(
    f"Elapsed: {(time.perf_counter()-START)/60:.2f} min"
)

print(
    "E12.05 SENSITIVITY PASS | "
    "7 arms | 4 area thresholds | "
    "43680 image-IoU evaluations"
)