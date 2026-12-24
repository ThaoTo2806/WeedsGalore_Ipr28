# ============================================================
# E12.02 | PROTOCOL LOCK AND COMPONENT FILTER VALIDATION
# ============================================================

from pathlib import Path
import hashlib
import json
import time
import inspect
import importlib.util
import sys
import ast

import numpy as np
import pandas as pd
import scipy

from scipy import ndimage

START = time.perf_counter()

WORK = Path("/kaggle/working")

OUT = WORK / "e12_checks/E12_02_protocol"
OUT.mkdir(parents=True, exist_ok=True)

INVENTORY_PATH = (
    WORK / "e12_checks/E12_01_inventory"
    / "E12_01_inventory.json"
)

EXPECTED_INVENTORY_SHA = (
    "af644b1f827716aa433b9dcdd49303c421144d3f21d41008946eb21e92a448ad"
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

AREA_THRESHOLDS = [0, 3, 5, 10]
IOU_THRESHOLDS = [0.50, 0.25]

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
print("E12.02 | PROTOCOL LOCK AND COMPONENT FILTER VALIDATION")
print("=" * 76)

# ============================================================
# 1. Verify E12.01 evidence
# ============================================================

print("\n[1] INVENTORY VERIFICATION")

require(
    sha(INVENTORY_PATH) == EXPECTED_INVENTORY_SHA,
    "E12.01 inventory SHA mismatch"
)

inventory = read_json(INVENTORY_PATH)

require(
    inventory["status"] == "INVENTORY_COMPLETE",
    "E12.01 incomplete"
)

require(
    inventory["checkpoint_records"] == 140,
    "Expected 140 checkpoints"
)

require(
    inventory["gt_objects"] == 10029,
    "Expected 10029 GT objects"
)

for path_key, hash_key in [
    ("checkpoint_manifest", "checkpoint_manifest_sha256"),
    ("gt_csv", "gt_sha256"),
    ("matcher", "matcher_sha256"),
    ("e9_evaluation_script", "e9_evaluation_script_sha256"),
    ("e9_mask_manifest", "e9_mask_manifest_sha256"),
    ("physical_candidates", "physical_candidates_sha256"),
]:

    path = Path(inventory[path_key])

    require(path.is_file(), f"Missing: {path}")

    require(
        sha(path) == inventory[hash_key],
        f"SHA mismatch: {path}"
    )

    print("PASS", path.name)

for item in inventory["reference_reports"]:

    require(
        sha(item["path"]) == item["sha256"],
        f"Reference changed: {item['path']}"
    )

print("PASS E9 and E10 reference reports")

# ============================================================
# 2. Official E7 matcher
# ============================================================

print("\n[2] OFFICIAL E7 MATCHER")

matcher_path = Path(inventory["matcher"])

spec = importlib.util.spec_from_file_location(
    "e12_official_matcher",
    matcher_path
)

matcher = importlib.util.module_from_spec(spec)

sys.modules["e12_official_matcher"] = matcher

spec.loader.exec_module(matcher)

for name in [
    "object_geometry",
    "match_objects",
    "area_bin"
]:

    require(
        hasattr(matcher, name),
        f"Missing matcher function: {name}"
    )

    print(
        name,
        inspect.signature(getattr(matcher, name))
    )

print("\nOFFICIAL AREA BIN FUNCTION")
print(inspect.getsource(matcher.area_bin))

print("\nOFFICIAL OBJECT GEOMETRY")
print(inspect.getsource(matcher.object_geometry))

print("\nOFFICIAL MATCHING FUNCTION")
print(inspect.getsource(matcher.match_objects))

e9_report_path = next(
    Path(item["path"])
    for item in inventory["reference_reports"]
    if Path(item["path"]).name == "E9_06b_PASS.json"
)

e9_report = read_json(e9_report_path)

require(
    e9_report["status"] == "OBJECT_EVALUATION_PASS",
    "E9.06b did not pass"
)

require(
    e9_report["matcher_sha256"] == sha(matcher_path),
    "Matcher differs from E9.06b"
)


# E12.02b: verify exact historical E9 evidence.

require(
    e9_report["replay_status"]
    == "AUDITED_WITH_DISCREPANCIES",
    "Unexpected historical replay status"
)

require(
    int(e9_report["replay_cm_discrepancies"]) == 4,
    "Unexpected replay discrepancy count"
)

require(
    int(e9_report["checkpoint_sets"]) == 60,
    "Expected 60 E9 checkpoint sets"
)

require(
    int(e9_report["unique_images"]) == 156,
    "Expected 156 unique images"
)

require(
    int(e9_report["image_evaluations"]) == 2340,
    "Expected 2340 E9 evaluations"
)

require(
    int(e9_report["gt_objects_per_arm_seed"]) == 10029,
    "Unexpected GT support"
)

require(
    int(e9_report["min_area"]) == 0,
    "E9 baseline minimum area must be zero"
)

require(
    e9_report["manifest_sha256"]
    == inventory["e9_mask_manifest_sha256"],
    "Audited mask manifest mismatch"
)

require(
    e9_report["gt_size_bins"] == {
        "small": 3430,
        "medium": 3228,
        "large": 3371,
    },
    "Unexpected GT size distribution"
)

require(
    len(e9_report["outputs"]) == 4,
    "Expected four E9 output files"
)

for filename, expected_hash in e9_report["outputs"].items():

    source_file = e9_report_path.parent / filename

    require(
        source_file.is_file(),
        f"Missing E9 result: {filename}"
    )

    require(
        sha(source_file) == expected_hash,
        f"E9 output checksum mismatch: {filename}"
    )

    print("PASS E9 output:", filename)

for item in inventory["reference_reports"]:

    reference_path = Path(item["path"])

    if reference_path.name != "E9_06b_PASS.json":

        reference = read_json(reference_path)

        require(
            reference["status"] == "PASS",
            f"Unexpected status: {reference_path.name}"
        )

print("PASS all four additional reference reports")
print("PASS historical replay discrepancies retained")
print("PASS E9 object evaluation integrity")


print("\nE9 minimum area:", e9_report.get("min_area"))
print("E9 connectivity:", e9_report.get("connectivity"))
print("E9 thresholds:", e9_report.get("thresholds"))

require(
    int(e9_report["connectivity"]) == 8,
    "Expected 8-connected components"
)

require(
    int(e9_report["min_area"]) in [0, 1],
    "E9 baseline applies a different component filter"
)

require(
    sorted(map(float, e9_report["thresholds"]))
    == sorted(IOU_THRESHOLDS),
    "E9 IoU thresholds mismatch"
)

print("PASS official matcher and baseline settings")

# ============================================================
# 3. Ground-truth size distribution
# ============================================================

print("\n" + "=" * 76)
print("[3] GROUND-TRUTH SIZE DISTRIBUTION")
print("=" * 76)

gt_path = Path(inventory["gt_csv"])

gt = pd.read_csv(gt_path)

require(len(gt) == 10029, "GT object count mismatch")

require(
    gt.image_id.nunique() == 156,
    "Expected 156 GT images"
)

require(
    gt.area_px.gt(0).all(),
    "Invalid GT area"
)

require(
    not gt.duplicated(
        ["image_id", "instance_id"]
    ).any(),
    "Duplicate GT instance"
)

area = gt.area_px.to_numpy(dtype=np.int64)

print("GT objects:", len(gt))
print("Images:", gt.image_id.nunique())
print("Minimum area:", int(area.min()))
print("Maximum area:", int(area.max()))
print("Mean area:", round(float(area.mean()), 4))
print("Median area:", float(np.median(area)))

quantile_rows = []

for q in [
    0.01,
    0.05,
    0.10,
    0.25,
    1/3,
    0.50,
    2/3,
    0.75,
    0.90,
    0.95,
    0.99,
]:

    quantile_rows.append({
        "quantile": q,
        "percentile": q * 100,
        "linear": float(
            np.quantile(area, q, method="linear")
        ),
        "lower": float(
            np.quantile(area, q, method="lower")
        ),
        "higher": float(
            np.quantile(area, q, method="higher")
        ),
        "nearest": float(
            np.quantile(area, q, method="nearest")
        ),
    })

quantiles = pd.DataFrame(quantile_rows)

print("\nEMPIRICAL QUANTILES")

print(
    quantiles.round(4).to_string(index=False)
)

print("\nEXACT SIZE THRESHOLD SUPPORT")

support_rows = []

for threshold in [3, 5, 10, 45, 147]:

    support_rows.append({
        "threshold_px": threshold,
        "below": int((area < threshold).sum()),
        "equal": int((area == threshold).sum()),
        "at_or_below": int((area <= threshold).sum()),
        "above": int((area > threshold).sum()),
        "below_pct": 100 * float(
            (area < threshold).mean()
        ),
        "at_or_below_pct": 100 * float(
            (area <= threshold).mean()
        ),
    })

support = pd.DataFrame(support_rows)

print(support.round(4).to_string(index=False))

# Verify E7 size assignments exactly.

computed_bins = np.array([
    str(matcher.area_bin(int(value)))
    for value in area
])

stored_bins = gt.size_bin.astype(str).to_numpy()

require(
    np.array_equal(computed_bins, stored_bins),
    "GT size bins differ from the official matcher"
)

bin_order = ["small", "medium", "large"]

bin_summary = gt.groupby(
    "size_bin"
).agg(
    objects=("area_px", "size"),
    minimum_area=("area_px", "min"),
    maximum_area=("area_px", "max"),
    median_area=("area_px", "median"),
).reindex(bin_order)

bin_summary["share_pct"] = (
    100 * bin_summary.objects / len(gt)
)

print("\nOFFICIAL E7 SIZE BINS")
print(bin_summary.round(4).to_string())

require(
    bin_summary.objects.astype(int).tolist()
    == [3430, 3228, 3371],
    "Unexpected official size-bin counts"
)

print("\nBOUNDARY CHECKS")

for value in [1, 3, 5, 10, 44, 45, 46, 146, 147, 148]:

    print(
        f"Area {value:3d} px -> "
        f"{matcher.area_bin(value)}"
    )

print("\nPASS all GT size assignments reproduced")

# ============================================================
# 4. Create reusable component filter
# ============================================================

print("\n[4] COMPONENT FILTER IMPLEMENTATION")

filter_path = OUT / "e12_component_filter.py"

filter_path.write_text(r"""
import numpy as np
from scipy import ndimage

CONNECTIVITY = 8

STRUCTURE = np.ones(
    (3, 3),
    dtype=bool
)

AREA_THRESHOLDS = (0, 3, 5, 10)


def component_geometry(predicted_weed, valid):

    pred = np.asarray(predicted_weed, dtype=bool)
    valid = np.asarray(valid, dtype=bool)

    if pred.ndim != 2 or valid.shape != pred.shape:
        raise ValueError("Invalid prediction or valid mask")

    labels, n_components = ndimage.label(
        pred & valid,
        structure=STRUCTURE
    )

    areas = np.bincount(
        labels.ravel(),
        minlength=n_components + 1
    )

    return labels, areas


def filter_components(predicted_weed, valid, min_area):

    if min_area not in AREA_THRESHOLDS:
        raise ValueError("Unsupported area threshold")

    labels, areas = component_geometry(
        predicted_weed,
        valid
    )

    keep = areas >= min_area
    keep[0] = False

    filtered = keep[labels]

    n_before = int(len(areas) - 1)
    n_after = int(keep.sum())

    removed_components = n_before - n_after

    removed_pixels = int(
        areas[1:][~keep[1:]].sum()
    )

    stats = {
        "min_area": int(min_area),
        "components_before": n_before,
        "components_after": n_after,
        "removed_components": removed_components,
        "removed_pixels": removed_pixels,
        "weed_pixels_before": int(areas[1:].sum()),
        "weed_pixels_after": int(filtered.sum()),
    }

    return filtered, stats
""", encoding="utf-8")

spec = importlib.util.spec_from_file_location(
    "e12_component_filter",
    filter_path
)

component_filter = importlib.util.module_from_spec(spec)

sys.modules["e12_component_filter"] = component_filter

spec.loader.exec_module(component_filter)

print("Filter:", filter_path)
print("SHA-256:", sha(filter_path))

# ============================================================
# 5. Synthetic component tests
# ============================================================

print("\n" + "=" * 76)
print("[5] SYNTHETIC COMPONENT TESTS")
print("=" * 76)

test_rows = []

# Components with exact areas.
component_sizes = [1, 2, 3, 4, 5, 9, 10, 11]

pred = np.zeros((40, 40), dtype=bool)
valid = np.ones_like(pred, dtype=bool)

for i, size in enumerate(component_sizes):

    row = 2 + 4 * i

    pred[row, 2:2 + size] = True

original = pred.copy()

previous_mask = None

for threshold in AREA_THRESHOLDS:

    filtered, stats = component_filter.filter_components(
        pred,
        valid,
        threshold
    )

    expected_sizes = [
        size for size in component_sizes
        if size >= threshold
    ]

    require(
        stats["components_before"] == 8,
        "Synthetic component count mismatch"
    )

    require(
        stats["components_after"] == len(expected_sizes),
        f"Component count mismatch at {threshold}"
    )

    require(
        filtered.sum() == sum(expected_sizes),
        f"Filtered pixel count mismatch at {threshold}"
    )

    require(
        stats["removed_pixels"]
        == sum(component_sizes) - sum(expected_sizes),
        f"Removed pixel mismatch at {threshold}"
    )

    if threshold == 0:

        require(
            np.array_equal(filtered, original),
            "Threshold 0 must preserve valid predictions"
        )

    if previous_mask is not None:

        require(
            not np.any(filtered & ~previous_mask),
            "Filtering is not nested"
        )

    require(
        np.array_equal(pred, original),
        "Input mask was modified"
    )

    # Filtering twice must return the same result.

    filtered_again, _ = component_filter.filter_components(
        filtered,
        valid,
        threshold
    )

    require(
        np.array_equal(filtered, filtered_again),
        "Filter is not idempotent"
    )

    previous_mask = filtered.copy()

    test_rows.append(stats)

    print(
        f"PASS min_area={threshold:2d} | "
        f"kept={stats['components_after']} | "
        f"removed={stats['removed_components']} | "
        f"kept pixels={stats['weed_pixels_after']}"
    )

# ============================================================
# 6. Connectivity test
# ============================================================

diagonal = np.zeros((10, 10), dtype=bool)

diagonal[2, 2] = True
diagonal[3, 3] = True
diagonal[4, 4] = True

valid_diag = np.ones_like(diagonal)

filtered, stats = component_filter.filter_components(
    diagonal,
    valid_diag,
    3
)

require(
    stats["components_before"] == 1
    and stats["components_after"] == 1
    and filtered.sum() == 3,
    "8-connectivity test failed"
)

print("PASS diagonal pixels form one 8-connected component")

# ============================================================
# 7. Valid-mask boundary test
# ============================================================

boundary_pred = np.zeros((10, 10), dtype=bool)
boundary_valid = np.ones_like(boundary_pred)

boundary_pred[4, 1:6] = True
boundary_valid[4, 3] = False

filtered, stats = component_filter.filter_components(
    boundary_pred,
    boundary_valid,
    3
)

require(
    stats["components_before"] == 2,
    "Valid-mask component splitting failed"
)

require(
    stats["components_after"] == 0,
    "Invalid-region handling failed"
)

require(
    not filtered.any(),
    "Invalid-region pixels retained"
)

print("PASS valid-mask boundary handling")

# ============================================================
# 8. Empty prediction test
# ============================================================

empty = np.zeros((20, 20), dtype=bool)

for threshold in AREA_THRESHOLDS:

    filtered, stats = component_filter.filter_components(
        empty,
        np.ones_like(empty),
        threshold
    )

    require(
        not filtered.any()
        and stats["components_after"] == 0,
        "Empty prediction handling failed"
    )

print("PASS empty prediction")

# ============================================================
# 9. Exact area boundary test
# ============================================================

for threshold in [3, 5, 10]:

    boundary = np.zeros((30, 30), dtype=bool)

    boundary[2, 1:1 + threshold - 1] = True
    boundary[8, 1:1 + threshold] = True
    boundary[14, 1:1 + threshold + 1] = True

    filtered, stats = component_filter.filter_components(
        boundary,
        np.ones_like(boundary),
        threshold
    )

    require(
        stats["components_after"] == 2,
        f"Exact threshold retention failed at {threshold}"
    )

    require(
        filtered[8].sum() == threshold,
        "Component equal to threshold was removed"
    )

    require(
        filtered[2].sum() == 0,
        "Sub-threshold component was retained"
    )

    print(
        f"PASS area={threshold} retained | "
        f"area={threshold-1} removed"
    )

# ============================================================
# 10. Inspect E9 integration code
# ============================================================

print("\n" + "=" * 76)
print("[6] E9 INTEGRATION REFERENCES")
print("=" * 76)

e9_script = Path(inventory["e9_evaluation_script"])

source = e9_script.read_text(
    encoding="utf-8"
)

lines = source.splitlines()

# Print relevant code needed for the next evaluation stage.

for lo, hi in [
    (130, 205),
    (270, 365),
    (365, 425),
]:

    print(f"\nSOURCE LINES {lo}-{hi}")

    for i in range(lo - 1, min(hi, len(lines))):

        print(f"{i+1:4d} | {lines[i]}")

# ============================================================
# 11. Manifest reference schemas
# ============================================================

print("\n[7] MASK MANIFEST REFERENCES")

manifest_info = {}

for label, key in [
    ("E7", "e7_mask_manifest"),
    ("E9", "e9_mask_manifest"),
]:

    path = Path(inventory[key])

    table = pd.read_csv(path)

    print(f"\n{label} | {len(table)} rows")
    print("Path:", path)
    print("Columns:", table.columns.tolist())

    print(
        table.head(1).to_string(index=False)
    )

    manifest_info[label] = {
        "path": str(path),
        "sha256": sha(path),
        "rows": len(table),
        "columns": table.columns.tolist(),
    }

require(
    manifest_info["E7"]["rows"] == 80,
    "Expected 80 E7 E1 mask records"
)

require(
    manifest_info["E9"]["rows"] == 60,
    "Expected 60 E9 mask records"
)

print("\nPASS 80 E7 + 60 E9 manifest records")

# ============================================================
# 12. Save evidence
# ============================================================

tables = {
    "gt_quantiles": quantiles,
    "gt_threshold_support": support,
    "gt_size_bins": bin_summary.reset_index(),
    "synthetic_tests": pd.DataFrame(test_rows),
}

outputs = {}

for name, table in tables.items():

    path = OUT / f"E12_02_{name}.csv"

    table.to_csv(path, index=False)

    outputs[name] = {
        "path": str(path),
        "sha256": sha(path),
        "rows": len(table),
    }

# ============================================================
# 13. Lock E12 protocol
# ============================================================

protocol = {
    "status": "LOCKED",
    "experiment": "E12.02",
    "purpose": (
        "Prediction component area sensitivity analysis"
    ),
    "inventory": str(INVENTORY_PATH),
    "inventory_sha256": sha(INVENTORY_PATH),
    "arms": ARMS,
    "seeds": [0, 1, 2, 3, 4],
    "folds": [
        "lodo_2023-05-25",
        "lodo_2023-05-30",
        "lodo_2023-06-06",
        "lodo_2023-06-15",
    ],
    "area_thresholds_px": AREA_THRESHOLDS,
    "area_rule": "retain predicted area >= threshold",
    "primary_area_threshold_px": 0,
    "iou_thresholds": IOU_THRESHOLDS,
    "primary_iou_threshold": 0.50,
    "secondary_iou_threshold": 0.25,
    "connectivity": 8,
    "weed_class": 2,
    "filter_scope": "predicted weed components only",
    "filter_after_valid_mask": True,
    "ground_truth_filtered": False,
    "ground_truth_size_bins_changed": False,
    "gt_csv": str(gt_path),
    "gt_sha256": sha(gt_path),
    "gt_objects": len(gt),
    "gt_images": int(gt.image_id.nunique()),
    "gt_size_bins": {
        k: int(v)
        for k, v in gt.size_bin.value_counts().items()
    },
    "empirical_tertiles_px": [
        float(np.quantile(area, 1/3)),
        float(np.quantile(area, 2/3)),
    ],
    "matcher": str(matcher_path),
    "matcher_sha256": sha(matcher_path),
    "component_filter": str(filter_path),
    "component_filter_sha256": sha(filter_path),
    "checkpoint_manifest": inventory["checkpoint_manifest"],
    "checkpoint_manifest_sha256": (
        inventory["checkpoint_manifest_sha256"]
    ),
    "mask_manifests": manifest_info,
    "e9_evaluation_script": str(e9_script),
    "e9_evaluation_script_sha256": sha(e9_script),
    "reference_reports": inventory["reference_reports"],
    "reference_min_area": int(e9_report["min_area"]),

    "e9_object_status": e9_report["status"],
    "e9_replay_status": e9_report["replay_status"],
    "e9_replay_discrepancies": int(
        e9_report["replay_cm_discrepancies"]
    ),
    "e9_output_hashes_verified": True,
    "protocol_source_sha256": sha(__file__),

    "expected_checkpoint_sets": 140,
    "expected_image_evaluations": 5460,
    "expected_area_evaluations": 21840,
    "expected_area_iou_evaluations": 43680,
    "aggregation": ["date_macro", "pooled"],
    "statistical_unit": "paired seed",
    "bootstrap": {
        "method": "exhaustive percentile",
        "resamples": 3125,
        "confidence_level": 0.95,
        "dates": "fixed observed dates",
    },
    "metrics": [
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
        "removed_components",
        "removed_pixels",
    ],
    "discrepancy_policy": (
        "Retain documented E9 replay discrepancies and "
        "repeat sensitivity analysis excluding the four "
        "affected image IDs across every arm and seed."
    ),
    "threshold_selection_policy": (
        "Thresholds are sensitivity settings, "
        "not test-set hyperparameter optimization."
    ),
    "numpy_version": np.__version__,
    "scipy_version": scipy.__version__,
    "outputs": outputs,
}

protocol_path = OUT / "E12_02_protocol.json"

protocol_path.write_text(
    json.dumps(protocol, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

checksum_path = OUT / "E12_02_protocol.sha256"

checksum_path.write_text(
    f"{sha(protocol_path)}  {protocol_path.name}\n",
    encoding="utf-8"
)

print("\n" + "=" * 76)
print("FINAL PROTOCOL")
print("=" * 76)

print("Arms:", len(ARMS))
print("Checkpoint sets: 140")
print("Unique images: 156")
print("GT objects:", len(gt))
print("Connectivity: 8")
print("Area thresholds:", AREA_THRESHOLDS)
print("IoU thresholds:", IOU_THRESHOLDS)
print("Expected area evaluations: 21840")
print("Expected area-IoU evaluations: 43680")

print(
    "Empirical GT tertiles:",
    protocol["empirical_tertiles_px"]
)

print("GT filtering: False")
print("Synthetic tests: PASS")
print("Protocol:", protocol_path)
print("SHA-256:", sha(protocol_path))
print(f"Elapsed: {time.perf_counter()-START:.2f} s")

print(
    "E12.02 PROTOCOL PASS | "
    "4 area thresholds | 2 IoU thresholds | "
    "8-connectivity | GT unchanged"
)