
from pathlib import Path
from collections import Counter
import importlib.util
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

t0 = time.time()

W = Path("/kaggle/working")
R = W / "WeedsGalore_Ipr28"

OUT = W / "E9_evaluation/objects"
OUT.mkdir(parents=True, exist_ok=True)

SETUP = (
    W / "e9_checks/E9_06a_object_setup"
    / "E9_06a_setup.json"
)

setup = json.loads(SETUP.read_text())

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

print("=" * 72)
print("E9.06b | OFFICIAL OBJECT EVALUATION")
print("=" * 72)

# ============================================================
# 1. Load official E7 matcher
# ============================================================

matcher_file = Path(setup["matcher_path"])

expected_matcher = (
    "0b77880e755636481b2e7c7f94996b2f"
    "0714d33cacb4c8ecffb9a3301d74744a"
)

require(
    sha(matcher_file) == expected_matcher,
    "E7 matcher SHA mismatch"
)

spec = importlib.util.spec_from_file_location(
    "official_e7_matcher",
    matcher_file
)

matcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matcher)

print("PASS official E7 matcher")

# ============================================================
# 2. Load E9 dataset functions
# ============================================================

sys.path.insert(
    0,
    str(W / "e9_checks/E9_04_smoke")
)

import e9_replay as replay

from ccmc_metrics import load_instance_map

manifest_path = Path(setup["mask_manifest"])

require(
    sha(manifest_path) == setup["mask_manifest_sha256"],
    "Manifest SHA mismatch"
)

m = pd.read_csv(manifest_path)

require(len(m) == 60, "Expected 60 checkpoints")

require(
    int(m.images.sum()) == 2340,
    "Expected 2340 image evaluations"
)

require(
    set(m.arm) == {
        "encoder_h2",
        "raw_rgb_nir",
        "raw_rgb_re"
    },
    "Unexpected arm list"
)

require(
    set(m.tta) == {"none"},
    "Unexpected TTA setting"
)

require(
    not m.duplicated(["arm", "fold", "seed"]).any(),
    "Duplicate run keys"
)

# ============================================================
# 3. Official GT object reference
# ============================================================

gt_report_path = Path(setup["gt_report"])

gt_report = json.loads(gt_report_path.read_text())

gt_csv = Path('/kaggle/working/e9_checks/E9_06b_gt_recovery/E7_03_gt_weed_objects.csv')

require(
    sha(gt_csv) == gt_report["gt_objects_sha256"],
    "Official GT object CSV SHA mismatch"
)

gt_ref = pd.read_csv(gt_csv)

require(len(gt_ref) == 10029, "Wrong GT count")

require(
    not gt_ref.duplicated(
        ["image_id", "instance_id"]
    ).any(),
    "Duplicate GT instance IDs"
)

expected_bins = {
    "small": 3430,
    "medium": 3228,
    "large": 3371
}

require(
    gt_ref.size_bin.value_counts().to_dict()
    == expected_bins,
    "GT size distribution mismatch"
)

gt_lookup = {}

for name, group in gt_ref.groupby("image_id"):

    gt_lookup[name] = {
        int(r.instance_id): int(r.area_px)
        for r in group.itertuples(index=False)
    }

print("PASS GT reference | 10029 objects")

# ============================================================
# 4. Cache GT once for 156 images
# ============================================================

print("\n[1] LOADING GROUND TRUTH")

cache = {}

for fold in sorted(m.fold.unique()):

    ds = replay.get_dataset(fold, "test")

    fold_count = 0

    for i in range(len(ds)):

        _, _, y = ds[i]

        name = str(ds.img_list[i])

        gt = np.asarray(
            y
        ).squeeze().astype(np.int64)

        require(
            gt.shape == (600, 600),
            f"Wrong GT shape: {name}"
        )

        require(
            name not in cache,
            f"Repeated test image: {name}"
        )

        valid = np.asarray(
            replay.core.valid_mask(gt, -1),
            dtype=bool
        )

        imap = load_instance_map(
            str(replay.DATASET),
            name
        )

        require(
            imap is not None,
            f"Missing instance map: {name}"
        )

        require(
            imap.shape == gt.shape,
            f"Instance shape mismatch: {name}"
        )

        weed = (gt == 2) & valid

        require(
            not np.any(weed & (imap <= 0)),
            f"Weed pixel without ID: {name}"
        )

        ids = np.where(
            weed, imap, 0
        ).astype(np.int32)

        values, counts = np.unique(
            ids[ids > 0],
            return_counts=True
        )

        areas = dict(
            zip(map(int, values), map(int, counts))
        )

        require(
            areas == gt_lookup[name],
            f"GT area differs from E7: {name}"
        )

        cache[name] = {
            "gt": gt.astype(np.int16),
            "valid": valid,
            "ids": ids,
            "fold": fold
        }

        fold_count += len(areas)

    print(
        f"PASS {fold} | {len(ds)} images"
        f" | {fold_count:,} GT objects",
        flush=True
    )

require(len(cache) == 156, "Expected 156 GT images")

print("\nPASS all GT areas matched E7")

# ============================================================
# 5. Object evaluation
# ============================================================

print("\n[2] OBJECT MATCHING")

thresholds = [0.50, 0.25]

bins = ["small", "medium", "large"]

image_rows = []
size_rows = []



from collections import Counter as Counter12


# ============================================================
# E12.04 independent evaluation
# ============================================================

import importlib.util
import hashlib
import json
import time
import sys

from pathlib import Path

import numpy as np
import pandas as pd

START_E12 = time.perf_counter()

WORK12 = Path("/kaggle/working")
ROOT12 = WORK12 / "E12_evaluation"
OUT12 = ROOT12 / "zero_reproduction"

AUDIT12 = ROOT12 / "mask_audit/E12_03_PASS.json"

def hash12(path):

    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def read12(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

def check12(condition, message):

    if not condition:
        raise RuntimeError(message)

audit12 = read12(AUDIT12)
protocol12 = read12(audit12["protocol"])

check12(
    hash12(AUDIT12)
    == "cecb440ee828fc419f24ae9a03af8c681cd6f906c55a805d1fdc0ac6e2db874d",
    "E12.03 audit checksum mismatch"
)

check12(
    hash12(audit12["protocol"])
    == "5916efc346c338b3c62acc8e6e830d52618a2b34e1e0ab2396fbc9cb044528b3",
    "E12.02 protocol checksum mismatch"
)

print("\n" + "=" * 76)
print("E12.04 | ZERO-THRESHOLD OBJECT REPRODUCTION")
print("=" * 76)

# ============================================================
# 1. Verify GT cache
# ============================================================

print("\n[1] GT CACHE VERIFICATION")

check12(len(cache) == 156, "Expected 156 cached GT images")

check12(
    len(gt_lookup) == 156,
    "Incomplete GT lookup"
)

check12(
    set(cache) == set(gt_lookup),
    "GT cache image mismatch"
)

check12(
    hash12(matcher.__file__)
    == protocol12["matcher_sha256"],
    "Official matcher changed"
)

gt_total = sum(
    len(objects)
    for objects in gt_lookup.values()
)

check12(gt_total == 10029, "GT count mismatch")

for name, item in cache.items():

    check12(
        item["gt"].shape == (600, 600),
        f"Invalid semantic GT: {name}"
    )

    check12(
        item["ids"].shape == (600, 600),
        f"Invalid instance GT: {name}"
    )

    check12(
        item["valid"].shape == (600, 600),
        f"Invalid valid mask: {name}"
    )

    check12(
        item["valid"].dtype == np.bool_,
        f"Invalid valid-mask dtype: {name}"
    )

print("PASS 156 cached GT images")
print("PASS 10029 GT objects")
print("PASS official E7 matcher")

# ============================================================
# 2. Save reusable GT cache for E12.05
# ============================================================

print("\n[2] SAVING VERIFIED GT CACHE")

cache_dir = OUT12 / "gt_cache"
cache_dir.mkdir(parents=True, exist_ok=True)

cache_rows = []

for name, item in sorted(cache.items()):

    path = cache_dir / f"{name}.npz"

    np.savez_compressed(
        path,
        gt=item["gt"],
        valid=item["valid"],
        ids=item["ids"],
    )

    with np.load(path, allow_pickle=False) as saved:

        for key in ["gt", "valid", "ids"]:

            check12(
                np.array_equal(
                    saved[key], item[key]
                ),
                f"GT cache serialization mismatch: {name}"
            )

    cache_rows.append({
        "name": name,
        "gt_objects": len(gt_lookup[name]),
        "valid_pixels": int(item["valid"].sum()),
        "cache_path": str(path),
        "cache_sha256": hash12(path),
    })

cache_df = pd.DataFrame(cache_rows)

print("PASS GT cache files:", len(cache_df))

print(
    "GT cache size:",
    round(
        sum(
            Path(p).stat().st_size
            for p in cache_df.cache_path
        ) / 2**20,
        2
    ),
    "MiB"
)

# ============================================================
# 3. Import locked component filter
# ============================================================

filter_path = Path(protocol12["component_filter"])

check12(
    hash12(filter_path)
    == protocol12["component_filter_sha256"],
    "Component filter changed"
)

spec12 = importlib.util.spec_from_file_location(
    "e12_component_filter",
    filter_path
)

filter12 = importlib.util.module_from_spec(spec12)

sys.modules["e12_component_filter"] = filter12

spec12.loader.exec_module(filter12)

print("PASS locked component filter")

# ============================================================
# 4. Load verified masks and E9 reference tables
# ============================================================

print("\n[3] OFFICIAL E9 REFERENCES")

mask_info = audit12["outputs"]["verified_masks"]

check12(
    hash12(mask_info["path"]) == mask_info["sha256"],
    "Verified mask manifest changed"
)

m12 = pd.read_csv(mask_info["path"])

check12(len(m12) == 140, "Expected 140 mask records")

e9_ref_info = next(
    item for item in protocol12["reference_reports"]
    if Path(item["path"]).name == "E9_07_PASS.json"
)

e9_ref_path = Path(e9_ref_info["path"])

check12(
    hash12(e9_ref_path) == e9_ref_info["sha256"],
    "E9.07 reference report changed"
)

e9_ref = read12(e9_ref_path)

check12(e9_ref["status"] == "PASS", "E9.07 invalid")

def load_reference(filename):

    p = e9_ref_path.parent / filename

    expected = e9_ref["outputs"][filename]

    if isinstance(expected, dict):
        expected = expected["sha256"]

    check12(
        hash12(p) == expected,
        f"Reference SHA mismatch: {filename}"
    )

    return pd.read_csv(p)

ref_image = load_reference(
    "E9_07_all_per_image.csv"
)

ref_size = load_reference(
    "E9_07_all_per_image_size.csv"
)

print("Image reference rows:", len(ref_image))
print("Size reference rows:", len(ref_size))

print("Image columns:", ref_image.columns.tolist())
print("Size columns:", ref_size.columns.tolist())

check12(
    len(ref_image) == 10920,
    "Expected 10920 image-threshold records"
)

check12(
    len(ref_size) == 32760,
    "Expected 32760 size-bin records"
)

IMAGE_KEYS = [
    "arm", "fold", "seed", "name", "threshold"
]

SIZE_KEYS = IMAGE_KEYS + ["size_bin"]

check12(
    not ref_image.duplicated(IMAGE_KEYS).any(),
    "Duplicate E9 image reference"
)

check12(
    not ref_size.duplicated(SIZE_KEYS).any(),
    "Duplicate E9 size reference"
)

print("PASS E9 reference coverage")

# ============================================================
# 5. Reproduce area threshold 0
# ============================================================

print("\n[4] ZERO-THRESHOLD REPRODUCTION")

rows12 = []
size_rows12 = []

zero_mask_differences = 0

bins12 = ["small", "medium", "large"]

ordered12 = m12.sort_values(
    ["part", "arm"]
).reset_index(drop=True)

for index, row in enumerate(
    ordered12.itertuples(index=False), 1
):

    path = Path(row.mask_path)

    check12(
        hash12(path) == row.mask_sha256,
        f"Mask checksum mismatch: {path.name}"
    )

    with np.load(path, allow_pickle=False) as archive:

        check12(
            len(archive.files) == int(row.images),
            f"Image count mismatch: {path.name}"
        )

        for name in sorted(archive.files):

            pred = archive[name]

            item = cache[name]

            ids = item["ids"]
            valid = item["valid"]

            original_weed = (pred == 2) & valid

            filtered, filter_stats = (
                filter12.filter_components(
                    pred == 2,
                    valid,
                    0
                )
            )

            pixel_delta = int(
                np.count_nonzero(
                    original_weed != filtered
                )
            )

            zero_mask_differences += pixel_delta

            check12(
                pixel_delta == 0,
                f"Threshold zero changed pixels: {name}"
            )

            check12(
                filter_stats["removed_components"] == 0
                and filter_stats["removed_pixels"] == 0,
                f"Threshold zero removed content: {name}"
            )

            _, gt_area, pred_area, edges = (
                matcher.object_geometry(
                    ids,
                    filtered,
                    valid
                )
            )

            check12(
                gt_area == gt_lookup[name],
                f"GT geometry mismatch: {name}"
            )

            check12(
                len(pred_area)
                == filter_stats["components_after"],
                f"Predicted component mismatch: {name}"
            )

            for threshold in [0.50, 0.25]:

                result = matcher.match_objects(
                    gt_area,
                    pred_area,
                    edges,
                    threshold
                )

                base = {
                    "arm": row.arm,
                    "part": int(row.part),
                    "fold": row.fold,
                    "seed": int(row.seed),
                    "name": name,
                    "threshold": threshold,
                    "min_area": 0,
                }

                rows12.append({
                    **base,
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

                tp_bins = Counter12(
                    matcher.area_bin(x["gt_area"])
                    for x in result["matches"]
                )

                fn_bins = Counter12(
                    matcher.area_bin(gt_area[g])
                    for g in result["fn_ids"]
                )

                fp_bins = Counter12(
                    matcher.area_bin(pred_area[p])
                    for p in result["fp_ids"]
                )

                for size_bin in bins12:

                    size_rows12.append({
                        **base,
                        "size_bin": size_bin,
                        "tp": int(tp_bins[size_bin]),
                        "fp": int(fp_bins[size_bin]),
                        "fn": int(fn_bins[size_bin]),
                    })

    if index % 7 == 0:

        elapsed = time.perf_counter() - START_E12

        print(
            f"[{index:03d}/140] "
            f"part {row.part:02d} | "
            f"{row.fold} | "
            f"seed {row.seed} | "
            f"{len(rows12)} records | "
            f"{elapsed:.1f} s",
            flush=True
        )

computed_image = pd.DataFrame(rows12)
computed_size = pd.DataFrame(size_rows12)

check12(
    zero_mask_differences == 0,
    "Zero threshold modified prediction pixels"
)

check12(
    len(computed_image) == 10920,
    "Incomplete image reproduction"
)

check12(
    len(computed_size) == 32760,
    "Incomplete size reproduction"
)

print("\nPASS threshold zero preserved every valid weed pixel")

# ============================================================
# 6. Exact E9 comparison
# ============================================================

print("\n" + "=" * 76)
print("[5] E9 VS E12 NUMERICAL COMPARISON")
print("=" * 76)

comparison_rows = []
mismatches = []

def compare_tables(
    calculated,
    reference,
    keys,
    metrics,
    group_name
):

    joined = calculated.merge(
        reference,
        on=keys,
        how="outer",
        suffixes=("_e12", "_e9"),
        indicator=True,
        validate="one_to_one"
    )

    check12(
        joined["_merge"].eq("both").all(),
        f"{group_name}: missing paired records"
    )

    for metric in metrics:

        a = joined[f"{metric}_e12"].to_numpy(
            dtype=np.float64
        )

        b = joined[f"{metric}_e9"].to_numpy(
            dtype=np.float64
        )

        check12(
            np.isfinite(a).all()
            and np.isfinite(b).all(),
            f"{group_name}: non-finite {metric}"
        )

        tolerance = (
            1e-9 if metric == "matched_iou_sum" else 0
        )

        delta = np.abs(a - b)

        failed = delta > tolerance

        count = int(failed.sum())

        comparison_rows.append({
            "group": group_name,
            "metric": metric,
            "records": len(joined),
            "mismatches": count,
            "max_abs_error": float(delta.max()),
            "tolerance": tolerance,
        })

        print(
            f"{group_name:10s} | "
            f"{metric:18s} | "
            f"{len(joined):6d} rows | "
            f"mismatch={count} | "
            f"max error={delta.max():.12g}"
        )

        if count:

            bad = joined.loc[
                failed,
                keys + [
                    f"{metric}_e12",
                    f"{metric}_e9"
                ]
            ].copy()

            bad["metric"] = metric
            bad["group"] = group_name

            mismatches.append(bad)

compare_tables(
    computed_image,
    ref_image,
    IMAGE_KEYS,
    [
        "n_gt",
        "n_pred",
        "tp",
        "fp",
        "fn",
        "matched_iou_sum",
        "count_error",
        "abs_count_error",
    ],
    "image"
)

compare_tables(
    computed_size,
    ref_size,
    SIZE_KEYS,
    ["tp", "fp", "fn"],
    "size"
)

comparison = pd.DataFrame(comparison_rows)

if mismatches:

    mismatch_path = (
        OUT12 / "E12_04_mismatches.csv"
    )

    pd.concat(
        mismatches,
        ignore_index=True
    ).to_csv(
        mismatch_path,
        index=False
    )

    print("Mismatch report:", mismatch_path)

    raise RuntimeError(
        "Zero-threshold reproduction differs from E9"
    )

print("\nPASS all object and size metrics reproduced")

# ============================================================
# 7. Reproduce primary pooled metrics
# ============================================================

print("\n[6] PRIMARY METRICS | IoU >= 0.50")

main = computed_image.loc[
    computed_image.threshold.eq(0.50)
].copy()

by_seed = main.groupby(
    ["arm", "seed"]
).agg(
    n_images=("name", "size"),
    n_gt=("n_gt", "sum"),
    tp=("tp", "sum"),
    fp=("fp", "sum"),
    fn=("fn", "sum"),
    count_mae=("abs_count_error", "mean"),
    count_bias=("count_error", "mean"),
).reset_index()

check12(
    by_seed.n_images.eq(156).all(),
    "Image count mismatch"
)

check12(
    by_seed.n_gt.eq(10029).all(),
    "GT count mismatch"
)

by_seed["precision"] = (
    100 * by_seed.tp / (by_seed.tp + by_seed.fp)
)

by_seed["recall"] = (
    100 * by_seed.tp / (by_seed.tp + by_seed.fn)
)

by_seed["f1"] = (
    200 * by_seed.tp
    / (2 * by_seed.tp + by_seed.fp + by_seed.fn)
)

small = computed_size.loc[
    computed_size.threshold.eq(0.50)
    & computed_size.size_bin.eq("small")
].groupby(
    ["arm", "seed"]
)[["tp", "fn"]].sum().reset_index()

check12(
    (small.tp + small.fn).eq(3430).all(),
    "Small object support mismatch"
)

small["recall_small"] = (
    100 * small.tp / (small.tp + small.fn)
)

by_seed = by_seed.merge(
    small[["arm", "seed", "recall_small"]],
    on=["arm", "seed"],
    validate="one_to_one"
)

summary12 = by_seed.groupby("arm")[[
    "precision",
    "recall",
    "f1",
    "recall_small",
    "count_mae",
    "count_bias",
]].mean().loc[protocol12["arms"]]

print(summary12.round(4).to_string())

# ============================================================
# 8. Export evidence
# ============================================================

tables12 = {
    "gt_cache_manifest": cache_df,
    "zero_per_image": computed_image,
    "zero_per_image_size": computed_size,
    "reproduction_checks": comparison,
    "zero_by_seed": by_seed,
    "zero_summary": summary12.reset_index(),
}

outputs12 = {}

for key, table in tables12.items():

    path = OUT12 / f"E12_04_{key}.csv"

    table.to_csv(path, index=False)

    outputs12[key] = {
        "path": str(path),
        "sha256": hash12(path),
        "rows": len(table),
    }

report12 = {
    "status": "PASS",
    "experiment": "E12.04",
    "protocol": audit12["protocol"],
    "protocol_sha256": hash12(audit12["protocol"]),
    "mask_audit": str(AUDIT12),
    "mask_audit_sha256": hash12(AUDIT12),
    "matcher_sha256": hash12(matcher.__file__),
    "component_filter_sha256": hash12(filter_path),
    "e9_reference_sha256": hash12(e9_ref_path),
    "script_sha256": hash12(__file__),
    "area_threshold": 0,
    "iou_thresholds": [0.50, 0.25],
    "checkpoint_sets": 140,
    "image_evaluations": 5460,
    "image_threshold_rows": len(computed_image),
    "size_threshold_rows": len(computed_size),
    "gt_cache_images": len(cache_df),
    "gt_objects": gt_total,
    "changed_prediction_pixels": zero_mask_differences,
    "metric_mismatches": int(
        comparison.mismatches.sum()
    ),
    "outputs": outputs12,
    "elapsed_s": time.perf_counter() - START_E12,
}

report_path12 = OUT12 / "E12_04_PASS.json"

report_path12.write_text(
    json.dumps(report12, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 76)
print("FINAL ZERO-THRESHOLD VERIFICATION")
print("=" * 76)

print("Checkpoint sets: 140")
print("Image evaluations: 5460")
print("Image-threshold records:", len(computed_image))
print("Size-threshold records:", len(computed_size))
print("Changed prediction pixels:", zero_mask_differences)
print("Metric mismatches:", report12["metric_mismatches"])
print("GT cache images:", len(cache_df))

print("Output:", OUT12)
print("Report:", report_path12)
print("SHA-256:", hash12(report_path12))

print(
    f"Elapsed: "
    f"{(time.perf_counter()-START_E12)/60:.2f} min"
)

print(
    "E12.04 ZERO REPRODUCTION PASS | "
    "140 mask sets | 5460 images | "
    "E9 object metrics reproduced"
)
