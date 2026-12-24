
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

ordered = m.sort_values(
    ["part", "arm"]
)

for idx, row in enumerate(
    ordered.itertuples(index=False),
    1
):

    start = time.time()

    path = Path(row.mask_path)

    require(
        sha(path) == row.mask_sha256,
        f"Mask SHA mismatch: {path}"
    )

    expected_names = {
        name for name, item in cache.items()
        if item["fold"] == row.fold
    }

    with np.load(path, allow_pickle=False) as z:

        require(
            set(z.files) == expected_names,
            f"Image list mismatch: {path.name}"
        )

        for name in sorted(z.files):

            pred = z[name]

            item = cache[name]

            gt = item["gt"]
            valid = item["valid"]
            ids = item["ids"]

            require(
                pred.shape == gt.shape,
                f"Prediction shape mismatch: {name}"
            )

            _, gt_area, pred_area, edges = (
                matcher.object_geometry(
                    ids,
                    pred == 2,
                    valid
                )
            )

            require(
                gt_area == gt_lookup[name],
                f"Object geometry mismatch: {name}"
            )

            crop_as_weed = int(
                np.count_nonzero(
                    valid & (gt == 1) & (pred == 2)
                )
            )

            weed_as_crop = int(
                np.count_nonzero(
                    valid & (gt == 2) & (pred == 1)
                )
            )

            base = {
                "experiment": "E1",
                "arm": row.arm,
                "part": int(row.part),
                "fold": row.fold,
                "seed": int(row.seed),
                "tta": "none",
                "name": name
            }

            for threshold in thresholds:

                result = matcher.match_objects(
                    gt_area,
                    pred_area,
                    edges,
                    threshold
                )

                require(
                    result["tp"] + result["fn"]
                    == result["n_gt"],
                    "TP + FN mismatch"
                )

                require(
                    result["tp"] + result["fp"]
                    == result["n_pred"],
                    "TP + FP mismatch"
                )

                count_error = int(result["count_error"])

                image_rows.append({
                    **base,
                    "threshold": threshold,
                    "n_gt": result["n_gt"],
                    "n_pred": result["n_pred"],
                    "tp": result["tp"],
                    "fp": result["fp"],
                    "fn": result["fn"],
                    "matched_iou_sum":
                        result["sum_matched_iou"],
                    "count_error": count_error,
                    "abs_count_error": abs(count_error),
                    "crop_pixels_predicted_weed":
                        crop_as_weed,
                    "weed_pixels_predicted_crop":
                        weed_as_crop
                })

                # TP/FN grouped by GT area.
                # FP grouped by predicted component area.

                tp_bins = Counter(
                    matcher.area_bin(x["gt_area"])
                    for x in result["matches"]
                )

                fn_bins = Counter(
                    matcher.area_bin(gt_area[g])
                    for g in result["fn_ids"]
                )

                fp_bins = Counter(
                    matcher.area_bin(pred_area[p])
                    for p in result["fp_ids"]
                )

                require(
                    sum(tp_bins.values()) == result["tp"],
                    "TP size attribution mismatch"
                )

                require(
                    sum(fn_bins.values()) == result["fn"],
                    "FN size attribution mismatch"
                )

                require(
                    sum(fp_bins.values()) == result["fp"],
                    "FP size attribution mismatch"
                )

                for size in bins:

                    size_rows.append({
                        **base,
                        "threshold": threshold,
                        "size_bin": size,
                        "tp": tp_bins[size],
                        "fn": fn_bins[size],
                        "fp": fp_bins[size]
                    })

    print(
        f"[{idx:02d}/60] "
        f"{row.arm:16s} | "
        f"part {int(row.part):02d} | "
        f"{row.images} images | "
        f"2 thresholds | "
        f"{time.time()-start:.1f}s",
        flush=True
    )

# ============================================================
# 6. Validate per-image results
# ============================================================

images = pd.DataFrame(image_rows)
sizes = pd.DataFrame(size_rows)

require(
    len(images) == 4680,
    f"Wrong image rows: {len(images)}"
)

require(
    len(sizes) == 14040,
    f"Wrong size rows: {len(sizes)}"
)

require(
    not images.duplicated(
        ["arm", "seed", "name", "threshold"]
    ).any(),
    "Repeated image-level results"
)

# Count error must be independent of IoU threshold

count_check = images.groupby(
    ["arm", "seed", "name"]
)["count_error"].nunique()

require(
    count_check.eq(1).all(),
    "Count error changed with IoU threshold"
)

# ============================================================
# 7. Pool four folds within seed
# ============================================================

keys = [
    "experiment",
    "arm",
    "seed",
    "threshold"
]

pooled = (
    images.groupby(keys, as_index=False)
    .agg(
        tp=("tp", "sum"),
        fp=("fp", "sum"),
        fn=("fn", "sum"),
        n_gt=("n_gt", "sum"),
        n_pred=("n_pred", "sum"),
        matched_iou_sum=("matched_iou_sum", "sum"),
        count_mae=("abs_count_error", "mean"),
        count_bias=("count_error", "mean"),
        n_images=("name", "nunique")
    )
)

require(len(pooled) == 30, "Expected 30 seed results")

require(
    pooled.n_gt.eq(10029).all(),
    "GT count must equal 10029 per arm and seed"
)

require(
    pooled.n_images.eq(156).all(),
    "Expected 156 images per arm and seed"
)

pooled["precision"] = (
    pooled.tp / (pooled.tp + pooled.fp)
)

pooled["recall"] = (
    pooled.tp / (pooled.tp + pooled.fn)
)

pooled["f1"] = (
    2 * pooled.tp
    / (2 * pooled.tp + pooled.fp + pooled.fn)
)

pooled["mean_matched_iou"] = (
    pooled.matched_iou_sum / pooled.tp
)

pooled["mean_iou_all_gt"] = (
    pooled.matched_iou_sum / pooled.n_gt
)

# ============================================================
# 8. Size-specific statistics
# ============================================================

by_size = (
    sizes.groupby(
        keys + ["size_bin"],
        as_index=False
    )
    .agg(
        tp=("tp", "sum"),
        fp=("fp", "sum"),
        fn=("fn", "sum")
    )
)

by_size["n_gt"] = by_size.tp + by_size.fn

by_size["recall"] = (
    by_size.tp / by_size.n_gt
)

require(
    len(by_size) == 90,
    "Expected 90 size-specific results"
)

for size, expected in expected_bins.items():

    selected = by_size[
        by_size.size_bin == size
    ]

    require(
        selected.n_gt.eq(expected).all(),
        f"Incorrect GT count for {size}"
    )

recall_wide = (
    by_size.pivot(
        index=keys,
        columns="size_bin",
        values="recall"
    )
    .add_prefix("recall_")
    .reset_index()
)

pooled = pooled.merge(
    recall_wide,
    on=keys,
    validate="one_to_one"
)

metrics = [
    "precision",
    "recall",
    "f1",
    "mean_matched_iou",
    "mean_iou_all_gt",
    "recall_small",
    "recall_medium",
    "recall_large"
]

require(
    np.isfinite(
        pooled[metrics].to_numpy()
    ).all(),
    "Undefined pooled metrics"
)

require(
    np.allclose(
        pooled.mean_iou_all_gt,
        pooled.recall * pooled.mean_matched_iou
    ),
    "Matched IoU consistency failed"
)

# ============================================================
# 9. Save CSV
# ============================================================

files = {
    "E9_06_per_image.csv": images,
    "E9_06_per_image_size.csv": sizes,
    "E9_06_pooled_by_seed.csv": pooled,
    "E9_06_size_by_seed.csv": by_size
}

for name, df in files.items():

    df.to_csv(
        OUT / name,
        index=False
    )

# ============================================================
# 10. Print results
# ============================================================

for threshold in thresholds:

    selected = pooled[
        pooled.threshold == threshold
    ]

    print("\n" + "=" * 72)

    print(
        f"IoU >= {threshold:.2f}"
        " | mean +/- SD across 5 seeds (%)"
    )

    print("=" * 72)

    mean = selected.groupby("arm")[metrics].mean() * 100

    sd = selected.groupby("arm")[metrics].std(ddof=1) * 100

    table = pd.DataFrame(index=metrics)

    for arm in mean.index:

        table[arm] = [
            f"{mean.loc[arm, metric]:.3f}"
            f" +/- {sd.loc[arm, metric]:.3f}"
            for metric in metrics
        ]

    print(table.to_string())

print("\nCOUNT ERROR | plants/image")

count_table = (
    pooled[pooled.threshold == 0.50]
    .groupby("arm")
    .agg(
        count_mae_mean=("count_mae", "mean"),
        count_mae_sd=("count_mae", "std"),
        count_bias_mean=("count_bias", "mean"),
        count_bias_sd=("count_bias", "std")
    )
)

print(count_table.round(3).to_string())

# ============================================================
# 11. Record audit
# ============================================================

report = {
    "status": "OBJECT_EVALUATION_PASS",
    "replay_status": "AUDITED_WITH_DISCREPANCIES",
    "replay_cm_discrepancies": 4,
    "checkpoint_sets": 60,
    "unique_images": 156,
    "image_evaluations": 2340,
    "per_image_rows": len(images),
    "per_size_rows": len(sizes),
    "gt_objects_per_arm_seed": 10029,
    "gt_size_bins": expected_bins,
    "thresholds": thresholds,
    "min_area": 0,
    "connectivity": 8,
    "matcher_sha256": sha(matcher_file),
    "manifest_sha256": sha(manifest_path),
    "outputs": {
        name: sha(OUT / name)
        for name in files
    },
    "discrepancy_sensitivity": "pending",
    "elapsed_seconds": time.time() - t0
}

report_path = OUT / "E9_06b_PASS.json"

report_path.write_text(
    json.dumps(report, indent=2)
)

print("\nOutput:", OUT)
print("Report:", report_path)

print(f"Elapsed: {(time.time()-t0)/60:.2f} min")

print(
    "E9.06b OBJECT PASS"
    " | 60 checkpoints"
    " | 2340 image evaluations"
    " | 10029 GT/arm/seed"
    " | 2 thresholds"
)
