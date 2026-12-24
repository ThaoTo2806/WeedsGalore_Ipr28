
from pathlib import Path
import sys
import os
import time
import json
import gc
import shutil

import numpy as np
import pandas as pd
import torch

WORK = Path("/kaggle/working")

SMOKE = WORK / "e9_checks" / "E9_04_smoke"

sys.path.insert(0, str(SMOKE))

from e9_replay_e1exact import (
    REPO,
    E1_ROOT,
    MANIFEST,
    PROTOCOL,
    REFERENCES,
    EXPECTED_PROTOCOL_SHA,
    require,
    sha,
    get_model,
    get_dataset,
    predict_mask,
    get_confusion,
)

OUT = WORK / "E9_evaluation" / "test_predictions"
MASKS = OUT / "masks"
UNITS = OUT / "units"

MASKS.mkdir(parents=True, exist_ok=True)
UNITS.mkdir(parents=True, exist_ok=True)

START = time.time()

require(torch.cuda.is_available(), "CUDA unavailable")

DEVICE = torch.device("cuda:0")
torch.cuda.set_device(DEVICE)

print(
    "GPU:", torch.cuda.get_device_name(0),
    "| E9.05 | FP32 | TTA none",
    flush=True,
)

# ------------------------------------------------------------
# 1. Protocol and manifests
# ------------------------------------------------------------

require(
    sha(PROTOCOL) == EXPECTED_PROTOCOL_SHA,
    "Protocol SHA mismatch"
)

protocol = json.loads(
    PROTOCOL.read_text(encoding="utf-8")
)

require(
    sha(MANIFEST)
    == protocol["checkpoint_manifest_sha256"],
    "Checkpoint manifest SHA mismatch"
)

manifest = pd.read_csv(
    MANIFEST,
    keep_default_na=False,
)

manifest = (
    manifest[
        manifest["arm"].isin(protocol["new_arms"])
    ]
    .sort_values(["part", "arm"])
    .reset_index(drop=True)
)

require(len(manifest) == 60, "Expected 60 checkpoint sets")

require(
    not manifest.duplicated(
        ["arm", "fold", "seed"]
    ).any(),
    "Duplicate checkpoint identities"
)

refs = pd.read_csv(REFERENCES)

smoke_report = json.loads(
    (SMOKE / "E9_04_PASS.json").read_text()
)

require(
    smoke_report["status"] == "PASS"
    and smoke_report["protocol_sha256"] == sha(PROTOCOL),
    "Invalid smoke report"
)

smoke_records = {
    (r["arm"], int(r["part"])): r
    for r in smoke_report["results"]
}

cm_cols = [
    f"cm_{i}{j}"
    for i in range(3)
    for j in range(3)
]

# ------------------------------------------------------------
# 2. Utilities
# ------------------------------------------------------------

def atomic_json(path, data):

    temp = path.with_suffix(".tmp.json")

    temp.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    os.replace(temp, path)


def load_reference(row):

    selected = refs[
        (refs["arm"] == row.arm)
        & (refs["part"] == row.part)
        & (refs["fold"] == row.fold)
        & (refs["seed"] == row.seed)
    ]

    require(
        len(selected) == 1,
        f"Missing E1 reference: {row.arm}/{row.part}"
    )

    record = selected.iloc[0]
    path = Path(record["reference"])

    require(
        sha(path) == record["sha256"],
        f"Reference changed: {path}"
    )

    df = pd.read_csv(path).set_index("name")

    require(
        df.index.is_unique,
        "Duplicate image names"
    )

    return df, record["sha256"]


def inspect_masks(path, expected_names):

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        require(
            set(data.files) == set(expected_names),
            f"Mask image coverage mismatch: {path}"
        )

        for name in data.files:

            mask = data[name]

            require(
                mask.shape == (600, 600)
                and mask.dtype == np.uint8,
                f"Invalid shape/dtype: {name}"
            )

            require(
                np.isin(mask, [0, 1, 2]).all(),
                f"Invalid mask labels: {name}"
            )


def weed_iou_from_reference(ref):

    cm = (
        ref[cm_cols]
        .sum()
        .to_numpy(dtype=np.int64)
        .reshape(3, 3)
    )

    tp = int(cm[2, 2])
    fp = int(cm[:, 2].sum() - tp)
    fn = int(cm[2, :].sum() - tp)

    return 100 * tp / (tp + fp + fn)


# ------------------------------------------------------------
# 3. Inference loop
# ------------------------------------------------------------

mismatch_records = []
records = []
counts = {"new": 0, "E9.04": 0, "resume": 0}

for index, row in enumerate(
    manifest.itertuples(index=False),
    start=1,
):

    t0 = time.time()

    key = f"{row.arm}_part{row.part:02d}_seed{row.seed}"

    mask_path = MASKS / f"E1_{key}_none_masks.npz"
    unit_path = UNITS / f"{key}.json"

    ref, reference_sha = load_reference(row)

    config_path = (
        E1_ROOT / "training_metadata"
        / row.arm / row.fold
        / f"seed{row.seed}"
        / "run_config.json"
    )

    config_sha = sha(config_path)

    weed_iou = weed_iou_from_reference(ref)

    identity = {
        "experiment": "E1",
        "arm": row.arm,
        "part": int(row.part),
        "fold": row.fold,
        "seed": int(row.seed),
        "tta": "none",
        "split": "test",
        "images": len(ref),
        "checkpoint_sha256": row.checkpoint_sha256,
        "config_sha256": config_sha,
        "reference_sha256": reference_sha,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA,
    }

    # --------------------------------------------------------
    # A. Resume previously completed unit
    # --------------------------------------------------------

    if unit_path.is_file() and mask_path.is_file():

        old = json.loads(unit_path.read_text())

        require(
            all(
                old.get(k) == v
                for k, v in identity.items()
            ),
            f"Existing unit identity mismatch: {key}"
        )

        require(
            old.get("status") == "PASS"
            and old.get("matched_confusions") == len(ref),
            f"Existing unit verification incomplete: {key}"
        )

        require(
            sha(mask_path) == old["masks_sha256"],
            f"Existing masks SHA mismatch: {key}"
        )

        inspect_masks(mask_path, ref.index)

        record = old
        mode = "resume"

    # --------------------------------------------------------
    # B. Reuse E9.04 verified smoke masks
    # --------------------------------------------------------

    elif (row.arm, int(row.part)) in smoke_records:

        smoke = smoke_records[
            (row.arm, int(row.part))
        ]

        for field in [
            "arm", "part", "fold", "seed", "tta",
            "images", "checkpoint_sha256",
            "config_sha256", "reference_sha256"
        ]:
            require(
                smoke[field] == identity[field],
                f"Smoke identity mismatch: {key}/{field}"
            )

        require(
            smoke["matched_confusions"] == len(ref),
            "Incomplete smoke verification"
        )

        source = Path(smoke["masks"])

        require(
            sha(source) == smoke["masks_sha256"],
            f"Smoke masks SHA mismatch: {key}"
        )

        temp = mask_path.with_suffix(".tmp.npz")

        shutil.copyfile(source, temp)

        require(
            sha(temp) == smoke["masks_sha256"],
            "Copied smoke mask SHA mismatch"
        )

        inspect_masks(temp, ref.index)

        os.replace(temp, mask_path)

        record = {
            **identity,
            "status": "PASS",
            "origin": "E9.04",
            "matched_confusions": len(ref),
            "masks": str(mask_path),
            "masks_sha256": sha(mask_path),
            "weed_iou_pct": weed_iou,
            "params": smoke["params"],
        }

        atomic_json(unit_path, record)
        mode = "E9.04"

    # --------------------------------------------------------
    # C. New inference
    # --------------------------------------------------------

    else:

        gc.collect()
        torch.cuda.empty_cache()

        model, flags, cfg_path = get_model(
            row, DEVICE
        )

        ds = get_dataset(row.fold, "test")

        require(
            len(ds) == len(ref),
            f"Dataset length mismatch: {key}"
        )

        require(
            set(map(str, ds.img_list)) == set(ref.index),
            f"Image IDs mismatch: {key}"
        )

        predictions = {}
        issues = []

        for img_idx in range(len(ds)):

            image, _, binary_label = ds[img_idx]
            name = str(ds.img_list[img_idx])

            pred = predict_mask(
                model, image, DEVICE
            )

            computed_cm = get_confusion(
                binary_label,
                pred,
                flags.get("ignore_index", -1),
            )

            expected_cm = (
                ref.loc[name, cm_cols]
                .to_numpy(dtype=np.int64)
                .reshape(3, 3)
            )

            if not np.array_equal(
                computed_cm, expected_cm
            ):

                issues.append({
                    "arm": row.arm,
                    "part": int(row.part),
                    "name": name,
                    "computed": computed_cm.tolist(),
                    "expected": expected_cm.tolist(),
                    "absolute_difference": int(
                        np.abs(
                            computed_cm - expected_cm
                        ).sum()
                    ),
                })

            predictions[name] = pred

        torch.cuda.synchronize(DEVICE)

        if issues:

            issue_path = OUT / f"{key}_mismatches.json"

            atomic_json(issue_path, issues)

            print("First mismatch:", issues[0])

            mismatch_records.extend(issues)

            print(
                f"[{index:02d}/60] "
                f"{key} | PENDING | "
                f"{len(issues)} images differ",
                flush=True,
            )

            candidate_dir = OUT / "pending_masks"
            candidate_dir.mkdir(
                parents=True, exist_ok=True
            )

            candidate_path = (
                candidate_dir / f"{key}_pending.npz"
            )

            candidate_temp = candidate_path.with_suffix(
                ".tmp.npz"
            )

            np.savez_compressed(
                candidate_temp,
                **predictions,
            )

            os.replace(
                candidate_temp,
                candidate_path,
            )

            del model, ds, predictions
            gc.collect()
            torch.cuda.empty_cache()
            continue

        temp = mask_path.with_suffix(".tmp.npz")

        np.savez_compressed(
            temp,
            **predictions,
        )

        inspect_masks(temp, ref.index)

        with np.load(
            temp,
            allow_pickle=False,
        ) as saved:

            for name, pred in predictions.items():

                require(
                    np.array_equal(saved[name], pred),
                    f"Saved mask mismatch: {name}"
                )

        os.replace(temp, mask_path)

        record = {
            **identity,
            "status": "PASS",
            "origin": "new",
            "matched_confusions": len(ref),
            "masks": str(mask_path),
            "masks_sha256": sha(mask_path),
            "weed_iou_pct": weed_iou,
            "params": sum(
                p.numel()
                for p in model.parameters()
            ),
        }

        atomic_json(unit_path, record)

        mode = "new"

        del model, ds, predictions
        gc.collect()
        torch.cuda.empty_cache()

    counts[mode] += 1
    records.append(record)

    print(
        f"[{index:02d}/60] "
        f"part {row.part:02d} | "
        f"{row.arm:16s} | "
        f"{mode:6s} | "
        f"{len(ref):2d} ảnh PASS | "
        f"Weed IoU {weed_iou:.3f}% | "
        f"{time.time()-t0:.1f} s",
        flush=True,
    )

# ------------------------------------------------------------
# 4. Verify complete coverage
# ------------------------------------------------------------


result = pd.DataFrame(records)

audit_path = OUT / "E9_05b_replay_audit.json"

audit = {
    "verified_checkpoints": len(records),
    "expected_checkpoints": 60,
    "mismatched_images": len(mismatch_records),
    "mismatched_checkpoints": len({
        (x["arm"], x["part"])
        for x in mismatch_records
    }),
    "issues": mismatch_records,
    "execution": counts,
    "elapsed_seconds": time.time() - START,
}

atomic_json(audit_path, audit)

if mismatch_records:

    issue_df = pd.DataFrame(mismatch_records)

    issue_df["minimum_changed_pixels"] = (
        issue_df["absolute_difference"] // 2
    )

    issue_df.to_csv(
        OUT / "E9_05a_mismatch_details.csv",
        index=False,
    )

    result.to_csv(
        OUT / "E9_05a_partial_verified.csv",
        index=False,
    )

    print("\nMISMATCH AUDIT BY ARM")

    print(
        issue_df.groupby("arm").agg(
            affected_images=("name", "count"),
            affected_checkpoints=("part", "nunique"),
            minimum_changed_pixels=(
                "minimum_changed_pixels", "sum"
            ),
            maximum_per_image=(
                "minimum_changed_pixels", "max"
            ),
        ).to_string()
    )

    print("\nVerified checkpoints:", len(records), "/60")
    print("Affected images:", len(mismatch_records))
    print(
        "Minimum changed pixels:",
        issue_df["minimum_changed_pixels"].sum()
    )

    print("\nMismatch details:")

    print(
        issue_df[
            [
                "arm",
                "part",
                "name",
                "absolute_difference",
                "minimum_changed_pixels",
            ]
        ].head(30).to_string(index=False)
    )

    print("\nReport:", audit_path)

    print(
        f"Elapsed: {(time.time()-START)/60:.2f} min"
    )

    print(
        "E9.05a AUDIT COMPLETE | "
        "PENDING STRICT REPLAY REVIEW"
    )

    sys.exit(0)


require(
    len(result) == 60,
    "Expected 60 checkpoint records"
)

require(
    result["images"].sum() == 2340,
    "Expected 2340 image evaluations"
)

require(
    result["matched_confusions"].sum() == 2340,
    "Not all confusion matrices matched"
)

require(
    not result.duplicated(
        ["arm", "fold", "seed"]
    ).any(),
    "Duplicate result identity"
)

for arm in protocol["new_arms"]:

    sub = result[result["arm"] == arm]

    require(
        len(sub) == 20
        and sub["images"].sum() == 780
        and sub["fold"].nunique() == 4
        and sub["seed"].nunique() == 5,
        f"Incomplete coverage: {arm}"
    )

manifest_path = (
    OUT / "E9_05_verified_test_masks.csv"
)

result.to_csv(manifest_path, index=False)

# ------------------------------------------------------------
# 5. Summary
# ------------------------------------------------------------

print("\nTEST COVERAGE")

coverage = result.groupby("arm").agg(
    checkpoints=("part", "count"),
    images=("images", "sum"),
    matched=("matched_confusions", "sum"),
    folds=("fold", "nunique"),
    seeds=("seed", "nunique"),
)

print(coverage.to_string())

print("\nWEED IoU (%) | four-date macro, five seeds")

by_seed = (
    result.groupby(
        ["arm", "seed"]
    )["weed_iou_pct"]
    .mean()
    .reset_index()
)

summary = (
    by_seed.groupby("arm")["weed_iou_pct"]
    .agg(["mean", "std"])
)

print(summary.round(3).to_string())

by_seed.to_csv(
    OUT / "E9_05_weed_iou_by_seed.csv",
    index=False,
)

summary.to_csv(
    OUT / "E9_05_weed_iou_summary.csv"
)

total_size = sum(
    Path(p).stat().st_size
    for p in result["masks"]
)

report = {
    "status": "PASS",
    "protocol_sha256": EXPECTED_PROTOCOL_SHA,
    "checkpoints": 60,
    "image_evaluations": 2340,
    "matched_confusions": 2340,
    "counts": counts,
    "manifest": str(manifest_path),
    "manifest_sha256": sha(manifest_path),
    "mask_size_mib": total_size / 1024**2,
    "elapsed_seconds": time.time() - START,
}

atomic_json(
    OUT / "E9_05_PASS.json",
    report,
)

print("\nExecution:", counts)
print("Manifest:", manifest_path)
print("SHA-256:", sha(manifest_path))
print(f"Mask size: {total_size/1024**2:.2f} MiB")
print(f"Elapsed: {(time.time()-START)/60:.2f} min")

print(
    "E9.05 TEST MASK PASS | "
    "60 checkpoints | "
    "2340/2340 confusion matrices matched"
)
