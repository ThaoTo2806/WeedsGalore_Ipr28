# ============================================================
# E10.01 | DATA INVENTORY AND CROSS-EXPERIMENT VERIFICATION
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import json
import time
import subprocess

t0 = time.time()

W = Path("/kaggle/working")
R = W / "WeedsGalore_Ipr28"

E1 = (
    R / "improve"
    / "WeedsGalore_E1_LODO_Official_140runs"
)

E9 = W / "E9_evaluation"

OUT = W / "e10_checks/E10_01_inventory"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("E10.01 | DATA INVENTORY AND VERIFICATION")
print("=" * 76)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def read_json(p):
    return json.loads(p.read_text())

# ============================================================
# 1. Repository and experiment roots
# ============================================================

require(R.exists(), "Missing repository")
require(E1.exists(), "Missing E1 official results")
require(E9.exists(), "Missing E9 working results")

revision = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    cwd=R,
    text=True
).strip()

print("\n[1] EXPERIMENT ROOTS")
print("Repository:", R)
print("Revision:", revision)
print("E1:", E1)
print("E9:", E9)

# ============================================================
# 2. Verify E9 evidence
# ============================================================

print("\n[2] E9 EVIDENCE VERIFICATION")

reports = [
    E9 / "objects/E9_06b_PASS.json",
    E9 / "seven_arm_analysis/E9_07_PASS.json",
    E9 / "paired_statistics/E9_08_PASS.json"
]

for p in reports:

    require(p.exists(), f"Missing report: {p}")

    report = read_json(p)

    for filename, expected in report["outputs"].items():

        f = p.parent / filename

        require(
            f.exists(),
            f"Missing output: {filename}"
        )

        require(
            sha(f) == expected,
            f"SHA mismatch: {filename}"
        )

    print(
        f"PASS {p.name}"
        f" | {len(report['outputs'])} files"
    )

# ============================================================
# 3. Locked evaluation dimensions
# ============================================================

arms = [
    "no_llr",
    "f1",
    "encoder_h2",
    "raw_rgb",
    "raw_rgb_nir",
    "raw_rgb_re",
    "raw_msi"
]

dates = {
    "2023-05-25": 48,
    "2023-05-30": 48,
    "2023-06-06": 48,
    "2023-06-15": 12
}

seeds = list(range(5))

CM = [
    f"cm_{i}{j}"
    for i in range(3)
    for j in range(3)
]

print("\n[3] E1 OFFICIAL PER-IMAGE RECORDS")

frames = []
inventory = []

for arm in arms:

    arm_files = 0
    arm_images = 0

    for date, expected_images in dates.items():

        fold = "lodo_" + date

        for seed in seeds:

            p = (
                E1 / "test_metrics"
                / arm / fold
                / f"seed{seed}_none_per_image.csv"
            )

            require(
                p.exists(),
                f"Missing E1 result: {p}"
            )

            df = pd.read_csv(p)

            required_columns = [
                "arm", "fold", "seed", "tta",
                "name", "date"
            ] + CM

            require(
                set(required_columns).issubset(df.columns),
                f"Missing columns: {p.name}"
            )

            require(
                len(df) == expected_images,
                f"Unexpected image count: {p}"
            )

            require(
                df.arm.eq(arm).all(),
                f"Arm mismatch: {p}"
            )

            require(
                df.fold.eq(fold).all(),
                f"Fold mismatch: {p}"
            )

            require(
                df.seed.eq(seed).all(),
                f"Seed mismatch: {p}"
            )

            require(
                df.tta.eq("none").all(),
                f"TTA mismatch: {p}"
            )

            require(
                df.date.astype(str).eq(date).all(),
                f"Date mismatch: {p}"
            )

            require(
                not df.name.duplicated().any(),
                f"Duplicate images: {p}"
            )

            x = df[CM].to_numpy(dtype=np.float64)

            require(
                np.isfinite(x).all(),
                f"Non-finite confusion: {p}"
            )

            require(
                (x >= 0).all()
                and np.equal(x, np.floor(x)).all(),
                f"Invalid confusion counts: {p}"
            )

            cm = x.astype(np.int64).reshape(-1, 3, 3)

            valid_pixels = cm.sum(axis=(1, 2))

            require(
                (valid_pixels > 0).all()
                and (valid_pixels <= 600 * 600).all(),
                f"Unexpected pixel support: {p}"
            )

            part = seed * 4 + list(dates).index(date) + 1

            df["part"] = part

            df["valid_pixels"] = valid_pixels

            # Rows = GT classes, columns = predicted classes

            df["gt_bg_pixels"] = cm[:, 0, :].sum(axis=1)
            df["gt_crop_pixels"] = cm[:, 1, :].sum(axis=1)
            df["gt_weed_pixels"] = cm[:, 2, :].sum(axis=1)

            df["pred_weed_pixels"] = cm[:, :, 2].sum(axis=1)

            frames.append(df)

            inventory.append({
                "arm": arm,
                "fold": fold,
                "date": date,
                "seed": seed,
                "part": part,
                "images": len(df),
                "source": str(p),
                "sha256": sha(p)
            })

            arm_files += 1
            arm_images += len(df)

    print(
        f"PASS {arm:16s}"
        f" | {arm_files}/20 runs"
        f" | {arm_images}/780 images"
    )

semantic = pd.concat(
    frames,
    ignore_index=True
)

inventory = pd.DataFrame(inventory)

require(len(inventory) == 140, "Expected 140 runs")

require(
    len(semantic) == 5460,
    "Expected 5460 semantic records"
)

require(
    semantic.name.nunique() == 156,
    "Expected 156 unique test images"
)

# ============================================================
# 4. Verify identical GT support across all arms and seeds
# ============================================================

print("\n[4] GT SUPPORT CONSISTENCY")

key = ["arm", "fold", "seed", "name"]

require(
    not semantic.duplicated(key).any(),
    "Duplicate semantic keys"
)

require(
    semantic.groupby("name").size().eq(35).all(),
    "Each image must appear in 7 arms x 5 seeds"
)

for col in [
    "valid_pixels",
    "gt_bg_pixels",
    "gt_crop_pixels",
    "gt_weed_pixels"
]:

    require(
        semantic.groupby("name")[col].nunique().eq(1).all(),
        f"GT support differs: {col}"
    )

print("PASS identical GT pixel support")
print("PASS 156 unique images x 35 configurations")

support = (
    semantic.drop_duplicates("name")
    .groupby("date")
    .agg(
        images=("name", "nunique"),
        valid_pixels=("valid_pixels", "sum"),
        gt_crop_pixels=("gt_crop_pixels", "sum"),
        gt_weed_pixels=("gt_weed_pixels", "sum")
    )
)

support["weed_cover_pct"] = (
    100 * support.gt_weed_pixels
    / support.valid_pixels
)

print("\nGT SUPPORT BY DATE")

print(support.round(4).to_string())

# ============================================================
# 5. Load E9 primary object results
# ============================================================

print("\n[5] E9 OBJECT RESULTS")

object_path = (
    E9 / "seven_arm_analysis"
    / "E9_07_all_per_image.csv"
)

size_path = (
    E9 / "seven_arm_analysis"
    / "E9_07_all_per_image_size.csv"
)

objects = pd.read_csv(object_path)

sizes = pd.read_csv(size_path)

require(len(objects) == 10920, "Wrong object rows")

require(len(sizes) == 32760, "Wrong size-bin rows")

objects = objects[
    objects.threshold == 0.50
].copy()

sizes = sizes[
    sizes.threshold == 0.50
].copy()

require(len(objects) == 5460, "Wrong primary object rows")

require(len(sizes) == 16380, "Wrong primary size rows")

require(
    not objects.duplicated(key).any(),
    "Duplicate E9 object records"
)

require(
    objects.groupby("name").n_gt.nunique().eq(1).all(),
    "GT object count changed"
)

require(
    objects.groupby(["arm", "seed"])
    .n_gt.sum().eq(10029).all(),
    "Wrong GT object count"
)

require(
    (
        objects.n_pred - objects.n_gt
        == objects.count_error
    ).all(),
    "Count error inconsistent"
)

require(
    (
        objects.count_error.abs()
        == objects.abs_count_error
    ).all(),
    "Absolute count error inconsistent"
)

print("PASS 5460 primary object evaluations")
print("PASS 10029 GT objects per arm/seed")
print("PASS 16380 size-bin records")

# ============================================================
# 6. Pair semantic and object results
# ============================================================

print("\n[6] SEMANTIC-OBJECT PAIRING")

obj_cols = key + [
    "n_gt", "n_pred",
    "tp", "fp", "fn",
    "matched_iou_sum",
    "count_error",
    "abs_count_error",
    "crop_pixels_predicted_weed",
    "weed_pixels_predicted_crop"
]

paired = semantic.merge(
    objects[obj_cols],
    on=key,
    how="outer",
    validate="one_to_one",
    indicator=True
)

require(
    paired["_merge"].eq("both").all(),
    "Unmatched semantic-object records"
)

paired = paired.drop(columns="_merge")

require(
    len(paired) == 5460,
    "Wrong paired record count"
)

print("PASS 5460/5460 paired records")

# ============================================================
# 7. Preserve the documented E9 discrepancies
# ============================================================

audit_path = (
    E9 / "replay_audit"
    / "E9_05f_image_discrepancies.csv"
)

audit = pd.read_csv(audit_path)

require(
    len(audit) == 4,
    "Expected four documented discrepancies"
)

affected = {
    (str(r.arm), int(r.part), str(r.name))
    for r in audit.itertuples(index=False)
}

paired["replay_cm_discrepancy"] = [
    (str(a), int(p), str(n)) in affected
    for a, p, n in zip(
        paired.arm,
        paired.part,
        paired.name
    )
]

paired["excluded_sensitivity_image"] = (
    paired.name.isin(audit.name.unique())
)

require(
    paired.replay_cm_discrepancy.sum() == 4,
    "Discrepancy flags mismatch"
)

require(
    paired.excluded_sensitivity_image.sum() == 140,
    "Expected 4 images x 35 configurations"
)

print("PASS documented discrepant records: 4")
print("PASS common exclusion records: 140")

# ============================================================
# 8. Official mIoU reference tables
# ============================================================

print("\n[7] OFFICIAL E1 ACCURACY TABLES")

table_root = E1 / "official_report/tables"

references = {}

for filename in [
    "E1_all_runs_with_instance_recall.csv",
    "E1_macro_by_seed.csv",
    "E1_macro_mean.csv",
    "E1_macro_sd.csv",
    "E1_leave_one_date_out_by_seed.csv"
]:

    p = table_root / filename

    if not p.exists():

        print("MISSING:", filename)
        continue

    d = pd.read_csv(p)

    references[filename] = {
        "path": str(p),
        "sha256": sha(p),
        "rows": len(d),
        "columns": list(d.columns)
    }

    print("\nFILE:", filename)
    print("Rows:", len(d))
    print("Columns:", list(d.columns))

    print(d.head(2).to_string(index=False))

require(
    "E1_macro_by_seed.csv" in references,
    "Missing official macro-by-seed reference"
)

# ============================================================
# 9. Inspect existing cover-related evidence
# ============================================================

print("\n[8] EXISTING COVER METRICS")

cover_candidates = []

for p in (R / "improve").rglob("*.csv"):

    if any(
        token in p.name.lower()
        for token in [
            "cover_mae",
            "coverage_mae",
            "weed_cover",
            "cover_error"
        ]
    ):

        cover_candidates.append(str(p))

print("Existing cover CSVs:", len(cover_candidates))

for p in cover_candidates[:15]:
    print(" ", p)

# ============================================================
# 10. Save validated data
# ============================================================

inventory_file = OUT / "E10_01_E1_source_manifest.csv"

paired_file = OUT / "E10_01_paired_per_image.csv"

support_file = OUT / "E10_01_gt_support_by_date.csv"

inventory.to_csv(
    inventory_file,
    index=False
)

paired.to_csv(
    paired_file,
    index=False
)

support.to_csv(
    support_file
)

summary = {
    "status": "PASS",
    "repository_revision": revision,
    "arms": arms,
    "dates": dates,
    "seeds": seeds,
    "tta": "none",
    "semantic_source": "Official E1 confusion matrices",
    "object_source": "E7 and E9 object evaluation",
    "object_iou_threshold": 0.50,
    "runs": 140,
    "unique_images": 156,
    "paired_image_evaluations": 5460,
    "gt_objects_per_arm_seed": 10029,
    "documented_replay_discrepancies": 4,
    "sensitivity_excluded_images": sorted(
        audit.name.unique().tolist()
    ),
    "official_references": references,
    "existing_cover_candidates": cover_candidates,
    "outputs": {
        p.name: sha(p)
        for p in [
            inventory_file,
            paired_file,
            support_file
        ]
    },
    "elapsed_seconds": time.time() - t0
}

report_path = OUT / "E10_01_PASS.json"

report_path.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    )
)

print("\n" + "=" * 76)

print("Semantic runs:", len(inventory))
print("Paired image evaluations:", len(paired))
print("Unique images:", paired.name.nunique())
print("Arms:", paired.arm.nunique())
print("Seeds:", paired.seed.nunique())
print("Folds:", paired.fold.nunique())

print("\nOutput:", OUT)
print("Report:", report_path)

print(
    "Elapsed:",
    round(time.time() - t0, 1),
    "s"
)

print(
    "E10.01 INVENTORY PASS"
    " | 7 arms"
    " | 140 runs"
    " | 5460 paired image evaluations"
)