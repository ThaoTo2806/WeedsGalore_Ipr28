# ============================================================
# E12.03 | VERIFIED MASK RECOVERY AND CONTENT AUDIT
# ============================================================

from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import json
import time

import numpy as np
import pandas as pd

START = time.perf_counter()

WORK = Path("/kaggle/working")

OUT = WORK / "E12_evaluation/mask_audit"
OUT.mkdir(parents=True, exist_ok=True)

PROTOCOL_PATH = (
    WORK / "e12_checks/E12_02_protocol"
    / "E12_02_protocol.json"
)

EXPECTED_PROTOCOL_SHA = (
    "5916efc346c338b3c62acc8e6e830d52618a2b34e1e0ab2396fbc9cb044528b3"
)

E7_ARMS = [
    "no_llr",
    "f1",
    "raw_rgb",
    "raw_msi",
]

E9_ARMS = [
    "encoder_h2",
    "raw_rgb_nir",
    "raw_rgb_re",
]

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
print("E12.03 | VERIFIED MASK RECOVERY AND CONTENT AUDIT")
print("=" * 76)

# ============================================================
# 1. Verify protocol
# ============================================================

print("\n[1] PROTOCOL VERIFICATION")

require(
    sha(PROTOCOL_PATH) == EXPECTED_PROTOCOL_SHA,
    "E12.02 protocol SHA mismatch"
)

protocol = read_json(PROTOCOL_PATH)

require(
    protocol["status"] == "LOCKED",
    "Protocol not locked"
)

require(
    protocol["area_thresholds_px"] == [0, 3, 5, 10],
    "Unexpected area thresholds"
)

require(
    protocol["connectivity"] == 8,
    "Unexpected connectivity"
)

require(
    protocol["ground_truth_filtered"] is False,
    "GT filtering must be disabled"
)

ARMS = protocol["arms"]

for path_key, hash_key in [
    ("inventory", "inventory_sha256"),
    ("gt_csv", "gt_sha256"),
    ("matcher", "matcher_sha256"),
    ("component_filter", "component_filter_sha256"),
    ("checkpoint_manifest", "checkpoint_manifest_sha256"),
    ("e9_evaluation_script", "e9_evaluation_script_sha256"),
]:

    p = Path(protocol[path_key])

    require(
        p.is_file() and sha(p) == protocol[hash_key],
        f"Dependency mismatch: {p}"
    )

    print("PASS", p.name)

inventory = read_json(protocol["inventory"])

# ============================================================
# 2. Official checkpoint references
# ============================================================

print("\n[2] CHECKPOINT REFERENCES")

ckpt = pd.read_csv(
    protocol["checkpoint_manifest"]
).fillna("")

require(len(ckpt) == 140, "Expected 140 checkpoints")

require(
    not ckpt.duplicated(
        ["arm", "fold", "seed"]
    ).any(),
    "Duplicate checkpoint"
)

require(
    ckpt.checkpoint_sha256.eq(
        ckpt.expected_sha256
    ).all(),
    "Checkpoint reference mismatch"
)

ckpt_index = {
    (row.arm, row.fold, int(row.seed)): row
    for row in ckpt.itertuples(index=False)
}

print("PASS 140 E1 checkpoint references")

# ============================================================
# 3. Official GT image support
# ============================================================

print("\n[3] GROUND-TRUTH SUPPORT")

gt = pd.read_csv(protocol["gt_csv"])

require(len(gt) == 10029, "Expected 10029 GT objects")

require(
    gt.image_id.nunique() == 156,
    "Expected 156 images"
)

gt_names = {
    fold: set(group.image_id.astype(str))
    for fold, group in gt.groupby("fold")
}

expected_fold_images = {
    "lodo_2023-05-25": 48,
    "lodo_2023-05-30": 48,
    "lodo_2023-06-06": 48,
    "lodo_2023-06-15": 12,
}

for fold, expected in expected_fold_images.items():

    require(
        fold in gt_names,
        f"Missing GT fold: {fold}"
    )

    require(
        len(gt_names[fold]) == expected,
        f"Unexpected GT image count: {fold}"
    )

    print(
        f"PASS {fold} | "
        f"{len(gt_names[fold])} images"
    )

# ============================================================
# 4. Load E7 and E9 mask manifests
# ============================================================

print("\n[4] MASK MANIFESTS")

records = []

for source in ["E7", "E9"]:

    info = protocol["mask_manifests"][source]

    path = Path(info["path"])

    require(
        sha(path) == info["sha256"],
        f"{source} manifest checksum mismatch"
    )

    table = pd.read_csv(path).fillna("")

    expected_arms = (
        E7_ARMS if source == "E7" else E9_ARMS
    )

    expected_rows = 80 if source == "E7" else 60

    require(
        len(table) == expected_rows,
        f"{source}: wrong row count"
    )

    require(
        set(table.arm) == set(expected_arms),
        f"{source}: wrong arm coverage"
    )

    if source == "E7":

        require(
            table.experiment.eq("E1").all(),
            "E7 manifest contains non-E1 predictions"
        )

    for row in table.itertuples(index=False):

        key = (row.arm, row.fold, int(row.seed))

        require(
            key in ckpt_index,
            f"Unknown checkpoint: {key}"
        )

        reference = ckpt_index[key]

        require(
            row.checkpoint_sha256
            == reference.checkpoint_sha256,
            f"Checkpoint SHA mismatch: {key}"
        )

        require(
            int(row.part) == int(reference.part),
            f"Part mismatch: {key}"
        )

        require(
            str(row.tta).lower() == "none",
            f"Unexpected TTA: {key}"
        )

        require(
            int(row.images)
            == expected_fold_images[row.fold],
            f"Image count mismatch: {key}"
        )

        if source == "E7":

            original_path = row.masks
            expected_sha = row.masks_sha256
            mismatch_count = 0
            replay_status = "E7_REFERENCE"

        else:

            original_path = row.mask_path
            expected_sha = row.mask_sha256

            mismatch_count = int(
                row.mismatched_confusions
            )

            replay_status = str(row.status)

        records.append({
            "source": source,
            "experiment": "E1",
            "arm": row.arm,
            "part": int(row.part),
            "fold": row.fold,
            "seed": int(row.seed),
            "tta": "none",
            "images": int(row.images),
            "checkpoint_sha256": row.checkpoint_sha256,
            "original_mask_path": str(original_path),
            "mask_sha256": str(expected_sha),
            "mismatched_confusions": mismatch_count,
            "replay_status": replay_status,
        })

    print(
        f"PASS {source} | "
        f"{len(table)} mask records"
    )

manifest = pd.DataFrame(records)

require(len(manifest) == 140, "Expected 140 mask records")

require(
    not manifest.duplicated(
        ["arm", "fold", "seed"]
    ).any(),
    "Duplicate mask records"
)

require(
    manifest.images.sum() == 5460,
    "Expected 5460 image evaluations"
)

require(
    manifest.mismatched_confusions.sum() == 4,
    "Historical discrepancy count changed"
)

print("PASS combined manifest: 140 records")
print("PASS expected image evaluations: 5460")
print("PASS four documented E9 discrepancies retained")

# ============================================================
# 5. Index physical NPZ candidates
# ============================================================

print("\n[5] PHYSICAL NPZ INDEX")

physical_path = Path(inventory["physical_candidates"])

require(
    sha(physical_path)
    == inventory["physical_candidates_sha256"],
    "Physical inventory checksum mismatch"
)

physical = pd.read_csv(physical_path)

physical = physical.loc[
    physical.extension.str.lower().eq(".npz")
].copy()

by_name = defaultdict(list)

all_candidates = set()

for item in physical.itertuples(index=False):

    p = Path(item.path)

    if p.is_file():

        by_name[p.name].append(p)
        all_candidates.add(p)

# Add direct paths and current E7/E9 locations.

search_roots = [
    Path(inventory["repository"]) / "improve/E7",
    WORK / "E7_evaluation",
    WORK / "E9_evaluation/test_predictions/masks",
]

for root in search_roots:

    if not root.exists():
        continue

    for p in root.rglob("*.npz"):

        if p not in all_candidates:

            all_candidates.add(p)
            by_name[p.name].append(p)

print("Unique NPZ candidate files:", len(all_candidates))

# Cache SHA values so every physical file is read once for hashing.

sha_cache = {}

def cached_sha(path):

    key = str(path)

    if key not in sha_cache:
        sha_cache[key] = sha(path)

    return sha_cache[key]

by_hash = defaultdict(list)

for p in sorted(all_candidates):

    by_hash[cached_sha(p)].append(p)

print("Distinct NPZ hashes:", len(by_hash))

# ============================================================
# 6. Recover exact mask paths
# ============================================================

print("\n[6] EXACT MASK RECOVERY")

recovered = []
missing = []

manifest = manifest.sort_values(
    ["part", "arm"]
).reset_index(drop=True)

for row in manifest.itertuples(index=False):

    original = Path(row.original_mask_path)

    candidates = []

    if original.is_file():
        candidates.append(original)

    candidates.extend(
        by_name.get(original.name, [])
    )

    candidates.extend(
        by_hash.get(row.mask_sha256, [])
    )

    candidates = list(dict.fromkeys(candidates))

    matches = [
        p for p in candidates
        if p.is_file()
        and cached_sha(p) == row.mask_sha256
    ]

    if not matches:

        missing.append({
            **row._asdict(),
            "candidate_count": len(candidates),
            "reason": "NO_SHA_MATCH",
        })

        continue

    # Prefer direct path, then expected experiment location.

    preferred = sorted(
        matches,
        key=lambda p: (
            p != original,
            "historical" in str(p).lower(),
            "smoke" in str(p).lower(),
            len(str(p)),
        )
    )[0]

    recovered.append({
        **row._asdict(),
        "mask_path": str(preferred),
        "matching_copies": len(matches),
        "path_relocated": preferred != original,
        "sha_verified": True,
    })

recovered = pd.DataFrame(recovered)

missing_path = OUT / "E12_03_missing_masks.csv"

pd.DataFrame(
    missing,
    columns=list(manifest.columns)
    + ["candidate_count", "reason"]
).to_csv(
    missing_path,
    index=False
)

print("Recovered:", len(recovered), "/ 140")
print("Missing:", len(missing))

if len(recovered):

    print(
        recovered.groupby("source").agg(
            masks=("arm", "size"),
            images=("images", "sum"),
            relocated=("path_relocated", "sum")
        ).to_string()
    )

if missing:

    print("\nMISSING MASKS")

    print(
        pd.DataFrame(missing)[[
            "source",
            "arm",
            "part",
            "fold",
            "seed",
            "reason"
        ]].to_string(index=False)
    )

    recovered.to_csv(
        OUT / "E12_03_partial_recovery.csv",
        index=False
    )

    raise RuntimeError(
        f"{len(missing)} mask sets missing. "
        "Review recovery report before inference."
    )

require(
    recovered.sha_verified.all(),
    "Unverified masks found"
)

print("PASS 140/140 NPZ hashes")

# ============================================================
# 7. Verify every mask array
# ============================================================

print("\n[7] MASK CONTENT VALIDATION")

image_rows = []
set_rows = []

dtype_counter = Counter()

total_pixels = 0

for idx, row in enumerate(
    recovered.itertuples(index=False), 1
):

    p = Path(row.mask_path)

    expected_names = gt_names[row.fold]

    fold_pixels = 0
    fold_weed_pixels = 0
    fold_crop_pixels = 0

    with np.load(p, allow_pickle=False) as archive:

        require(
            len(archive.files) == row.images,
            f"Wrong NPZ key count: {p.name}"
        )

        require(
            len(set(archive.files))
            == len(archive.files),
            f"Duplicate NPZ keys: {p.name}"
        )

        require(
            set(archive.files) == expected_names,
            f"Image ID mismatch: {p.name}"
        )

        for name in sorted(archive.files):

            pred = archive[name]

            require(
                pred.shape == (600, 600),
                f"{p.name}: invalid shape {pred.shape}"
            )

            require(
                np.issubdtype(pred.dtype, np.integer),
                f"{p.name}: non-integer prediction {pred.dtype}"
            )

            require(
                pred.min() >= 0 and pred.max() <= 2,
                f"{p.name}: invalid class labels"
            )

            counts = np.bincount(
                pred.ravel(),
                minlength=3
            )

            require(
                counts.sum() == 360000,
                f"{name}: pixel count mismatch"
            )

            dtype_counter[str(pred.dtype)] += 1

            fold_pixels += int(pred.size)
            fold_weed_pixels += int(counts[2])
            fold_crop_pixels += int(counts[1])

            image_rows.append({
                "source": row.source,
                "arm": row.arm,
                "part": int(row.part),
                "fold": row.fold,
                "seed": int(row.seed),
                "name": name,
                "height": int(pred.shape[0]),
                "width": int(pred.shape[1]),
                "dtype": str(pred.dtype),
                "background_pixels": int(counts[0]),
                "crop_pixels": int(counts[1]),
                "weed_pixels": int(counts[2]),
                "mask_sha256": row.mask_sha256,
            })

    total_pixels += fold_pixels

    set_rows.append({
        "source": row.source,
        "arm": row.arm,
        "part": int(row.part),
        "fold": row.fold,
        "seed": int(row.seed),
        "images": int(row.images),
        "pixels": fold_pixels,
        "predicted_crop_pixels": fold_crop_pixels,
        "predicted_weed_pixels": fold_weed_pixels,
        "content_verified": True,
    })

    if idx % 7 == 0:

        print(
            f"[{idx:03d}/140] "
            f"part {row.part:02d} | "
            f"{row.fold} | "
            f"seed {row.seed} | "
            f"7/7 mask sets verified",
            flush=True
        )

images = pd.DataFrame(image_rows)
sets = pd.DataFrame(set_rows)

# ============================================================
# 8. Complete image coverage
# ============================================================

print("\n" + "=" * 76)
print("[8] COMPLETE IMAGE COVERAGE")
print("=" * 76)

require(len(images) == 5460, "Incomplete image coverage")

require(
    images.name.nunique() == 156,
    "Expected 156 unique image IDs"
)

require(
    not images.duplicated(
        ["arm", "seed", "name"]
    ).any(),
    "Duplicate arm-seed-image records"
)

require(
    images.groupby(
        ["arm", "seed"]
    ).size().eq(156).all(),
    "Expected 156 images per arm-seed"
)

require(
    images.groupby("name").size().eq(35).all(),
    "Expected 35 evaluations per image"
)

require(
    total_pixels == 5460 * 600 * 600,
    "Unexpected total pixel count"
)

coverage = recovered.groupby("arm").agg(
    checkpoints=("arm", "size"),
    folds=("fold", "nunique"),
    seeds=("seed", "nunique"),
    images=("images", "sum"),
    relocated_paths=("path_relocated", "sum"),
    discrepancies=("mismatched_confusions", "sum"),
).loc[ARMS]

require(
    coverage.checkpoints.eq(20).all()
    and coverage.folds.eq(4).all()
    and coverage.seeds.eq(5).all()
    and coverage.images.eq(780).all(),
    "Incomplete coverage by arm"
)

print(coverage.to_string())

print("\nImage dtype:", dict(dtype_counter))
print("Total prediction pixels:", f"{total_pixels:,}")
print("Unique images:", images.name.nunique())

# ============================================================
# 9. Preserve historical discrepancy metadata
# ============================================================

print("\n[9] HISTORICAL REPLAY DISCREPANCIES")

discrepant = recovered.loc[
    recovered.mismatched_confusions.gt(0)
].copy()

print(
    discrepant[[
        "arm",
        "part",
        "fold",
        "seed",
        "mismatched_confusions",
        "replay_status",
    ]].to_string(index=False)
)

require(
    len(discrepant) == 4,
    "Expected four discrepant checkpoint sets"
)

excluded_images = [
    "2023-05-30_0649",
    "2023-06-06_0670",
    "2023-06-15_0169",
    "2023-06-15_0728",
]

e9_analysis_path = next(
    Path(item["path"])
    for item in protocol["reference_reports"]
    if Path(item["path"]).name == "E9_07_PASS.json"
)

e9_analysis = read_json(e9_analysis_path)

require(
    e9_analysis["status"] == "PASS",
    "E9.07 not passed"
)

require(
    set(e9_analysis["excluded_images"])
    == set(excluded_images),
    "Historical exclusion list mismatch"
)

images["excluded_in_sensitivity"] = (
    images.name.isin(excluded_images)
)

require(
    images.excluded_in_sensitivity.sum() == 140,
    "Expected 140 common exclusion records"
)

reduced_gt = gt.loc[
    ~gt.image_id.isin(excluded_images)
]

require(
    len(reduced_gt) == 9695,
    "Reduced GT support mismatch"
)

print("PASS primary images: 156")
print("PASS sensitivity images: 152")
print("PASS primary GT: 10029")
print("PASS sensitivity GT: 9695")

# ============================================================
# 10. Export verified evidence
# ============================================================

print("\n[10] EXPORT VERIFIED MANIFEST")

tables = {
    "verified_masks": recovered,
    "image_inventory": images,
    "checkpoint_inventory": sets,
    "coverage_by_arm": coverage.reset_index(),
    "historical_discrepancies": discrepant,
}

outputs = {}

for key, table in tables.items():

    path = OUT / f"E12_03_{key}.csv"

    table.to_csv(path, index=False)

    outputs[key] = {
        "path": str(path),
        "sha256": sha(path),
        "rows": len(table),
    }

report = {
    "status": "PASS",
    "experiment": "E12.03",
    "protocol": str(PROTOCOL_PATH),
    "protocol_sha256": sha(PROTOCOL_PATH),
    "arms": ARMS,
    "verified_mask_sets": len(recovered),
    "E7_sets": int(recovered.source.eq("E7").sum()),
    "E9_sets": int(recovered.source.eq("E9").sum()),
    "unique_images": int(images.name.nunique()),
    "image_evaluations": len(images),
    "total_prediction_pixels": int(total_pixels),
    "dtype_counts": dict(dtype_counter),
    "historical_discrepancies": 4,
    "excluded_images": excluded_images,
    "primary_gt": 10029,
    "sensitivity_gt": 9695,
    "inference_required": False,
    "training_required": False,
    "mask_hashes_verified": True,
    "mask_contents_verified": True,
    "outputs": outputs,
    "elapsed_s": time.perf_counter() - START,
}

report_path = OUT / "E12_03_PASS.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 76)
print("FINAL MASK VERIFICATION")
print("=" * 76)

print("E7 verified sets:", report["E7_sets"])
print("E9 verified sets:", report["E9_sets"])
print("Total mask sets:", len(recovered))
print("Image evaluations:", len(images))
print("Unique images:", images.name.nunique())
print("Historical discrepancies retained: 4")
print("Inference required: NO")
print("Training required: NO")

print(
    "Manifest:",
    outputs["verified_masks"]["path"]
)

print("Report:", report_path)
print("SHA-256:", sha(report_path))

print(
    f"Elapsed: {time.perf_counter()-START:.2f} s"
)

print(
    "E12.03 MASK PASS | "
    "140 verified sets | "
    "5460 image evaluations | "
    "no inference required"
)