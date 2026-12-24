# ============================================================
# E12.01 | COMPONENT AREA SENSITIVITY INVENTORY
# ============================================================

from pathlib import Path
from collections import Counter
import hashlib
import json
import time
import ast
import zipfile
import subprocess
import shutil

import numpy as np
import pandas as pd
import torch

START = time.perf_counter()

WORK = Path("/kaggle/working")
REPO = WORK / "WeedsGalore_Ipr28"

E9 = WORK / "E9_evaluation"
E10 = WORK / "E10_evaluation"

OUT = WORK / "e12_checks/E12_01_inventory"
OUT.mkdir(parents=True, exist_ok=True)

ARMS = [
    "no_llr",
    "f1",
    "encoder_h2",
    "raw_rgb",
    "raw_rgb_nir",
    "raw_rgb_re",
    "raw_msi",
]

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

EXPECTED_E9_MANIFEST_SHA = (
    "910ce6573e92dac999491f07bcdd82897f6f4e5ecf63bfd6f157b7623fd15385"
)

EXPECTED_CHECKPOINT_SHA = (
    "390585ec88988ab81c24a83782ab55b0878d3b26c7fe9f9f2cbb531d6090b162"
)

EXPECTED_GT_SHA = (
    "11b9f9ead5a73f055275b5e3a837acfdb117b4165dd315d02667eba9ff60a470"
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

def find_files(root, pattern):
    root = Path(root)
    if not root.exists():
        return []
    return sorted(root.rglob(pattern))

def print_schema(path, n=1):

    table = pd.read_csv(path, nrows=n)

    print("\nFILE:", path)
    print("Columns:", table.columns.tolist())
    print(table.to_string(index=False))

def git_output(*args):

    result = subprocess.run(
        ["git", "-C", str(REPO), *args],
        text=True,
        capture_output=True
    )

    return result.stdout.strip()

print("=" * 76)
print("E12.01 | COMPONENT AREA SENSITIVITY INVENTORY")
print("=" * 76)

# ============================================================
# 1. Environment
# ============================================================

print("\n[1] ENVIRONMENT")

require(REPO.is_dir(), "Repository not found")

revision = git_output("rev-parse", "HEAD")

print("Repository:", REPO)
print("Revision:", revision)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():

    for i in range(torch.cuda.device_count()):

        print(
            f"GPU {i}:",
            torch.cuda.get_device_name(i)
        )

disk = shutil.disk_usage(WORK)

print(
    f"Working disk free: {disk.free / 2**30:.2f} GiB"
)

print("E9 exists:", E9.exists())
print("E10 exists:", E10.exists())

# ============================================================
# 2. Verified checkpoint inventory
# ============================================================

print("\n[2] VERIFIED E1 CHECKPOINTS")

checkpoint_manifest = (
    WORK / "e9_checks/E9_02_checkpoints"
    / "E9_02_verified_checkpoints.csv"
)

require(
    checkpoint_manifest.is_file(),
    "Missing E9.02 checkpoint manifest"
)

require(
    sha(checkpoint_manifest) == EXPECTED_CHECKPOINT_SHA,
    "Checkpoint manifest SHA mismatch"
)

ckpt = pd.read_csv(
    checkpoint_manifest
).fillna("")

require(len(ckpt) == 140, "Expected 140 checkpoints")

require(
    set(ckpt.arm) == set(ARMS),
    "Unexpected E1 arm coverage"
)

require(
    not ckpt.duplicated(
        ["arm", "fold", "seed"]
    ).any(),
    "Duplicate checkpoint records"
)

require(
    ckpt.checkpoint_sha256.eq(
        ckpt.expected_sha256
    ).all(),
    "Checkpoint reference mismatch"
)

ckpt["physical_exists"] = ckpt.checkpoint.map(
    lambda p: Path(p).is_file()
)

coverage = ckpt.groupby("arm").agg(
    checkpoints=("arm", "size"),
    folds=("fold", "nunique"),
    seeds=("seed", "nunique"),
    physical_files=("physical_exists", "sum"),
).loc[ARMS]

print(coverage.to_string())

require(
    coverage.checkpoints.eq(20).all()
    and coverage.folds.eq(4).all()
    and coverage.seeds.eq(5).all(),
    "Incomplete fold/seed coverage"
)

print("\nCheckpoint manifest SHA:", sha(checkpoint_manifest))

print(
    "Physical checkpoint paths:",
    int(ckpt.physical_exists.sum()),
    "/ 140"
)

# ============================================================
# 3. Locate E7 official evidence
# ============================================================

print("\n[3] E7 OFFICIAL EVIDENCE")

E7_BASE = REPO / "improve/E7"

require(E7_BASE.exists(), "Missing improve/E7")

matchers = find_files(
    E7_BASE,
    "e7_object_matching.py"
)

gt_files = find_files(
    E7_BASE,
    "E7_03_gt_weed_objects.csv"
)

gt_reports = find_files(
    E7_BASE,
    "E7_03_PASS.json"
)

e7_manifests = find_files(
    E7_BASE,
    "E7_06_E1_verified_masks.csv"
)

e7_stats = find_files(
    E7_BASE,
    "E7_08_metrics_by_seed.csv"
)

for label, paths in [
    ("Matcher", matchers),
    ("GT CSV", gt_files),
    ("GT report", gt_reports),
    ("E7 mask manifest", e7_manifests),
    ("E7 statistics", e7_stats),
]:

    print(f"\n{label}: {len(paths)}")

    for p in paths[:5]:
        print(" ", p)

require(len(matchers) >= 1, "Official matcher unavailable")
require(len(gt_files) >= 1, "GT CSV unavailable")

# ============================================================
# 4. GT verification including CRLF recovery
# ============================================================

print("\n[4] GROUND TRUTH VERIFICATION")

gt_path = gt_files[0]

raw = gt_path.read_bytes()

gt_original_sha = hashlib.sha256(raw).hexdigest()

normalized = (
    raw.replace(b"\r\n", b"\n")
       .replace(b"\n", b"\r\n")
)

normalized_sha = hashlib.sha256(
    normalized
).hexdigest()

if gt_original_sha == EXPECTED_GT_SHA:

    verified_gt = gt_path
    gt_method = "original"

elif normalized_sha == EXPECTED_GT_SHA:

    verified_gt = OUT / "E12_01_verified_GT.csv"
    verified_gt.write_bytes(normalized)

    gt_method = "CRLF_recovery"

else:

    raise RuntimeError(
        "GT differs from official E7 reference "
        "beyond line-ending normalization"
    )

require(
    sha(verified_gt) == EXPECTED_GT_SHA,
    "Recovered GT checksum mismatch"
)

gt = pd.read_csv(verified_gt)

print("GT source:", gt_path)
print("Verified GT:", verified_gt)
print("Recovery method:", gt_method)
print("SHA-256:", sha(verified_gt))
print("Rows:", len(gt))
print("Columns:", gt.columns.tolist())

print(gt.head(3).to_string(index=False))

require(len(gt) == 10029, "Expected 10029 GT objects")

image_col = next(
    (
        c for c in [
            "name", "image_name", "image_id", "image"
        ] if c in gt.columns
    ),
    None
)

if image_col:

    print("Unique images:", gt[image_col].nunique())

    require(
        gt[image_col].nunique() == 156,
        "GT image count mismatch"
    )

if "fold" in gt.columns:

    print("\nGT objects per fold")
    print(gt.groupby("fold").size().to_string())

for col in ["size_bin", "size", "size_group"]:

    if col in gt.columns:

        print("\nGT size distribution")
        print(gt[col].value_counts().to_string())
        break

for col in ["area", "area_px", "n_pixels"]:

    if col in gt.columns:

        print("\nGT AREA SUPPORT")

        for threshold in [1, 3, 5, 10, 45, 147]:

            print(
                f"GT area < {threshold:3d}:",
                int((gt[col] < threshold).sum())
            )

        break

print("PASS 10029 official GT objects")

# ============================================================
# 5. E9 audited mask inventory
# ============================================================

print("\n[5] E9 AUDITED MASKS")

e9_manifest = (
    E9 / "replay_audit/E9_05f_audited_masks.csv"
)

require(
    e9_manifest.is_file(),
    "Missing E9 audited mask manifest"
)

require(
    sha(e9_manifest) == EXPECTED_E9_MANIFEST_SHA,
    "E9 audited mask manifest SHA mismatch"
)

e9_masks = pd.read_csv(e9_manifest)

print("Manifest:", e9_manifest)
print("Rows:", len(e9_masks))
print("Columns:", e9_masks.columns.tolist())

print(e9_masks.head(1).to_string(index=False))

require(
    set(e9_masks.arm) == set(E9_ARMS),
    "Unexpected E9 arm coverage"
)

print("\nE9 records by arm")
print(e9_masks.groupby("arm").size().to_string())

# ============================================================
# 6. E7 mask inventory
# ============================================================

print("\n[6] E7 PREDICTION MANIFEST")

e7_mask_path = None

if e7_manifests:

    e7_mask_path = e7_manifests[0]

    e7_masks = pd.read_csv(e7_mask_path)

    print("Manifest:", e7_mask_path)
    print("Rows:", len(e7_masks))
    print("Columns:", e7_masks.columns.tolist())

    print(e7_masks.head(1).to_string(index=False))

    if "arm" in e7_masks.columns:

        print("\nE7 records by arm")
        print(e7_masks.groupby("arm").size().to_string())

else:

    print("E7 CSV manifest not found")

# ============================================================
# 7. Physical mask discovery
# ============================================================

print("\n[7] PHYSICAL PREDICTION FILES")

search_roots = [
    E7_BASE,
    E9,
    WORK / "E7_evaluation",
    WORK / "e9_checks",
]

extensions = {
    ".npz", ".npy", ".png", ".tif", ".tiff"
}

mask_candidates = []

for root in search_roots:

    if not root.exists():
        continue

    files = [
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in extensions
    ]

    counts = Counter(
        p.suffix.lower() for p in files
    )

    print("\nROOT:", root)
    print("File counts:", dict(counts))

    for p in files:

        mask_candidates.append({
            "root": str(root),
            "path": str(p),
            "filename": p.name,
            "extension": p.suffix.lower(),
            "bytes": p.stat().st_size,
        })

    for p in files[:5]:

        print(
            " ",
            p.relative_to(root),
            f"| {p.stat().st_size / 1024:.1f} KiB"
        )

physical = pd.DataFrame(
    mask_candidates,
    columns=[
        "root", "path", "filename",
        "extension", "bytes"
    ]
)

if len(physical):

    physical = physical.drop_duplicates("path")

    print("\nPHYSICAL FILE SUMMARY")

    print(
        physical.groupby(
            ["root", "extension"]
        ).agg(
            files=("path", "size"),
            bytes=("bytes", "sum")
        ).to_string()
    )

# ============================================================
# 8. Inspect NPZ structure
# ============================================================

print("\n[8] NPZ ARRAY STRUCTURE")

npz_inventory = []

for root in search_roots:

    if not root.exists():
        continue

    candidates = sorted(root.rglob("*.npz"))

    print("\nROOT:", root)
    print("NPZ files:", len(candidates))

    for p in candidates[:2]:

        print("\nNPZ:", p)

        try:

            with np.load(
                p, allow_pickle=False
            ) as archive:

                keys = list(archive.files)

                print("Keys:", keys[:20])
                print("Total keys:", len(keys))

                arrays = []

                for key in keys[:8]:

                    try:

                        arr = archive[key]

                        description = {
                            "key": key,
                            "shape": list(arr.shape),
                            "dtype": str(arr.dtype),
                        }

                        print(
                            f"  {key}: "
                            f"shape={arr.shape}, "
                            f"dtype={arr.dtype}"
                        )

                        if (
                            arr.size > 0
                            and arr.dtype.kind in "biuf"
                        ):

                            sample = arr.reshape(-1)[:360000]

                            values = np.unique(sample)

                            print(
                                "    Sample values:",
                                values[:15].tolist()
                            )

                        elif arr.dtype.kind in "SU":

                            print(
                                "    Examples:",
                                arr.reshape(-1)[:3].tolist()
                            )

                        arrays.append(description)

                    except Exception as exc:

                        print(
                            f"  {key}: inspection skipped:",
                            str(exc)[:200]
                        )

                npz_inventory.append({
                    "path": str(p),
                    "keys": keys[:20],
                    "arrays": arrays,
                })

        except Exception as exc:

            print("NPZ inspection error:", exc)

# ============================================================
# 9. Inspect potential ZIP archives
# ============================================================

print("\n[9] E7/E9 ARCHIVE INVENTORY")

archive_candidates = []

for root in [
    E7_BASE,
    E9,
    WORK / "E7_evaluation",
]:

    if root.exists():
        archive_candidates.extend(root.rglob("*.zip"))

archive_candidates.extend(WORK.glob("*E7*.zip"))
archive_candidates.extend(WORK.glob("*E9*.zip"))

archives = []

for p in sorted(set(archive_candidates)):

    try:

        with zipfile.ZipFile(p) as archive:

            names = archive.namelist()

            masks = [
                n for n in names
                if n.lower().endswith(
                    (".npz", ".npy", ".png")
                )
            ]

            print("\nZIP:", p)
            print("Members:", len(names))
            print("Potential mask files:", len(masks))

            for n in masks[:3]:
                print(" ", n)

            archives.append({
                "path": str(p),
                "members": len(names),
                "potential_masks": len(masks),
            })

    except Exception as exc:

        print("Archive inspection error:", p, exc)

# ============================================================
# 10. Official object matcher inspection
# ============================================================

print("\n[10] OFFICIAL E7 MATCHER")

matcher = matchers[0]

matcher_source = matcher.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(matcher_source)

print("File:", matcher)
print("SHA-256:", sha(matcher))

print("\nFUNCTION SIGNATURES")

for node in tree.body:

    if isinstance(
        node, (ast.FunctionDef, ast.AsyncFunctionDef)
    ):

        print(
            f"  {node.lineno:4d} | "
            f"{node.name}({ast.unparse(node.args)})"
        )

print("\nCOMPONENT AND MATCHING REFERENCES")

keywords = [
    "connectedcomponents",
    "connectivity",
    "min_area",
    "min_size",
    "threshold",
    "linear_sum_assignment",
    "label(",
    "area >",
    "area <",
    "45",
    "147",
    "weed_class",
]

hits = []

for i, line in enumerate(
    matcher_source.splitlines(), 1
):

    if any(
        word in line.lower()
        for word in keywords
    ):
        hits.append((i, line))

for i, line in hits[:70]:
    print(f"{i:4d} | {line}")

# ============================================================
# 11. E9 evaluation source
# ============================================================

print("\n[11] E9 OBJECT EVALUATION SOURCE")

evaluation_script = (
    E9 / "objects/e9_06b_object_evaluation_fixed.py"
)

require(
    evaluation_script.is_file(),
    "Missing E9.06b fixed script"
)

eval_source = evaluation_script.read_text(
    encoding="utf-8"
)

eval_tree = ast.parse(eval_source)

print("Script:", evaluation_script)
print("SHA-256:", sha(evaluation_script))

print("\nFUNCTION SIGNATURES")

for node in eval_tree.body:

    if isinstance(node, ast.FunctionDef):

        print(
            f"  {node.lineno:4d} | "
            f"{node.name}({ast.unparse(node.args)})"
        )

keywords = [
    "matcher.",
    "np.load",
    "npz",
    "pred_mask",
    "pred_weed",
    "label(",
    "connectedcomponents",
    "load_gt",
    "gt_mask",
    "gt_instance",
    "thresholds",
    "match_",
    "extract_",
    "component",
]

print("\nMASK LOADING AND MATCHING REFERENCES")

hits = []

for i, line in enumerate(
    eval_source.splitlines(), 1
):

    if any(
        word in line.lower()
        for word in keywords
    ):
        hits.append((i, line))

for i, line in hits[:90]:
    print(f"{i:4d} | {line}")

# ============================================================
# 12. E9 and E10 reference evidence
# ============================================================

print("\n[12] REFERENCE REPORTS")

reference_reports = [
    E9 / "objects/E9_06b_PASS.json",
    E9 / "seven_arm_analysis/E9_07_PASS.json",
    E9 / "paired_statistics/E9_08_PASS.json",
    E10 / "agricultural_metrics/E10_03_PASS.json",
    E10 / "paired_statistics/E10_04_PASS.json",
]

reference_info = []

for p in reference_reports:

    require(p.is_file(), f"Missing report: {p}")

    report = read_json(p)

    print("\nREPORT:", p.name)
    print("Status:", report.get("status"))
    print("Keys:", list(report.keys()))

    outputs = report.get("outputs", {})

    if isinstance(outputs, dict):

        for key, item in outputs.items():

            if isinstance(item, dict):

                file_path = item.get("path", "")

                print(
                    " ",
                    key,
                    "|",
                    Path(file_path).name
                )

            else:

                print(" ", key, "|", str(item)[:120])

    reference_info.append({
        "path": str(p),
        "sha256": sha(p),
        "status": report.get("status"),
    })

# ============================================================
# 13. E9 table schemas
# ============================================================

print("\n[13] SEVEN-ARM REFERENCE TABLES")

analysis_dir = E9 / "seven_arm_analysis"

csv_files = sorted(analysis_dir.glob("*.csv"))

for p in csv_files:

    header = pd.read_csv(p, nrows=0)

    print("\n", p.name)
    print("Columns:", header.columns.tolist())

# ============================================================
# 14. Save inventory
# ============================================================

print("\n[14] SAVE INVENTORY")

physical_path = OUT / "E12_01_physical_candidates.csv"

physical.to_csv(
    physical_path,
    index=False
)

coverage_path = OUT / "E12_01_checkpoint_coverage.csv"

coverage.to_csv(coverage_path)

report = {
    "status": "INVENTORY_COMPLETE",
    "experiment": "E12.01",
    "repository": str(REPO),
    "revision": revision,
    "arms": ARMS,
    "area_thresholds_px": [0, 3, 5, 10],
    "iou_thresholds": [0.50, 0.25],
    "checkpoint_manifest": str(checkpoint_manifest),
    "checkpoint_manifest_sha256": sha(
        checkpoint_manifest
    ),
    "checkpoint_records": len(ckpt),
    "physical_checkpoint_paths": int(
        ckpt.physical_exists.sum()
    ),
    "gt_csv": str(verified_gt),
    "gt_sha256": sha(verified_gt),
    "gt_objects": len(gt),
    "gt_recovery_method": gt_method,
    "matcher": str(matcher),
    "matcher_sha256": sha(matcher),
    "e9_evaluation_script": str(evaluation_script),
    "e9_evaluation_script_sha256": sha(
        evaluation_script
    ),
    "e9_mask_manifest": str(e9_manifest),
    "e9_mask_manifest_sha256": sha(e9_manifest),
    "e7_mask_manifest": (
        str(e7_mask_path)
        if e7_mask_path else None
    ),
    "physical_candidates": str(physical_path),
    "physical_candidates_sha256": sha(physical_path),
    "checkpoint_coverage": str(coverage_path),
    "checkpoint_coverage_sha256": sha(coverage_path),
    "npz_samples": npz_inventory,
    "archives": archives,
    "reference_reports": reference_info,
    "mask_content_verification": "pending",
    "available_disk_GiB": disk.free / 2**30,
    "elapsed_s": time.perf_counter() - START,
}

report_path = OUT / "E12_01_inventory.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 76)
print("FINAL INVENTORY")
print("=" * 76)

print("Checkpoint records:", len(ckpt))
print(
    "Physical checkpoints:",
    int(ckpt.physical_exists.sum())
)
print("Official GT objects:", len(gt))
print("Official matcher:", matcher.name)
print("E7 manifest found:", bool(e7_mask_path))
print("E9 audited mask records:", len(e9_masks))

print(
    "NPZ candidates:",
    int(physical.extension.eq(".npz").sum())
)

print("Reference reports:", len(reference_info))
print("Area thresholds: 0, 3, 5, 10 pixels")
print("IoU thresholds: 0.50, 0.25")

print("Report:", report_path)
print("SHA-256:", sha(report_path))
print(f"Elapsed: {time.perf_counter()-START:.1f} s")

print(
    "E12.01 INVENTORY COMPLETE | "
    "7 arms | 140 checkpoint records | "
    "10029 GT objects"
)