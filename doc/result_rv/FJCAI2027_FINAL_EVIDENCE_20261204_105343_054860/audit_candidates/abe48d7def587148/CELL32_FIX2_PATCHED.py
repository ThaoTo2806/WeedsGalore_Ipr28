# ============================================================
# CELL 32 — FINAL MASTER RESULTS
# FJCAI2027 — WEEDSGALORE LLR EXPERIMENTS
#
# 25 SEGFORMER CHECKPOINTS + 1 DEEPLABV3PLUS
# 52 TEST EVALUATIONS
# 112 SEGMENTATION BOOTSTRAP RESULTS
# 48 SIZE-RECALL BOOTSTRAP RESULTS
#
# WORKING + INPUT EVIDENCE RECOVERY
# NO TRAINING / NO INFERENCE / NO NEW BOOTSTRAP
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
from contextlib import ExitStack
import hashlib
import json
import zipfile
import shutil
import time
import io

import numpy as np
import pandas as pd

START = time.perf_counter()

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

REPO = WORK / "WeedsGalore_Ipr28"
ROOT = REPO / "results/llr_extension"

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = ROOT / f"final_master_results_{STAMP}"
OUT.mkdir(parents=True, exist_ok=False)

REPORT = OUT / "cell32_final_report.json"

ARMS = [
    "B2_NO_LLR",
    "B2_ENCODER_H2",
    "B2_F1_LLR",
    "B2_RAW_RGB",
    "B2_RAW_LLR",
]

RAW = "B2_RAW_LLR"
RGB = "B2_RAW_RGB"
DL = "DEEPLABV3PLUS"

LABELS = {
    "B2_NO_LLR": "MiT-B2",
    "B2_ENCODER_H2": "MiT-B2 + Encoder H/2 LLR",
    "B2_F1_LLR": "MiT-B2 + F1 LLR",
    "B2_RAW_RGB": "MiT-B2 + RGB-only LLR",
    "B2_RAW_LLR": "MiT-B2 + Raw multispectral LLR",
    "DEEPLABV3PLUS": "DeepLabV3+",
}

PARAMS = {
    "B2_NO_LLR": 24401155,
    "B2_ENCODER_H2": 24609267,
    "B2_F1_LLR": 24608739,
    "B2_RAW_RGB": 24607827,
    "B2_RAW_LLR": 24607827,
    "DEEPLABV3PLUS": 39763491,
}

METRICS = [
    "mIoU",
    "IoU_bg",
    "IoU_crop",
    "IoU_weed",
    "BF1_crop",
    "BF1_weed",
    "BF1_fg_mean",
]

SIZES = ["small", "medium", "large"]

SIZE_COUNTS = {
    "small": 622,
    "medium": 501,
    "large": 589,
}

TTAS = ["none", "d4"]

SEEDS = list(range(5))

EXPECTED_SPLIT = "675667edf3f35f16"

EXPECTED_NPZ_SHA = (
    "ac585adc99a09b0d0352cd890e028b308"
    "0f1191202004ff4d3b2c73c414cf8d4"
)

SOURCES = {}

STACK = ExitStack()


def section(title):

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72, flush=True)


def sha_bytes(data):

    return hashlib.sha256(data).hexdigest()


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def read_json(path):

    return json.loads(path.read_text())


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )


def save_csv(df, name):

    path = OUT / name

    df.to_csv(path, index=False)

    print("[SAVED]", name, df.shape)

    return path


def find_files(name):

    # Working first, then Input.

    paths = []

    for base in [WORK, INPUT]:

        if base.is_dir():

            paths.extend(
                sorted(base.rglob(name))
            )

    return list(dict.fromkeys(paths))


def find_zips(pattern):

    return [
        p for p in find_files(pattern)
        if p.is_file()
    ]


def open_verified_zip(path):

    z = STACK.enter_context(
        zipfile.ZipFile(path)
    )

    assert z.testzip() is None, path

    assert "ARCHIVE_MANIFEST.json" in z.namelist()

    manifest = json.loads(
        z.read("ARCHIVE_MANIFEST.json")
    )

    entries = {
        row["path"]: row
        for row in manifest["files"]
    }

    return z, entries


def verified_zip_read(z, entries, name):

    assert name in entries, name

    data = z.read(name)

    entry = entries[name]

    assert len(data) == entry["bytes"]

    assert sha_bytes(data) == entry["sha256"]

    return data


def register_source(key, location, data):

    SOURCES[key] = {
        "location": str(location),
        "sha256": sha_bytes(data),
        "bytes": len(data),
    }


def csv_bytes(data):

    return pd.read_csv(io.BytesIO(data))


# ============================================================
# 32.1 — LOCATE ORIGINAL 20-CHECKPOINT EVIDENCE
# ============================================================

section("32.1 — LOCATE ORIGINAL PAPER EVIDENCE")

ORIGINAL_FILES = {
    "test": (
        "test_evaluation_all20/"
        "all_seed_test_results.csv"
    ),
    "per_image": (
        "test_evaluation_all20/"
        "all_per_image_stats.csv"
    ),
    "size": (
        "size_analysis/"
        "size_metrics_per_seed.csv"
    ),
    "seg_boot": (
        "bootstrap_analysis_all20/"
        "bootstrap_all_metrics.csv"
    ),
    "size_boot": (
        "size_analysis/"
        "size_recall_bootstrap.csv"
    ),
    "npz": (
        "bootstrap_analysis_all20/"
        "bootstrap_resampling_indices.npz"
    ),
}

preferred = (
    INPUT / "datasets/phpadmin123/"
    "llr-paper-evidence/llr_revision"
)

original_candidates = [preferred]

for path in find_files("all_seed_test_results.csv"):

    if path.parent.name == "test_evaluation_all20":

        original_candidates.append(
            path.parent.parent
        )

original_candidates = list(
    dict.fromkeys(original_candidates)
)

original_data = None

for directory in original_candidates:

    manifest_path = (
        directory.parent / "ARCHIVE_MANIFEST.json"
    )

    if not manifest_path.is_file():

        continue

    if not all(
        (directory / rel).is_file()
        for rel in ORIGINAL_FILES.values()
    ):

        continue

    manifest = read_json(manifest_path)

    entries = {
        row["path"]: row
        for row in manifest["files"]
    }

    candidate = {}

    for key, rel in ORIGINAL_FILES.items():

        path = directory / rel

        name = str(
            path.relative_to(directory.parent)
        )

        assert name in entries, name

        data = path.read_bytes()

        assert sha_bytes(data) == (
            entries[name]["sha256"]
        )

        assert len(data) == entries[name]["bytes"]

        candidate[key] = data

        register_source(
            f"original_{key}", path, data
        )

    original_data = candidate

    print("[PASS] Original evidence:", directory)

    break

# Fallback: original ZIP in working or input.

if original_data is None:

    for path in find_zips("LLR_PAPER_EVIDENCE*.zip"):

        z, entries = open_verified_zip(path)

        candidate = {}

        for key, rel in ORIGINAL_FILES.items():

            name = f"llr_revision/{rel}"

            data = verified_zip_read(
                z, entries, name
            )

            candidate[key] = data

            register_source(
                f"original_{key}",
                f"{path}::{name}",
                data,
            )

        original_data = candidate

        print("[PASS] Original evidence ZIP:", path)

        break

assert original_data is not None, (
    "Original LLR_PAPER_EVIDENCE not found "
    "in working or input."
)

assert sha_bytes(original_data["npz"]) == (
    EXPECTED_NPZ_SHA
)

old_test = csv_bytes(original_data["test"])
old_size = csv_bytes(original_data["size"])

old_seg_boot = csv_bytes(
    original_data["seg_boot"]
)

old_size_boot = csv_bytes(
    original_data["size_boot"]
)

assert len(old_test) == 40
assert len(old_size) == 120

assert len(old_seg_boot) == 84
assert len(old_size_boot) == 36

assert set(old_test["arm"]) == (
    set(ARMS) - {RGB}
)

print("[PASS] 40 historical test evaluations")
print("[PASS] 120 historical size-recall rows")
print("[PASS] 84 segmentation bootstrap rows")
print("[PASS] 36 size bootstrap rows")
print("[PASS] Original NPZ SHA256")


# ============================================================
# 32.2 — LOCATE SPECTRAL BOOTSTRAP EVIDENCE
# ============================================================

section("32.2 — LOCATE SPECTRAL BOOTSTRAP EVIDENCE")

SPECTRAL_FILES = [
    "spectral_bootstrap_segmentation.csv",
    "spectral_bootstrap_size_recall.csv",
    "spectral_bootstrap_miou.csv",
    "bootstrap_resampling_indices.npz",
    "cell31_final_report.json",
    "cell30_final_report.json",
]

spectral_data = None

spectral_zip = None

for path in find_zips(
    "SPECTRAL_ABLATION_BOOTSTRAP_*.zip"
):

    z, entries = open_verified_zip(path)

    if not all(
        name in entries
        for name in SPECTRAL_FILES
    ):

        continue

    candidate = {}

    for name in SPECTRAL_FILES:

        data = verified_zip_read(
            z, entries, name
        )

        candidate[name] = data

        register_source(
            f"spectral_{name}",
            f"{path}::{name}",
            data,
        )

    r31 = json.loads(
        candidate["cell31_final_report.json"]
    )

    if r31.get("cell") != "31-FIX2":

        continue

    assert r31["status"] in [
        "PASS",
        "ANALYSIS_PASS_BACKUP_PENDING",
    ]

    assert r31["segmentation_comparisons"] == 28

    assert r31["size_recall_comparisons"] == 12

    assert r31["bootstrap_indices_reused"] is True

    assert r31["n_boot"] == 10000

    assert sha_bytes(
        candidate["bootstrap_resampling_indices.npz"]
    ) == EXPECTED_NPZ_SHA

    spectral_data = candidate

    spectral_zip = path

    print("[PASS] Spectral evidence:", path)

    break

assert spectral_data is not None, (
    "Missing SPECTRAL_ABLATION_BOOTSTRAP ZIP. "
    "Attach the verified Cell 31-FIX2 backup."
)

r31 = json.loads(
    spectral_data["cell31_final_report.json"]
)

r30 = json.loads(
    spectral_data["cell30_final_report.json"]
)

assert r30["status"] == "PASS"

assert r30["evaluations_verified"] == 10

assert r30["split_hash"] == EXPECTED_SPLIT

assert r30["num_params"] == PARAMS[RGB]

assert r30["test_evaluation_completed"] is True

assert r30["all_gt_counts_identical"] is True

assert r30["all_instance_identities_identical"] is True

new_seg_boot = csv_bytes(
    spectral_data[
        "spectral_bootstrap_segmentation.csv"
    ]
)

new_size_boot = csv_bytes(
    spectral_data[
        "spectral_bootstrap_size_recall.csv"
    ]
)

assert len(new_seg_boot) == 28
assert len(new_size_boot) == 12

print("[PASS] Spectral bootstrap: 40/40")
print("[PASS] Cell 30 final report recovered")
print("[PASS] Original resampling indices reused")

# The archived Cell 31 report may have been written
# immediately before backup completion.
# Archive integrity is verified independently here.

print("Archived Cell 31 status:", r31["status"])


# ============================================================
# 32.3 — RECOVER RGB-ONLY TEST RESULTS
# ============================================================

section("32.3 — RECOVER RGB-ONLY TEST RESULTS")

# Cell 30 report contains all ten exact test results.
# No need to require the old working evaluation directory.

rgb_test = pd.DataFrame(r30["results"])

assert len(rgb_test) == 10

assert set(rgb_test["arm"]) == {RGB}

assert set(rgb_test["seed"]) == set(SEEDS)

assert set(rgb_test["tta"]) == set(TTAS)

assert set(rgb_test["num_params"]) == {PARAMS[RGB]}

assert set(rgb_test["n_images"]) == {26}

assert set(rgb_test["n_instances"]) == {1712}

assert not rgb_test.duplicated(
    ["seed", "tta"]
).any()

assert rgb_test[METRICS].apply(
    lambda s: s.between(0, 1).all()
).all()

rgb_size_rows = []

for row in rgb_test.to_dict("records"):

    for size in SIZES:

        value = float(row[f"recall_{size}"])

        assert 0 <= value <= 1

        rgb_size_rows.append({
            "arm": RGB,
            "seed": int(row["seed"]),
            "tta": row["tta"],
            "size_group": size,
            "n_instances": SIZE_COUNTS[size],
            "macro_recall": value * 100,
        })

rgb_size = pd.DataFrame(rgb_size_rows)

rgb_test[METRICS] *= 100

assert len(rgb_size) == 30

print("[PASS] RGB-only test results: 10/10")
print("[PASS] RGB-only size recall: 30/30")
print("[PASS] Fraction-to-percent conversion")


# ============================================================
# 32.4 — RECOVER DEEPLABV3PLUS TEST EVIDENCE
# ============================================================

section("32.4 — RECOVER DEEPLABV3PLUS")

DL_FILENAME = "deeplab_seed0_test_results.csv"

dl_data = None

dl_source = None

EXPECTED_DL_ZIP_SHA = (
    "a7df52f99f36e08ae1b2efa4d49d6b0a"
    "15d44cc5d15ceb6c6c7b826d325bb79c"
)

# Prefer the verified Cell 25 ZIP.
# Search both working and input.

for path in find_zips(
    "DEEPLABV3PLUS_TEST_EVIDENCE*.zip"
):

    if sha256(path) != EXPECTED_DL_ZIP_SHA:

        print("[SKIP] Unexpected ZIP SHA:", path)

        continue

    z = STACK.enter_context(
        zipfile.ZipFile(path)
    )

    assert z.testzip() is None

    matches = [
        n for n in z.namelist()
        if Path(n).name == DL_FILENAME
    ]

    assert len(matches) == 1

    dl_data = z.read(matches[0])

    dl_source = f"{path}::{matches[0]}"

    break

# Fallback: extracted CSV from working or input.
# Validate exact metrics against accepted Cell 25 results.

if dl_data is None:

    for path in find_files(DL_FILENAME):

        dl_data = path.read_bytes()

        dl_source = str(path)

        break

assert dl_data is not None, (
    "DeepLabV3+ Cell 25 test evidence missing. "
    "Attach DEEPLABV3PLUS_TEST_EVIDENCE ZIP. "
    "Do not substitute the training-only backup."
)

register_source(
    "deeplab_test", dl_source, dl_data
)

dl_test = csv_bytes(dl_data)

# Normalize evaluator column naming if necessary.

dl_test = dl_test.rename(columns={
    "miou": "mIoU",
    "iou_bg": "IoU_bg",
    "iou_crop": "IoU_crop",
    "iou_weed": "IoU_weed",
    "bf1_crop": "BF1_crop",
    "bf1_weed": "BF1_weed",
    "bf1_fg": "BF1_fg_mean",
    "params": "num_params",
})


# ============================================================
# FIX2 PATCH — VERIFIED DEEPLABV3PLUS SCHEMA
# ============================================================

assert set(dl_test["Method"]) == {
    "DeepLabV3+ ResNet-50"
}

dl_test = dl_test.rename(columns={
    "Seed": "seed",
    "TTA": "tta",
})

assert set(dl_test["seed"]) == set(
    verified_dl_report["seeds"]
)

assert set(dl_test["tta"]) == set(
    verified_dl_report["tta_modes"]
)

# Convert Params_M to integer parameter count.
# Verify against the independently archived report.

params_exact = np.rint(
    dl_test["Params_M"].to_numpy(dtype=float) * 1e6
).astype(np.int64)

assert np.all(
    params_exact == verified_dl_report["num_params"]
)

dl_test["num_params"] = params_exact

# Metadata recovered from verified Cell 25 report.

dl_test["arm"] = verified_dl_report["arm"]

dl_test["n_images"] = verified_dl_report[
    "test_images"
]

# Verify the source CSV against archived results
# before converting metric units.

verified_rows = pd.DataFrame(
    verified_dl_report["results"]
).rename(columns={
    "Seed": "seed",
    "TTA": "tta",
})

actual_metrics = (
    dl_test.set_index(["seed", "tta"])
    .sort_index()[METRICS]
)

expected_metrics = (
    verified_rows.set_index(["seed", "tta"])
    .sort_index()[METRICS]
)

pd.testing.assert_frame_equal(
    actual_metrics,
    expected_metrics,
    check_exact=False,
    rtol=0,
    atol=1e-12,
)

print("[PASS] DeepLab CSV schema normalized")
print("[PASS] Metadata recovered from Cell 25")
print("[PASS] All 14 metric values verified")

print(
    dl_test[
        ["arm", "seed", "tta", "num_params", "n_images"]
        + METRICS
    ].to_string(index=False)
)


assert len(dl_test) == 2

assert set(dl_test["seed"]) == {0}

assert set(dl_test["tta"]) == set(TTAS)

assert set(dl_test["num_params"]) == {PARAMS[DL]}

assert set(dl_test["n_images"]) == {26}

assert set(dl_test["arm"]) == {DL}

# Cell 25 CSV uses fractions.

assert dl_test[METRICS].apply(
    lambda s: s.between(0, 1).all()
).all()

dl_test[METRICS] *= 100

# Independently accepted Cell 25 values,
# used only for verification, not as replacement data.

EXPECTED_DL = {
    "none": [
        81.78185635506212,
        98.30480803524015,
        71.97645309317131,
        75.06430793677488,
        90.61256638246560,
        89.37504389551948,
        89.99380513899253,
    ],
    "d4": [
        82.63605147135005,
        98.33217017064415,
        73.57941137183311,
        75.99657287157288,
        91.30175210836489,
        89.64844186753888,
        90.47509698795189,
    ],
}

for tta in TTAS:

    actual = dl_test.loc[
        dl_test["tta"] == tta,
        METRICS,
    ].iloc[0].to_numpy(dtype=float)

    np.testing.assert_allclose(
        actual,
        EXPECTED_DL[tta],
        rtol=0,
        atol=1e-6,
    )

print("[PASS] DeepLabV3+ evidence:", dl_source)
print("[PASS] Both test modes match Cell 25")
print("[PASS] Single-seed architecture baseline")


# ============================================================
# 32.5 — MERGE ALL TEST RESULTS
# ============================================================

section("32.5 — MERGE ALL TEST RESULTS")

TEST_COLS = [
    "arm",
    "seed",
    "tta",
    "num_params",
    "n_images",
] + METRICS

master_test = pd.concat(
    [
        old_test[TEST_COLS],
        rgb_test[TEST_COLS],
        dl_test[TEST_COLS],
    ],
    ignore_index=True,
)

assert len(master_test) == 52

assert not master_test.duplicated(
    ["arm", "seed", "tta"]
).any()

assert set(master_test["arm"]) == (
    set(ARMS) | {DL}
)

assert set(master_test["n_images"]) == {26}

assert np.isfinite(
    master_test[METRICS].to_numpy()
).all()

assert master_test[METRICS].apply(
    lambda s: s.between(0, 100).all()
).all()

for arm in ARMS + [DL]:

    subset = master_test[
        master_test["arm"] == arm
    ]

    expected_seeds = (
        [0] if arm == DL else SEEDS
    )

    assert set(subset["num_params"]) == {
        PARAMS[arm]
    }

    assert set(subset["seed"]) == set(
        expected_seeds
    )

    for tta in TTAS:

        group = subset[
            subset["tta"] == tta
        ]

        assert len(group) == len(
            expected_seeds
        )

# Recompute mIoU from class IoUs.

np.testing.assert_allclose(
    master_test["mIoU"],
    master_test[
        ["IoU_bg", "IoU_crop", "IoU_weed"]
    ].mean(axis=1),
    rtol=0,
    atol=1e-6,
)

# Recompute foreground Boundary F1.

np.testing.assert_allclose(
    master_test["BF1_fg_mean"],
    master_test[
        ["BF1_crop", "BF1_weed"]
    ].mean(axis=1),
    rtol=0,
    atol=1e-6,
)

master_test["method"] = (
    master_test["arm"].map(LABELS)
)

master_test["test_status"] = (
    "exploratory_previously_exposed"
)

save_csv(
    master_test,
    "master_all52_test_results_percent.csv",
)

print("[PASS] 26 checkpoints / 52 evaluations")


# ============================================================
# 32.6 — FINAL ABLATION TABLES
# ============================================================

section("32.6 — FINAL ABLATION TABLES")

numeric_rows = []
paper_rows = []

for tta in TTAS:

    for arm in ARMS:

        group = master_test[
            (master_test["arm"] == arm)
            & (master_test["tta"] == tta)
        ]

        assert len(group) == 5

        paper_row = {
            "Method": LABELS[arm],
            "TTA": tta,
            "Seeds": 5,
            "Params_M": PARAMS[arm] / 1e6,
        }

        for metric in METRICS:

            values = group[metric]

            mean = float(values.mean())

            sd = float(values.std(ddof=1))

            numeric_rows.append({
                "arm": arm,
                "method": LABELS[arm],
                "tta": tta,
                "metric": metric,
                "mean_percent": mean,
                "sample_sd_pp": sd,
                "n_seeds": 5,
            })

            paper_row[metric] = (
                f"{mean:.2f} ± {sd:.2f}"
            )

        paper_rows.append(paper_row)

numeric_df = pd.DataFrame(numeric_rows)

paper_df = pd.DataFrame(paper_rows)

assert len(numeric_df) == 70
assert len(paper_df) == 10

save_csv(
    numeric_df,
    "master_ablation_numeric.csv",
)

save_csv(
    paper_df,
    "paper_ablation_mean_sd.csv",
)

for tta in TTAS:

    table = paper_df[
        paper_df["TTA"] == tta
    ]

    save_csv(
        table,
        f"paper_ablation_{tta}.csv",
    )

    print(f"\nABLATION — {tta.upper()}")

    print(
        table.to_string(index=False)
    )


# ============================================================
# 32.7 — FAIR SEED-0 ARCHITECTURE COMPARISON
# ============================================================

section("32.7 — ARCHITECTURE COMPARISON")

# Only seed 0 is used for all methods in this table.
# Do not compare DeepLab seed0 against a five-seed mean.

architecture = master_test[
    (master_test["seed"] == 0)
    & (
        master_test["arm"].isin([
            DL,
            "B2_NO_LLR",
            RAW,
        ])
    )
].copy()

assert len(architecture) == 6

architecture["Params_M"] = (
    architecture["num_params"] / 1e6
)

architecture["n_seeds"] = 1

architecture["comparison_scope"] = (
    "descriptive_seed0_only"
)

arch_cols = [
    "method",
    "seed",
    "tta",
    "n_seeds",
    "Params_M",
] + METRICS + [
    "comparison_scope"
]

save_csv(
    architecture[arch_cols],
    "paper_architecture_comparison_seed0.csv",
)

print(
    architecture[arch_cols]
    .round(4)
    .to_string(index=False)
)

# Paired descriptive comparison:
# Raw LLR seed0 minus DeepLabV3+ seed0.

arch_deltas = []

for tta in TTAS:

    raw = architecture[
        (architecture["arm"] == RAW)
        & (architecture["tta"] == tta)
    ].iloc[0]

    deep = architecture[
        (architecture["arm"] == DL)
        & (architecture["tta"] == tta)
    ].iloc[0]

    arch_deltas.append({
        "tta": tta,
        "seed": 0,
        "mIoU_delta_pp": float(
            raw["mIoU"] - deep["mIoU"]
        ),
        "weed_IoU_delta_pp": float(
            raw["IoU_weed"] - deep["IoU_weed"]
        ),
        "params_reduction_percent": (
            100 * (
                1 - PARAMS[RAW] / PARAMS[DL]
            )
        ),
        "statistical_inference": False,
    })

arch_delta_df = pd.DataFrame(arch_deltas)

save_csv(
    arch_delta_df,
    "architecture_seed0_deltas.csv",
)

print("\nRAW LLR MINUS DEEPLABV3+")

print(
    arch_delta_df.round(4)
    .to_string(index=False)
)

# Historical U-Net results are intentionally excluded.
# No equivalent verified current-protocol evidence
# has been supplied for U-Net.


# ============================================================
# 32.8 — INSTANCE SIZE-RECALL TABLES
# ============================================================

section("32.8 — INSTANCE SIZE-RECALL TABLES")

SIZE_COLS = [
    "arm",
    "seed",
    "tta",
    "size_group",
    "n_instances",
    "macro_recall",
]

master_size = pd.concat(
    [
        old_size[SIZE_COLS],
        rgb_size[SIZE_COLS],
    ],
    ignore_index=True,
)

assert len(master_size) == 150

assert not master_size.duplicated(
    ["arm", "seed", "tta", "size_group"]
).any()

assert master_size["macro_recall"].between(
    0, 100
).all()

for size, count in SIZE_COUNTS.items():

    subset = master_size[
        master_size["size_group"] == size
    ]

    assert len(subset) == 50

    assert set(subset["n_instances"]) == {count}

save_csv(
    master_size,
    "master_size_recall_per_seed_percent.csv",
)

size_paper = []
size_numeric = []

for tta in TTAS:

    for arm in ARMS:

        row = {
            "Method": LABELS[arm],
            "TTA": tta,
            "Seeds": 5,
        }

        for size in SIZES:

            group = master_size[
                (master_size["arm"] == arm)
                & (master_size["tta"] == tta)
                & (
                    master_size["size_group"] == size
                )
            ]

            assert len(group) == 5

            values = group["macro_recall"]

            mean = float(values.mean())
            sd = float(values.std(ddof=1))

            row[size] = (
                f"{mean:.2f} ± {sd:.2f}"
            )

            size_numeric.append({
                "arm": arm,
                "tta": tta,
                "size_group": size,
                "mean_percent": mean,
                "sample_sd_pp": sd,
                "n_seeds": 5,
                "n_instances_per_seed": (
                    SIZE_COUNTS[size]
                ),
            })

        size_paper.append(row)

size_paper_df = pd.DataFrame(size_paper)

size_numeric_df = pd.DataFrame(size_numeric)

assert len(size_paper_df) == 10
assert len(size_numeric_df) == 30

save_csv(
    size_paper_df,
    "paper_size_recall_mean_sd.csv",
)

save_csv(
    size_numeric_df,
    "master_size_recall_numeric.csv",
)

print("\nINSTANCE MACRO PIXEL RECALL (%)")

print(
    size_paper_df.to_string(index=False)
)


# ============================================================
# 32.9 — MERGE ALL BOOTSTRAP RESULTS
# ============================================================

section("32.9 — MERGE BOOTSTRAP RESULTS")

old_seg_boot = old_seg_boot.copy()
new_seg_boot = new_seg_boot.copy()

old_seg_boot["reference"] = RAW

old_seg_boot["evidence_source"] = (
    "original_all20"
)

new_seg_boot["evidence_source"] = (
    "spectral_ablation"
)

seg_boot = pd.concat(
    [
        old_seg_boot,
        new_seg_boot,
    ],
    ignore_index=True,
    sort=False,
)

old_size_boot = old_size_boot.copy()
new_size_boot = new_size_boot.copy()

old_size_boot["reference"] = RAW

old_size_boot["evidence_source"] = (
    "original_all20"
)

new_size_boot["evidence_source"] = (
    "spectral_ablation"
)

new_size_boot = new_size_boot.rename(
    columns={"metric": "size_group"}
)

size_boot = pd.concat(
    [
        old_size_boot,
        new_size_boot,
    ],
    ignore_index=True,
    sort=False,
)

assert len(seg_boot) == 112
assert len(size_boot) == 48

assert not seg_boot.duplicated(
    ["analysis", "control", "tta", "metric"]
).any()

assert not size_boot.duplicated(
    [
        "analysis",
        "control",
        "tta",
        "size_group",
    ]
).any()

CONTROLS = set(ARMS) - {RAW}

assert set(seg_boot["control"]) == CONTROLS

assert set(size_boot["control"]) == CONTROLS

ANALYSES = {
    "paired_seed_image",
    "paired_seed_date_cluster",
}

assert set(seg_boot["analysis"]) == ANALYSES

assert set(size_boot["analysis"]) == ANALYSES

for frame in [seg_boot, size_boot]:

    assert (
        frame["ci95_low_pp"]
        <= frame["ci95_high_pp"]
    ).all()

    assert (
        frame["n_valid_boot"]
        + frame["n_invalid_boot"]
        == 10000
    ).all()

    frame["positive_ci"] = (
        frame["ci95_low_pp"] > 0
    )

    frame["negative_ci"] = (
        frame["ci95_high_pp"] < 0
    )

    frame["ci_excludes_zero"] = (
        frame["positive_ci"]
        | frame["negative_ci"]
    )

assert (seg_boot["n_valid_boot"] == 10000).all()

assert (
    size_boot.loc[
        size_boot["analysis"] == "paired_seed_image",
        "n_valid_boot",
    ] == 10000
).all()

save_csv(
    seg_boot,
    "master_segmentation_bootstrap_112.csv",
)

save_csv(
    size_boot,
    "master_size_recall_bootstrap_48.csv",
)


# ============================================================
# 32.10 — VERIFY BOOTSTRAP OBSERVED DELTAS
# ============================================================

section("32.10 — VERIFY ALL OBSERVED DELTAS")

max_seg_error = 0.0
max_size_error = 0.0

for row in seg_boot.to_dict("records"):

    metric = row["metric"]
    tta = row["tta"]
    control = row["control"]

    raw = master_test[
        (master_test["arm"] == RAW)
        & (master_test["tta"] == tta)
    ].set_index("seed")

    ctrl = master_test[
        (master_test["arm"] == control)
        & (master_test["tta"] == tta)
    ].set_index("seed")

    delta = (
        raw.loc[SEEDS, metric]
        - ctrl.loc[SEEDS, metric]
    )

    expected = float(delta.mean())

    actual = float(row["observed_delta_pp"])

    error = abs(expected - actual)

    max_seg_error = max(
        max_seg_error, error
    )

    assert error <= 1e-6, row

    if pd.notna(row.get("seed_wins")):

        assert int(row["seed_wins"]) == int(
            (delta > 0).sum()
        )

for row in size_boot.to_dict("records"):

    size = row["size_group"]
    tta = row["tta"]
    control = row["control"]

    raw = master_size[
        (master_size["arm"] == RAW)
        & (master_size["tta"] == tta)
        & (master_size["size_group"] == size)
    ].set_index("seed")

    ctrl = master_size[
        (master_size["arm"] == control)
        & (master_size["tta"] == tta)
        & (master_size["size_group"] == size)
    ].set_index("seed")

    expected = float(
        (
            raw.loc[SEEDS, "macro_recall"]
            - ctrl.loc[SEEDS, "macro_recall"]
        ).mean()
    )

    actual = float(row["observed_delta_pp"])

    error = abs(expected - actual)

    max_size_error = max(
        max_size_error, error
    )

    assert error <= 1e-6, row

print("[PASS] 112 segmentation observed deltas")
print("[PASS] 48 size-recall observed deltas")

print("Max segmentation error (pp):", max_seg_error)
print("Max size error (pp):", max_size_error)


# ============================================================
# 32.11 — PAPER CONFIDENCE INTERVAL TABLES
# ============================================================

section("32.11 — PAPER CONFIDENCE INTERVAL TABLES")

miou_boot = seg_boot[
    seg_boot["metric"] == "mIoU"
].copy()

assert len(miou_boot) == 16

miou_rows = []

for control in [
    "B2_NO_LLR",
    "B2_ENCODER_H2",
    "B2_F1_LLR",
    RGB,
]:

    for tta in TTAS:

        group = miou_boot[
            (miou_boot["control"] == control)
            & (miou_boot["tta"] == tta)
        ]

        assert len(group) == 2

        primary = group[
            group["analysis"] == "paired_seed_image"
        ].iloc[0]

        sensitivity = group[
            group["analysis"] == (
                "paired_seed_date_cluster"
            )
        ].iloc[0]

        assert np.isclose(
            primary["observed_delta_pp"],
            sensitivity["observed_delta_pp"],
            rtol=0,
            atol=1e-8,
        )

        miou_rows.append({
            "Reference": LABELS[RAW],
            "Control": LABELS[control],
            "TTA": tta,
            "Delta_mIoU_pp": (
                f"{primary['observed_delta_pp']:+.2f}"
            ),
            "Seed_image_CI95": (
                f"[{primary['ci95_low_pp']:.2f}, "
                f"{primary['ci95_high_pp']:.2f}]"
            ),
            "Seed_date_CI95": (
                f"[{sensitivity['ci95_low_pp']:.2f}, "
                f"{sensitivity['ci95_high_pp']:.2f}]"
            ),
            "Seed_wins": (
                f"{int(primary['seed_wins'])}/5"
            ),
        })

miou_paper = pd.DataFrame(miou_rows)

save_csv(
    miou_paper,
    "paper_miou_bootstrap_ci.csv",
)

print("\nFINAL mIoU BOOTSTRAP TABLE")

print(
    miou_paper.to_string(index=False)
)

spectral_only = seg_boot[
    seg_boot["control"] == RGB
].copy()

spectral_size = size_boot[
    size_boot["control"] == RGB
].copy()

save_csv(
    spectral_only,
    "paper_spectral_ablation_bootstrap.csv",
)

save_csv(
    spectral_size,
    "paper_spectral_size_bootstrap.csv",
)

# Count positive and negative CIs separately.

bootstrap_summary = []

for family, frame in [
    ("segmentation", seg_boot),
    ("size_recall", size_boot),
]:

    for analysis in sorted(ANALYSES):

        group = frame[
            frame["analysis"] == analysis
        ]

        bootstrap_summary.append({
            "family": family,
            "analysis": analysis,
            "comparisons": int(len(group)),
            "positive_ci": int(
                group["positive_ci"].sum()
            ),
            "negative_ci": int(
                group["negative_ci"].sum()
            ),
            "ci_contains_zero": int(
                (~group["ci_excludes_zero"]).sum()
            ),
            "invalid_draws_across_comparisons": int(
                group["n_invalid_boot"].sum()
            ),
        })

bootstrap_summary_df = pd.DataFrame(
    bootstrap_summary
)

save_csv(
    bootstrap_summary_df,
    "master_bootstrap_summary.csv",
)

print("\nBOOTSTRAP SUMMARY")

print(
    bootstrap_summary_df.to_string(index=False)
)


# ============================================================
# 32.12 — VALIDATION RESULTS
# ============================================================

section("32.12 — VALIDATION RESULTS")

# Recover exact final EMA validation metrics from
# archived run summaries and Cell 29 reports.
# Never substitute test values for validation.

validation_rows = []

validation_missing = []

summary_candidates = find_files(
    "run_summary.json"
)

for arm in ARMS + [DL]:

    expected_seeds = (
        [0] if arm == DL else SEEDS
    )

    for seed in expected_seeds:

        candidates = [
            p for p in summary_candidates
            if p.parent.name == f"seed{seed}"
            and p.parent.parent.name == arm
        ]

        values = []

        for path in candidates:

            obj = read_json(path)

            value = obj.get(
                "final_ema_val_miou"
            )

            if value is None:

                value = obj.get(
                    "final_val_miou_ema"
                )

            if value is None:

                continue

            value = float(value)

            if np.isfinite(value) and 0 <= value <= 100:

                values.append(
                    (value, str(path))
                )

        if values:

            assert all(
                np.isclose(
                    v[0], values[0][0],
                    rtol=0,
                    atol=1e-6,
                )
                for v in values
            ), (arm, seed, values)

            validation_rows.append({
                "arm": arm,
                "seed": seed,
                "final_ema_val_miou_percent": (
                    values[0][0]
                ),
                "source": values[0][1],
            })

# Recover RGB-only from Cell 29 if run summaries
# are unavailable.

existing = {
    (row["arm"], row["seed"])
    for row in validation_rows
}

for path in find_files("cell29_report.json"):

    obj = read_json(path)

    if obj.get("status") != "PASS":

        continue

    if obj.get("arm") != RGB:

        continue

    for row in obj["seed_results"]:

        seed = int(row["seed"])

        if (RGB, seed) in existing:

            continue

        validation_rows.append({
            "arm": RGB,
            "seed": seed,
            "final_ema_val_miou_percent": float(
                row["final_ema_val_miou"]
            ),
            "source": str(path),
        })

        existing.add((RGB, seed))

    break

# Additional recovery from history.jsonl.
# Use epoch 99 only; not best validation.

history_candidates = find_files("history.jsonl")

for arm in ARMS + [DL]:

    expected_seeds = (
        [0] if arm == DL else SEEDS
    )

    for seed in expected_seeds:

        if (arm, seed) in existing:

            continue

        candidates = [
            p for p in history_candidates
            if p.parent.name == f"seed{seed}"
            and p.parent.parent.name == arm
        ]

        for path in candidates:

            records = [
                json.loads(line)
                for line in path.read_text().splitlines()
                if line.strip()
            ]

            if len(records) != 100:

                continue

            if [
                int(row["epoch"])
                for row in records
            ] != list(range(100)):

                continue

            value = float(
                records[-1]["val_miou_ema"]
            )

            assert np.isfinite(value)

            assert 0 <= value <= 100

            validation_rows.append({
                "arm": arm,
                "seed": seed,
                "final_ema_val_miou_percent": value,
                "source": str(path),
            })

            existing.add((arm, seed))

            break

# Recover validation from the original evidence ZIP
# if extracted histories are unavailable.

for path in find_zips("LLR_PAPER_EVIDENCE*.zip"):

    if len(existing) == 26:

        break

    z, entries = open_verified_zip(path)

    for name in entries:

        p = Path(name)

        if p.name != "history.jsonl":

            continue

        arm = p.parent.parent.name

        if arm not in ARMS + [DL]:

            continue

        if not p.parent.name.startswith("seed"):

            continue

        seed = int(
            p.parent.name.removeprefix("seed")
        )

        if (arm, seed) in existing:

            continue

        data = verified_zip_read(
            z, entries, name
        )

        records = [
            json.loads(line)
            for line in data.decode().splitlines()
            if line.strip()
        ]

        if len(records) != 100:

            continue

        if [
            int(row["epoch"])
            for row in records
        ] != list(range(100)):

            continue

        value = float(
            records[-1]["val_miou_ema"]
        )

        assert np.isfinite(value)

        assert 0 <= value <= 100

        validation_rows.append({
            "arm": arm,
            "seed": seed,
            "final_ema_val_miou_percent": value,
            "source": f"{path}::{name}",
        })

        existing.add((arm, seed))

for arm in ARMS + [DL]:

    for seed in (
        [0] if arm == DL else SEEDS
    ):

        if (arm, seed) not in existing:

            validation_missing.append({
                "arm": arm,
                "seed": seed,
            })


# ============================================================
# FIX2 PATCH — DEEPLAB VALIDATION FROM CELL 25 REPORT
# ============================================================

dl_val = float(
    verified_dl_report["final_ema_val_miou"]
)

assert np.isfinite(dl_val)

assert 0 <= dl_val <= 100

dl_existing = [
    row for row in validation_rows
    if row["arm"] == DL
    and row["seed"] == 0
]

if dl_existing:

    assert len(dl_existing) == 1

    np.testing.assert_allclose(
        dl_existing[0]["final_ema_val_miou_percent"],
        dl_val,
        rtol=0,
        atol=1e-6,
    )

else:

    validation_rows.append({
        "arm": DL,
        "seed": 0,
        "final_ema_val_miou_percent": dl_val,
        "source": (
            str(verified_zip)
            + "::cell25_final_report.json"
        ),
    })

    existing.add((DL, 0))

    validation_missing = [
        row for row in validation_missing
        if not (
            row["arm"] == DL
            and row["seed"] == 0
        )
    ]

print(
    "[PASS] DeepLab final EMA validation:",
    dl_val
)


validation_df = pd.DataFrame(
    validation_rows,
    columns=[
        "arm",
        "seed",
        "final_ema_val_miou_percent",
        "source",
    ],
)

save_csv(
    validation_df,
    "master_validation_per_seed.csv",
)

val_paper = []

for arm in ARMS + [DL]:

    group = validation_df[
        validation_df["arm"] == arm
    ]

    required = 1 if arm == DL else 5

    if len(group) != required:

        print(
            "[WARNING] Incomplete validation:",
            arm,
            len(group),
            "/",
            required,
        )

        continue

    values = group[
        "final_ema_val_miou_percent"
    ]

    mean = float(values.mean())

    result = (
        f"{mean:.2f} ± {values.std(ddof=1):.2f}"
        if required == 5
        else f"{mean:.2f}"
    )

    val_paper.append({
        "Method": LABELS[arm],
        "Seeds": required,
        "Final_EMA_Val_mIoU": result,
    })

val_paper_df = pd.DataFrame(
    val_paper,
    columns=[
        "Method",
        "Seeds",
        "Final_EMA_Val_mIoU",
    ],
)

save_csv(
    val_paper_df,
    "paper_validation_mean_sd.csv",
)

print("\nVALIDATION TABLE")

print(
    val_paper_df.to_string(index=False)
)

print(
    "Validation records recovered:",
    len(validation_df),
    "/ 26",
)

# Missing validation records are reported explicitly.
# They do not invalidate verified test/bootstrap tables.


# ============================================================
# 32.13 — PROTOCOL AND LIMITATION RECORD
# ============================================================

section("32.13 — PROTOCOL AND LIMITATIONS")

protocol = {
    "dataset": "WeedsGalore",
    "split_hash": EXPECTED_SPLIT,
    "train_images": 104,
    "validation_images": 26,
    "test_images": 26,
    "test_date_clusters": 4,
    "input_height": 600,
    "input_width": 600,
    "encoder_input_channels": 5,
    "bands": ["R", "G", "B", "NIR", "RE"],
    "num_classes": 3,
    "ignore_index": -1,
    "training_epochs": 100,
    "batch_size": 8,
    "effective_batch_size": 8,
    "actual_gradient_accumulation_steps": 1,
    "optimizer": "Adam",
    "learning_rate": 0.0003,
    "lr_schedule": "cosine",
    "warmup_epochs": 5,
    "ema_decay": 0.99,
    "checkpoint_selection": "final_ema",
    "inference_precision": "FP32",
    "tta_modes": TTAS,
    "d4_transforms": 8,
    "d4_aggregation": "mean_logits",
    "segformer_seeds": SEEDS,
    "deeplabv3plus_seeds": [0],
    "segmentation_metric_units": "percent",
    "delta_units": "percentage_points",
    "boundary_tolerance_pixels": 3,
    "size_recall_metric": (
        "instance_macro_pixel_recall"
    ),
    "size_thresholds_pixels": {
        "small_max": 45,
        "medium_max": 147,
    },
    "test_instance_counts": SIZE_COUNTS,
    "bootstrap_replicates": 10000,
    "bootstrap_ci": "percentile_95",
    "bootstrap_indices_sha256": EXPECTED_NPZ_SHA,
    "multiple_comparison_correction": False,
    "test_status": "exploratory_previously_exposed",
    "independent_test_completed": False,
    "independent_dataset": {
        "name": "Maize2024",
        "status": "BLOCKED_NOT_VERIFIED",
    },
    "limitations": [
        "Test set previously exposed during development.",
        "Only four acquisition-date clusters.",
        "Confidence intervals are not multiplicity-adjusted.",
        "DeepLabV3+ is a single-seed descriptive baseline.",
        "U-Net historical results are not included in the "
        "verified current-protocol master table.",
        "RGB-only LLR retains a five-band encoder.",
        "NIR and red-edge contributions are not separated.",
        "Raw multispectral LLR does not outperform RGB-only "
        "LLR on all instance-size recall metrics.",
        "No independent external test result is claimed.",
    ],
}

save_json(
    OUT / "master_protocol_and_limitations.json",
    protocol,
)

save_json(
    OUT / "master_input_provenance.json",
    SOURCES,
)

print("[PASS] Exploratory test status retained")
print("[PASS] Single-seed baseline identified")
print("[PASS] Independent test not claimed")


# ============================================================
# 32.14 — FINAL REPORT
# ============================================================

section("32.14 — FINAL REPORT")

report = {
    "cell": "32",
    "status": "MASTER_RESULTS_PASS_BACKUP_PENDING",
    "training_runs_completed": 26,
    "segformer_checkpoints": 25,
    "deeplabv3plus_checkpoints": 1,
    "test_evaluations": int(len(master_test)),
    "ablation_table_rows": int(len(paper_df)),
    "architecture_seed0_rows": int(len(architecture)),
    "size_recall_per_seed_rows": int(len(master_size)),
    "segmentation_bootstrap_rows": int(len(seg_boot)),
    "size_bootstrap_rows": int(len(size_boot)),
    "observed_deltas_verified": 160,
    "max_segmentation_delta_error_pp": max_seg_error,
    "max_size_delta_error_pp": max_size_error,
    "validation_records_recovered": int(
        len(validation_df)
    ),
    "validation_records_expected": 26,
    "validation_complete": (
        len(validation_df) == 26
    ),
    "validation_missing": validation_missing,
    "bootstrap_indices_reused": True,
    "bootstrap_recomputed": False,
    "training_started": False,
    "inference_repeated": False,
    "repository_source_modified": False,
    "original_evidence_modified": False,
    "test_status": (
        "exploratory_previously_exposed"
    ),
    "independent_test_status": (
        "BLOCKED_NOT_VERIFIED"
    ),
    "spectral_zip": str(spectral_zip),
    "spectral_zip_sha256": sha256(spectral_zip),
    "bootstrap_summary": bootstrap_summary,
    "paper_ablation": paper_rows,
    "paper_size_recall": size_paper,
    "paper_miou_ci": miou_rows,
    "architecture_deltas": arch_deltas,
    "elapsed_minutes": (
        time.perf_counter() - START
    ) / 60,
}

save_json(REPORT, report)

print("[PASS] Master results generated")


# ============================================================
# 32.15 — BACKUP MASTER RESULTS
# ============================================================

section("32.15 — BACKUP MASTER RESULTS")

ZIP = WORK / f"FINAL_MASTER_RESULTS_{STAMP}.zip"

TEMP = ZIP.with_suffix(".tmp")

# Keep the archived report in a completed analysis state.
# Backup verification is recorded in a separate sidecar,
# avoiding a circular ZIP SHA256 dependency.

report["status"] = (
    "PASS"
    if report["validation_complete"]
    else "PASS_WITH_VALIDATION_GAPS"
)

save_json(REPORT, report)

files = {
    p: str(p.relative_to(OUT))
    for p in OUT.rglob("*")
    if p.is_file()
}

manifest = {
    "archive_type": "final_master_results",
    "test_evaluations": 52,
    "segmentation_bootstrap_rows": 112,
    "size_bootstrap_rows": 48,
    "files": [
        {
            "path": name,
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
        }
        for p, name in files.items()
    ],
}

with zipfile.ZipFile(
    TEMP,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6,
) as z:

    for p, name in files.items():

        z.write(p, name)

    z.writestr(
        "ARCHIVE_MANIFEST.json",
        json.dumps(manifest, indent=2),
    )

with zipfile.ZipFile(TEMP) as z:

    assert z.testzip() is None

    for entry in manifest["files"]:

        data = z.read(entry["path"])

        assert len(data) == entry["bytes"]

        assert sha_bytes(data) == entry["sha256"]

TEMP.replace(ZIP)

backup_report = {
    "status": "PASS",
    "analysis_status": report["status"],
    "backup_zip": str(ZIP),
    "backup_zip_sha256": sha256(ZIP),
    "backup_zip_bytes": ZIP.stat().st_size,
    "backup_integrity": "PASS",
    "backup_manifest_hashes_verified": True,
    "archived_files_verified": len(files),
    "report": str(REPORT),
    "report_sha256": sha256(REPORT),
}

BACKUP_REPORT = (
    WORK / f"FINAL_MASTER_RESULTS_{STAMP}_BACKUP_REPORT.json"
)

save_json(
    BACKUP_REPORT,
    backup_report,
)

save_json(
    ROOT / "latest_master_results.json",
    {
        "status": report["status"],
        "report": str(REPORT),
        "report_sha256": sha256(REPORT),
        "backup_report": str(BACKUP_REPORT),
        "backup_zip": str(ZIP),
        "backup_zip_sha256": sha256(ZIP),
    },
)

STACK.close()

print("[PASS] ZIP integrity")
print("[PASS] Manifest SHA256")
print("[PASS] Backup sidecar generated")


# ============================================================
# 32.16 — FINAL MASTER SUMMARY
# ============================================================

section("32.16 — FINAL MASTER SUMMARY")

print("\nFINAL ABLATION TABLE")

print(
    paper_df.to_string(index=False)
)

print("\nFINAL ARCHITECTURE COMPARISON")

print(
    architecture[arch_cols]
    .round(4)
    .to_string(index=False)
)

print("\nFINAL SIZE-RECALL TABLE")

print(
    size_paper_df.to_string(index=False)
)

print("\nFINAL mIoU CONFIDENCE INTERVALS")

print(
    miou_paper.to_string(index=False)
)

print("\nFINAL BOOTSTRAP SUMMARY")

print(
    bootstrap_summary_df.to_string(index=False)
)

print("\nFINAL REPORT:")

print(
    json.dumps(report, indent=2)
)

print("\nBACKUP REPORT:")

print(
    json.dumps(backup_report, indent=2)
)

print("\nTraining runs: 26/26")
print("Test evaluations: 52/52")
print("Segmentation bootstrap: 112/112")
print("Size-recall bootstrap: 48/48")
print("Observed delta verification: 160/160")

print(
    "Validation records:",
    len(validation_df),
    "/26",
)

print("INDEPENDENT TEST: BLOCKED_NOT_VERIFIED")
print("TRAINING STARTED: NO")
print("INFERENCE REPEATED: NO")
print("BOOTSTRAP RECOMPUTED: NO")

print(
    "CELL 32 STATUS:",
    report["status"],
)

print("\nMaster results directory:", OUT)
print("Master results ZIP:", ZIP)
print("Backup report:", BACKUP_REPORT)

print(
    "Elapsed minutes:",
    round(
        (time.perf_counter() - START) / 60,
        2,
    ),
)

print("WAIT FOR REVIEW")