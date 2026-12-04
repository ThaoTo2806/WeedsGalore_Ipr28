# 36D.2 — CHECKPOINT VERIFICATION
# ============================================================

section("36D.2 — CHECKPOINT VERIFICATION")

checkpoints = load_json(
    PIXEL / "verified_checkpoints.json"
)

assert len(checkpoints) == 25

checkpoint_inventory = []

for arm, source in ARMS.items():

    for seed in range(5):

        key = f"{arm}/seed{seed}"

        assert key in checkpoints, key

        record = checkpoints[key]

        ckpt = Path(record["checkpoint"])
        cfg = Path(record["config"])

        assert ckpt.is_file(), ckpt
        assert cfg.is_file(), cfg

        assert sha256_file(ckpt) == (
            record["checkpoint_sha256"]
        )

        assert sha256_file(cfg) == (
            record["config_sha256"]
        )

        config = load_json(cfg)

        expected_refine = source != "baseline"

        # Read config values from top-level or
        # common nested configuration dictionaries.


        def config_value(name):

            value, matches = resolve_config_value(
                config,
                name,
                key
            )

            return value

        assert config_value("backbone") == "b2"
        assert int(config_value("seed")) == seed

        assert config_value(
            "use_low_level_refine"
        ) == expected_refine

        assert config_value(
            "use_multiscale_fusion"
        ) is True

        if expected_refine:

            assert config_value(
                "llr_source"
            ) == source

        checkpoint_inventory.append({
            "arm": arm,
            "seed": seed,
            "llr_source": source,
            "use_low_level_refine": expected_refine,
            "checkpoint": str(ckpt),
            "config": str(cfg),
            "checkpoint_sha256": record[
                "checkpoint_sha256"
            ],
            "config_sha256": record[
                "config_sha256"
            ],
        })

        print(key, "| SHA256 + CONFIG PASS")

assert len(checkpoint_inventory) == 25

assert len({
    r["checkpoint_sha256"]
    for r in checkpoint_inventory
}) == 25

save_json(
    OUT / "checkpoint_inventory.json",
    checkpoint_inventory
)

print("\nCHECKPOINTS VERIFIED: 25/25")

# ============================================================
# 36D.3 — CREATE ISOLATED EVALUATION LOADER
#
# Do not modify the existing repository loader.
# Color GT is the primary semantic source.
# Spectral support defines the evaluation region.
# ============================================================

section("36D.3 — CREATE EVALUATION LOADER")

LOADER_SOURCE = r'''
from pathlib import Path
from PIL import Image
import numpy as np

BANDS = ("R", "G", "B", "NIR", "RE")
SHAPE = (360, 480)
IGNORE_INDEX = -1

COLOR_MAPPING = {
    (0, 0, 0): 0,
    (0, 255, 0): 1,
    (255, 0, 0): 2,
}

def read_raw_png(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(str(path))

    with Image.open(path) as im:

        if im.format != "PNG":
            raise ValueError(f"Expected PNG: {path}")

        return np.array(im)


def read_color_png(path):

    with Image.open(path) as im:

        if im.format != "PNG":
            raise ValueError(f"Expected PNG: {path}")

        if (
            "A" in im.getbands()
            or "transparency" in im.info
        ):

            rgba = np.array(im.convert("RGBA"))

            if not np.all(rgba[..., 3] == 255):
                raise ValueError(
                    f"Unexpected transparency: {path}"
                )

        arr = np.array(im.convert("RGB"))

    if arr.shape != (*SHAPE, 3):
        raise ValueError(f"Invalid color shape: {path}")

    if arr.dtype != np.uint8:
        raise ValueError(f"Invalid color dtype: {path}")

    return arr


def decode_color_target(color):

    if color.shape != (*SHAPE, 3):
        raise ValueError("Invalid color target shape")

    target = np.full(
        SHAPE,
        IGNORE_INDEX,
        dtype=np.int64
    )

    for rgb, cls in COLOR_MAPPING.items():

        matches = np.all(
            color == np.asarray(
                rgb, dtype=np.uint8
            ),
            axis=-1
        )

        target[matches] = cls

    if np.any(target == IGNORE_INDEX):
        raise ValueError("Unknown ground truth color")

    return target


def load_frame(data_root, scene, frame):

    root = Path(data_root) / scene

    channels = []

    for band in BANDS:

        path = root / "tile" / band / f"{frame}.png"

        arr = read_raw_png(path)

        if arr.shape != SHAPE:
            raise ValueError(
                f"Invalid band shape: {path}"
            )

        if arr.dtype != np.uint8:
            raise ValueError(
                f"Invalid band dtype: {path}"
            )

        channels.append(arr)

    raw = np.stack(channels, axis=0)

    color = read_color_png(
        root / "groundtruth"
        / f"{scene}_{frame}_GroundTruth_color.png"
    )

    imap = read_raw_png(
        root / "groundtruth"
        / f"{scene}_{frame}_GroundTruth_iMap.png"
    )

    mask = read_raw_png(
        root / "mask" / f"{frame}.png"
    )

    if imap.shape != SHAPE or mask.shape != SHAPE:
        raise ValueError("Annotation shape mismatch")

    if not np.issubdtype(imap.dtype, np.integer):
        raise ValueError("Invalid iMap dtype")

    if mask.dtype != np.uint8:
        raise ValueError("Invalid mask dtype")

    if not np.isin(imap, [0, 2, 10000]).all():
        raise ValueError("Unexpected iMap code")

    if not np.isin(mask, [0, 255]).all():
        raise ValueError("Unexpected mask code")

    target = decode_color_target(color)

    # iMap is used ONLY for consistency checks.
    # It is NOT the primary semantic label source.

    if not np.array_equal(
        target == 0, imap == 0
    ):
        raise ValueError("Black / iMap mismatch")

    if not np.array_equal(
        target == 1, imap == 10000
    ):
        raise ValueError("Green / iMap mismatch")

    if not np.array_equal(
        target == 2, imap == 2
    ):
        raise ValueError("Red / iMap mismatch")

    # Empirical image-support definition.
    # Not a claim that the official README is wrong
    # for every possible release of WeedMap.

    valid = np.any(raw != 0, axis=0)

    if not np.array_equal(valid, mask == 0):
        raise ValueError("Mask / spectral support mismatch")

    excluded_fg = int(
        np.sum((target > 0) & ~valid)
    )

    target[~valid] = IGNORE_INDEX

    image = raw.astype(np.float32) / 255.0

    if not np.isfinite(image).all():
        raise ValueError("Nonfinite input")

    if image.min() < 0 or image.max() > 1:
        raise ValueError("Input outside [0,1]")

    return {
        "scene": scene,
        "frame": frame,
        "image": image,
        "target": target,
        "valid": valid,
        "valid_pixels": int(valid.sum()),
        "ignore_pixels": int((~valid).sum()),
        "excluded_foreground_pixels": excluded_fg,
    }


def confusion_matrix(target, prediction):

    if target.shape != prediction.shape:
        raise ValueError("Prediction / target shape mismatch")

    if not np.isin(target, [-1, 0, 1, 2]).all():
        raise ValueError("Unexpected target class")

    if not np.issubdtype(prediction.dtype, np.integer):
        raise ValueError("Prediction must be integer")

    if not np.isin(prediction, [0, 1, 2]).all():
        raise ValueError("Unexpected prediction class")

    valid = target != IGNORE_INDEX

    gt = target[valid].astype(np.int64)
    pred = prediction[valid].astype(np.int64)

    return np.bincount(
        3 * gt + pred,
        minlength=9
    ).reshape(3, 3)


def safe_divide(a, b):

    if b == 0:
        return float("nan")

    return float(a / b)


def metrics_from_confusion(cm):

    cm = np.asarray(cm, dtype=np.int64)

    if cm.shape != (3, 3):
        raise ValueError("Expected 3x3 confusion matrix")

    if np.any(cm < 0):
        raise ValueError("Negative confusion count")

    tp = np.diag(cm)
    gt = cm.sum(axis=1)
    pred = cm.sum(axis=0)

    union = gt + pred - tp

    iou = np.array([
        safe_divide(tp[i], union[i])
        for i in range(3)
    ])

    # Fixed three-class mIoU.
    # Undefined classes are not silently dropped.

    miou = (
        float(iou.mean())
        if np.isfinite(iou).all()
        else float("nan")
    )

    return {
        "mIoU": miou,
        "IoU_bg": float(iou[0]),
        "IoU_crop": float(iou[1]),
        "IoU_weed": float(iou[2]),
        "Precision_weed": safe_divide(tp[2], pred[2]),
        "Recall_weed": safe_divide(tp[2], gt[2]),
        "support_bg": int(gt[0]),
        "support_crop": int(gt[1]),
        "support_weed": int(gt[2]),
        "valid_pixels": int(cm.sum()),
    }


def d4_transform(x, k, flip):

    import torch

    if flip:
        x = torch.flip(x, dims=(-1,))

    return torch.rot90(
        x, k, dims=(-2, -1)
    )


def d4_inverse(x, k, flip):

    import torch

    x = torch.rot90(
        x, -k, dims=(-2, -1)
    )

    if flip:
        x = torch.flip(x, dims=(-1,))

    return x
'''

loader_path = OUT / "weedmap_frozen_loader.py"

loader_path.write_text(
    LOADER_SOURCE,
    encoding="utf-8"
)

spec = importlib.util.spec_from_file_location(
    "weedmap_frozen_loader",
    loader_path
)

loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)

print("Isolated loader created:", loader_path)
print("Original repository loader modified: NO")

# ============================================================
# 36D.4 — VALIDATE ALL 970 FRAMES
# ============================================================

section("36D.4 — FULL LOADER VALIDATION")

canonical_hashes = load_json(
    PIXEL / "canonical_data_sha256.json"
)

assert len(canonical_hashes) == 7760

frame_inventory = []
scene_inventory = []

global_counts = np.zeros(3, dtype=np.int64)

global_valid = 0
global_ignore = 0
global_excluded_fg = 0

verified_data_files = set()

for scene, expected in EXPECTED.items():

    root = DATA / scene

    frames = sorted(
        p.stem
        for p in (root / "tile" / "R").glob(
            "frame*.png"
        )
    )

    assert len(frames) == expected["total"]

    scene_counts = np.zeros(3, dtype=np.int64)

    scene_valid = 0
    scene_ignore = 0
    scene_effective = 0
    scene_empty = 0
    scene_excluded_fg = 0

    for frame in frames:

        paths = [
            root / "tile" / b / f"{frame}.png"
            for b in BANDS
        ]

        paths.extend([
            root / "groundtruth"
            / f"{scene}_{frame}_GroundTruth_color.png",

            root / "groundtruth"
            / f"{scene}_{frame}_GroundTruth_iMap.png",

            root / "mask" / f"{frame}.png",
        ])

        for path in paths:

            rel = path.relative_to(DATA).as_posix()

            assert rel in canonical_hashes, rel

            assert sha256_file(path) == (
                canonical_hashes[rel]
            ), f"Data SHA mismatch: {rel}"

            verified_data_files.add(rel)

        item = loader.load_frame(
            DATA, scene, frame
        )

        x = item["image"]
        y = item["target"]
        valid = item["valid"]

        assert x.shape == (5, 360, 480)
        assert x.dtype == np.float32

        assert y.shape == (360, 480)
        assert y.dtype == np.int64

        assert valid.dtype == np.bool_

        assert np.array_equal(
            y != -1, valid
        )

        counts = np.bincount(
            y[valid],
            minlength=3
        ).astype(np.int64)

        n_valid = item["valid_pixels"]
        n_ignore = item["ignore_pixels"]

        assert int(counts.sum()) == n_valid
        assert n_valid + n_ignore == 172800

        effective = n_valid > 0

        scene_effective += int(effective)
        scene_empty += int(not effective)

        scene_counts += counts

        scene_valid += n_valid
        scene_ignore += n_ignore

        scene_excluded_fg += item[
            "excluded_foreground_pixels"
        ]

        frame_inventory.append({
            "scene": scene,
            "frame": frame,
            "frame_id": f"{scene}_{frame}",
            "effective": bool(effective),
            "valid_pixels": n_valid,
            "ignore_pixels": n_ignore,
            "background_pixels": int(counts[0]),
            "crop_pixels": int(counts[1]),
            "weed_pixels": int(counts[2]),
            "excluded_foreground_pixels": item[
                "excluded_foreground_pixels"
            ],
        })

    assert scene_effective == expected["effective"]

    global_counts += scene_counts
    global_valid += scene_valid
    global_ignore += scene_ignore
    global_excluded_fg += scene_excluded_fg

    rec = {
        "scene": scene,
        "total_frames": len(frames),
        "effective_frames": scene_effective,
        "empty_frames": scene_empty,
        "valid_pixels": scene_valid,
        "ignore_pixels": scene_ignore,
        "background_pixels": int(scene_counts[0]),
        "crop_pixels": int(scene_counts[1]),
        "weed_pixels": int(scene_counts[2]),
        "excluded_foreground_pixels": scene_excluded_fg,
    }

    scene_inventory.append(rec)

    print(json.dumps(rec, indent=2))

assert len(frame_inventory) == 970
assert len(verified_data_files) == 7760

effective_inventory = [
    r for r in frame_inventory
    if r["effective"]
]

empty_inventory = [
    r for r in frame_inventory
    if not r["effective"]
]

assert len(effective_inventory) == 557
assert len(empty_inventory) == 413

assert global_valid == EXPECTED_VALID
assert global_ignore == EXPECTED_IGNORE

assert np.array_equal(
    global_counts,
    EXPECTED_COUNTS
)

assert global_excluded_fg == 946

assert global_valid + global_ignore == (
    970 * 360 * 480
)

save_json(
    OUT / "all_frames_inventory.json",
    frame_inventory
)

save_json(
    OUT / "effective_frames_inventory.json",
    effective_inventory
)

save_json(
    OUT / "empty_frames_inventory.json",
    empty_inventory
)

save_json(
    OUT / "scene_inventory.json",
    scene_inventory
)

pd.DataFrame(frame_inventory).to_csv(
    OUT / "all_frames_inventory.csv",
    index=False
)

pd.DataFrame(scene_inventory).to_csv(
    OUT / "scene_inventory.csv",
    index=False
)

print("\nGLOBAL LOADER AUDIT")

print("All frames:", len(frame_inventory))
print("Effective frames:", len(effective_inventory))
print("Empty frames:", len(empty_inventory))

print("Canonical SHA256:",
      len(verified_data_files), "/7760")

print("Valid pixels:", global_valid)
print("Ignore pixels:", global_ignore)

print("Background:", int(global_counts[0]))
print("Crop:", int(global_counts[1]))
print("Weed:", int(global_counts[2]))

print("Foreground pixels excluded in padding:",
      global_excluded_fg)

print("FULL LOADER VALIDATION: PASS")

# ============================================================
# 36D.5 — D4 RECTANGULAR GEOMETRY TEST
#
# Synthetic tensors only.
# No checkpoint/model forward.
# ============================================================

section("36D.5 — D4 RECTANGULAR GEOMETRY TEST")

x = torch.arange(
    5 * 360 * 480,
    dtype=torch.float32
).reshape(1, 5, 360, 480)

logits = torch.arange(
    3 * 360 * 480,
    dtype=torch.float32
).reshape(1, 3, 360, 480)

d4_views = []
d4_records = []
unique_views = set()

for flip in (False, True):

    for k in range(4):

        transformed = loader.d4_transform(
            x, k, flip
        )

        restored = loader.d4_inverse(
            transformed, k, flip
        )

        assert torch.equal(restored, x)

        expected_shape = (
            (1, 5, 360, 480)
            if k % 2 == 0
            else (1, 5, 480, 360)
        )

        assert tuple(
            transformed.shape
        ) == expected_shape

        view_sha = hashlib.sha256(
            transformed.contiguous()
            .numpy().tobytes()
        ).hexdigest()

        unique_views.add(view_sha)

        transformed_logits = loader.d4_transform(
            logits, k, flip
        )

        restored_logits = loader.d4_inverse(
            transformed_logits, k, flip
        )

        assert torch.equal(
            restored_logits, logits
        )

        d4_views.append(restored_logits)

        rec = {
            "rotation_k": k,
            "horizontal_flip": flip,
            "input_shape": list(transformed.shape),
            "inverse_exact": True,
        }

        d4_records.append(rec)

        print(
            f"flip={flip}, k={k}",
            "| shape:", tuple(transformed.shape),
            "| inverse PASS"
        )

assert len(unique_views) == 8

mean_logits = torch.stack(
    d4_views, dim=0
).mean(dim=0)

assert torch.equal(
    mean_logits, logits
)

save_json(
    OUT / "d4_geometry_validation.json",
    {
        "views": d4_records,
        "unique_views": len(unique_views),
        "inverse_exact": True,
        "mean_logits_exact": True,
        "model_forward_executed": False,
    }
)

print("D4 geometry: 8/8 PASS")
print("D4 inverse alignment: PASS")
print("D4 mean logits: PASS")
print("Model forward executed: NO")

# ============================================================
# 36D.6 — CONFUSION MATRIX AND METRIC TESTS
# ============================================================

section("36D.6 — METRIC VALIDATION")

gt = np.array([
    [0, 0, 1],
    [1, 2, 2],
    [-1, -1, 2],
], dtype=np.int64)

pred = np.array([
    [0, 2, 1],
    [0, 2, 1],
    [2, 0, 2],
], dtype=np.int64)

expected_cm = np.array([
    [1, 0, 1],
    [1, 1, 0],
    [0, 1, 2],
], dtype=np.int64)

cm = loader.confusion_matrix(
    gt, pred
)

assert np.array_equal(
    cm, expected_cm
)

assert int(cm.sum()) == 7

metrics = loader.metrics_from_confusion(cm)

expected_iou = np.array([
    1/3,
    1/3,
    2/4,
])

assert np.allclose(
    [
        metrics["IoU_bg"],
        metrics["IoU_crop"],
        metrics["IoU_weed"],
    ],
    expected_iou
)

assert np.isclose(
    metrics["mIoU"],
    expected_iou.mean()
)

assert np.isclose(
    metrics["Precision_weed"], 2/3
)

assert np.isclose(
    metrics["Recall_weed"], 2/3
)

# Perfect synthetic prediction.

perfect_cm = np.diag(
    [100, 20, 10]
).astype(np.int64)

perfect_metrics = loader.metrics_from_confusion(
    perfect_cm
)

assert perfect_metrics["mIoU"] == 1.0
assert perfect_metrics["IoU_weed"] == 1.0

# All-ignore target.

ignore_gt = np.full(
    (4, 5), -1, dtype=np.int64
)

ignore_pred = np.zeros(
    (4, 5), dtype=np.int64
)

empty_cm = loader.confusion_matrix(
    ignore_gt, ignore_pred
)

assert empty_cm.sum() == 0

empty_metrics = loader.metrics_from_confusion(
    empty_cm
)

assert np.isnan(empty_metrics["mIoU"])

# Undefined foreground class.
# Must not silently average fewer classes.

absent_cm = np.diag(
    [100, 20, 0]
).astype(np.int64)

absent_metrics = loader.metrics_from_confusion(
    absent_cm
)

assert np.isnan(absent_metrics["IoU_weed"])
assert np.isnan(absent_metrics["mIoU"])

# Validate pooled confusion additivity.

cm_a = loader.confusion_matrix(
    gt[:2], pred[:2]
)

cm_b = loader.confusion_matrix(
    gt[2:], pred[2:]
)

assert np.array_equal(
    cm_a + cm_b, cm
)

metric_tests = {
    "confusion_matrix_orientation": "rows_gt_columns_pred",
    "known_confusion_matrix": cm.tolist(),
    "known_metrics": metrics,
    "ignore_exclusion_pass": True,
    "perfect_prediction_pass": True,
    "undefined_metric_pass": True,
    "pooled_confusion_additivity_pass": True,
}

save_json(
    OUT / "metric_validation.json",
    metric_tests
)

print("Confusion matrix: PASS")
print(cm)

print(json.dumps(metrics, indent=2))

print("Ignore exclusion: PASS")
print("Perfect prediction: PASS")
print("Undefined metric handling: PASS")
print("Pooled confusion additivity: PASS")

# ============================================================
# 36D.7 — SOURCE CODE PROVENANCE
# ============================================================

section("36D.7 — SOURCE CODE PROVENANCE")

source_paths = resolved_source_paths

source_inventory = []

for path in source_paths:

    assert path.is_file(), path

    source_inventory.append({
        "path": str(path),
        "sha256": sha256_file(path),
    })

    print(
        path.relative_to(REPO),
        "| SHA256:", sha256_file(path)
    )

git_head = subprocess.check_output(
    ["git", "-C", str(REPO), "rev-parse", "HEAD"],
    text=True
).strip()

git_status = subprocess.check_output(
    [
        "git", "-C", str(REPO),
        "status", "--porcelain",
        "--untracked-files=no"
    ],
    text=True
).strip()

save_json(
    OUT / "source_provenance.json",
    {
        "git_head": git_head,
        "tracked_git_status": git_status,
        "source_files": source_inventory,
        "isolated_loader_sha256": sha256_file(
            loader_path
        ),
    }
)

print("Git HEAD:", git_head)
print("Tracked git status:", git_status or "CLEAN")

# ============================================================
# 36D.8 — FREEZE FINAL PROTOCOL
# ============================================================

section("36D.8 — FINAL PROTOCOL FREEZE")

protocol = {
    "protocol_version": "weedmap_zero_shot_v1",

    "status": "FROZEN_PENDING_MODEL_SMOKE_TEST",

    "frozen_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "source_dataset": "WeedsGalore",
    "target_dataset": "WeedMap RedEdge",

    "target_crop": "sugar_beet",
    "source_crop": "maize",

    "evaluation_type": (
        "exploratory_zero_shot_cross_dataset"
    ),

    "previous_target_dataset_exposure": True,
    "untouched_independent_test": False,

    "training": False,
    "fine_tuning": False,
    "target_based_model_selection": False,
    "target_based_threshold_tuning": False,
    "target_based_normalization": False,

    "scenes": list(EXPECTED),

    "total_frames": 970,
    "effective_frames": 557,
    "empty_padding_frames": 413,

    "scene_inventory": scene_inventory,

    "checkpoint_type": "final_ema",
    "checkpoint_count": 25,
    "arms": ARMS,
    "seeds": list(range(5)),

    "strict_checkpoint_loading": True,

    "input": {
        "band_order": BANDS,
        "shape_chw": [5, 360, 480],
        "dtype": "float32",
        "scaling": "uint8_divide_255",
        "resize": False,
        "additional_normalization": False,
        "batch_size": 1,
        "precision": "fp32",
        "autocast": False,
        "augmentation": False,
        "model_mode": "eval",
    },

    "semantic_target": {
        "primary_source": "GroundTruth_color.png",

        "color_mapping": {
            "0,0,0": 0,
            "0,255,0": 1,
            "255,0,0": 2,
        },

        "classes": [
            "background", "crop", "weed"
        ],

        "imap_used_for_semantic_labels": False,
        "imap_used_for_consistency_check": True,

        "observed_imap_color_mapping": {
            "0": "black",
            "2": "red",
            "10000": "green",
        },

        "official_readme_conflict": True,

        "decision_basis": (
            "Official documented color semantics "
            "and exact color-iMap correspondence "
            "over all 970 frames."
        ),

        "author_confirmation_received": False,
    },

    "valid_region": {
        "definition": "any_raw_band_nonzero",

        "equivalent_observed_mask_value": 0,

        "mask_spectral_support_agreement": 1.0,

        "official_readme_mask_conflict": True,

        "author_confirmation_received": False,

        "ignore_index": -1,

        "valid_pixels": global_valid,
        "ignore_pixels": global_ignore,

        "excluded_foreground_pixels": (
            global_excluded_fg
        ),

        "excluded_weed_pixels": 579,
        "excluded_crop_pixels": 367,

        "empty_frame_policy": (
            "retain_in_inventory_skip_inference"
        ),
    },

    "ground_truth_support": {
        "background": int(global_counts[0]),
        "crop": int(global_counts[1]),
        "weed": int(global_counts[2]),
    },

    "prediction": {
        "output_shape_hw": [360, 480],
        "rule": "argmax",
        "weed_bias": 0.0,
        "tta_modes": ["none", "d4"],
        "d4_views": 8,
        "d4_transform_order": (
            "horizontal_flip_then_rot90"
        ),
        "d4_inverse_order": (
            "rot90_inverse_then_horizontal_flip"
        ),
        "d4_aggregation": (
            "mean_inverse_aligned_logits"
        ),
        "reuse_identity_view_for_none": True,
    },

    "metrics": {
        "primary": ["mIoU", "IoU_weed"],

        "secondary": [
            "IoU_bg",
            "IoU_crop",
            "Precision_weed",
            "Recall_weed",
        ],

        "confusion_matrix_orientation": (
            "rows_gt_columns_prediction"
        ),

        "aggregation": (
            "pooled_confusion_per_seed_then_mean_sd"
        ),

        "seed_sd_ddof": 1,

        "per_scene_metrics": True,

        "undefined_metric_policy": (
            "NaN_if_denominator_zero"
        ),

        "miou_definition": (
            "fixed_three_class_mean;"
            "NaN_if_any_class_IoU_undefined"
        ),

        "boundary_f1_planned": False,
        "instance_size_metrics_planned": False,

        "scene_selection_by_predictions": False,
    },

    "limitations": {
        "previous_dataset_exposure": True,
        "independent_untouched_test": False,
        "official_imap_semantics_conflict": True,
        "official_mask_polarity_conflict": True,
        "spectral_coregistration_verified": False,
        "radiometric_equivalence_verified": False,
        "semantic_mapping_author_confirmed": False,
        "mask_polarity_author_confirmed": False,
        "annotation_completeness_verified": False,
    },

    "planned_evaluation_combinations": 50,

    "planned_image_mode_results": 25 * 557 * 2,

    "planned_model_forward_calls": 25 * 557 * 8,

    "protocol_frozen": True,

    "model_smoke_test_completed": False,
    "full_inference_authorized": False,

    "git_head": git_head,

    "loader_sha256": sha256_file(loader_path),

    "checkpoint_inventory_sha256": sha256_file(
        OUT / "checkpoint_inventory.json"
    ),

    "effective_inventory_sha256": sha256_file(
        OUT / "effective_frames_inventory.json"
    ),

    "canonical_data_manifest_sha256": sha256_file(
        PIXEL / "canonical_data_sha256.json"
    ),

    "source_provenance_sha256": sha256_file(
        OUT / "source_provenance.json"
    ),

    "readme_sha256": sha256_file(readme),

    "cell36c_report_sha256": sha256_file(
        RECON / "cell36c_report.json"
    ),
}

protocol_path = OUT / "FROZEN_PROTOCOL.json"

save_json(protocol_path, protocol)

protocol_sha = sha256_file(protocol_path)

(OUT / "FROZEN_PROTOCOL.sha256").write_text(
    f"{protocol_sha}  FROZEN_PROTOCOL.json\n",
    encoding="utf-8"
)

print(json.dumps(protocol, indent=2))

print("\nPROTOCOL SHA256:", protocol_sha)

# ============================================================
# 36D.9 — FINAL REPORT & EVIDENCE MANIFEST
# ============================================================

section("36D.9 — FINAL REPORT")

report = {
    "cell": "36D",

    "status": "PROTOCOL_FREEZE_PASS_SMOKE_REQUIRED",

    "checkpoint_sha_verified": 25,
    "checkpoint_config_verified": 25,
    "canonical_files_sha_verified": 7760,

    "scenes": 5,
    "total_frames": 970,
    "effective_frames": 557,
    "empty_padding_frames": 413,

    "valid_pixels": global_valid,
    "ignore_pixels": global_ignore,

    "background_pixels": int(global_counts[0]),
    "crop_pixels": int(global_counts[1]),
    "weed_pixels": int(global_counts[2]),

    "excluded_foreground_pixels": (
        global_excluded_fg
    ),

    "loader_validation_pass": True,
    "d4_geometry_validation_pass": True,
    "metric_validation_pass": True,

    "semantic_source": "color_groundtruth",
    "valid_region": "any_raw_band_nonzero",

    "official_documentation_conflicts_disclosed": True,
    "dataset_author_confirmation_received": False,

    "protocol_frozen": True,
    "protocol_path": str(protocol_path),
    "protocol_sha256": protocol_sha,

    "planned_evaluation_combinations": 50,
    "planned_model_forward_calls": 111400,

    "model_smoke_test_completed": False,
    "full_inference_authorized": False,

    "training_started": False,
    "inference_started": False,

    "elapsed_seconds": round(
        time.time() - START, 2
    ),
}

save_json(
    OUT / "cell36d_report.json",
    report
)

manifest = {}

for path in sorted(OUT.rglob("*")):

    if (
        path.is_file()
        and "__pycache__" not in path.parts
        and path.name != "EVIDENCE_MANIFEST.json"
    ):

        rel = path.relative_to(OUT).as_posix()

        manifest[rel] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

save_json(
    OUT / "EVIDENCE_MANIFEST.json",
    manifest
)

for rel, record in manifest.items():

    path = OUT / rel

    assert path.stat().st_size == record["bytes"]

    assert sha256_file(path) == record["sha256"]

print(json.dumps(report, indent=2))

print("\nEVIDENCE DIRECTORY:", OUT)
print("MANIFEST FILES VERIFIED:", len(manifest))

print("\n" + "=" * 72)
print("CELL 36D — PROTOCOL FREEZE PASS")
print("=" * 72)

print("CHECKPOINTS: 25/25")
print("CANONICAL FILES: 7760/7760")
print("SCENES: 5/5")
print("FRAMES VALIDATED: 970/970")
print("EFFECTIVE FRAMES: 557")
print("EMPTY PADDING FRAMES: 413")
print("D4 GEOMETRY: PASS")
print("METRIC VALIDATION: PASS")
print("PROTOCOL FROZEN: YES")
print("MODEL SMOKE TEST: PENDING")
print("TRAINING STARTED: NO")
print("INFERENCE STARTED: NO")

print("STOP — REVIEW BEFORE GPU SMOKE TEST")