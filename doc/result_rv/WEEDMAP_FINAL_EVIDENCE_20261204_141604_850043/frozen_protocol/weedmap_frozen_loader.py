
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
