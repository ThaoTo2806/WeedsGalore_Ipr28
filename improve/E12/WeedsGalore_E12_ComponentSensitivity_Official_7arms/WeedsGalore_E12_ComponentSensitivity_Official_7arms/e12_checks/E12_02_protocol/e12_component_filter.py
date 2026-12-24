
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
