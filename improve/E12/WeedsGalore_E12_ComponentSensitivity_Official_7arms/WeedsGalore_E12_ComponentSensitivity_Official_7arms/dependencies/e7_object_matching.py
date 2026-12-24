from fractions import Fraction

import numpy as np
from scipy import ndimage


def area_bin(area):
    if area <= 0:
        raise ValueError("Object area must be positive")
    if area <= 45:
        return "small"
    if area <= 147:
        return "medium"
    return "large"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def object_geometry(gt_ids, predicted_weed, valid):
    gt_ids = np.asarray(gt_ids)
    predicted_weed = np.asarray(predicted_weed)
    valid = np.asarray(valid)
    if gt_ids.ndim != 2 or gt_ids.shape != predicted_weed.shape or gt_ids.shape != valid.shape:
        raise ValueError("GT, prediction and valid mask must share a 2-D grid")
    if not np.issubdtype(gt_ids.dtype, np.integer) or np.any(gt_ids < 0):
        raise ValueError("Expected nonnegative integer GT IDs")
    if predicted_weed.dtype != np.bool_ or valid.dtype != np.bool_:
        raise ValueError("Pass boolean predicted_weed and valid masks")

    # gt_ids supplied by caller: official IDs restricted to semantic weed.
    gt = np.where(valid, gt_ids, 0)
    pred, _ = ndimage.label(predicted_weed & valid, structure=np.ones((3, 3), dtype=bool))

    def areas(labels):
        ids, counts = np.unique(labels[labels > 0], return_counts=True)
        return dict(zip(map(int, ids), map(int, counts)))

    gt_area = areas(gt)
    pred_area = areas(pred)
    common = (gt > 0) & (pred > 0)
    edges = []
    if common.any():
        pair_ids = np.column_stack((pred[common], gt[common]))
        pairs, counts = np.unique(pair_ids, axis=0, return_counts=True)
        for (pid, gid), intersection in zip(pairs, counts):
            pid, gid, intersection = int(pid), int(gid), int(intersection)
            union = pred_area[pid] + gt_area[gid] - intersection
            edges.append((pid, gid, intersection, union))
    return pred, gt_area, pred_area, edges


def match_objects(gt_area, pred_area, edges, threshold):
    cutoff = Fraction(str(threshold))
    if not 0 < cutoff <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")

    # Exact fractional ordering keeps ties and threshold boundaries reproducible.
    eligible = []
    for pid, gid, inter, union in edges:
        iou = Fraction(inter, union)
        if iou >= cutoff:
            eligible.append((iou, pid, gid, inter, union))
    eligible.sort(key=lambda row: (-row[0], row[1], row[2]))

    used_pred, used_gt, matches = set(), set(), []
    for iou, pid, gid, inter, union in eligible:
        if pid in used_pred or gid in used_gt:
            continue
        used_pred.add(pid)
        used_gt.add(gid)
        matches.append(dict(pred_id=pid, gt_id=gid, intersection=inter,
                            union=union, iou=float(iou),
                            gt_area=gt_area[gid], pred_area=pred_area[pid]))

    fn_ids = sorted(set(gt_area) - used_gt)
    fp_ids = sorted(set(pred_area) - used_pred)
    tp, fn, fp = len(matches), len(fn_ids), len(fp_ids)
    total_iou = sum(row["iou"] for row in matches)
    return dict(matches=matches, fn_ids=fn_ids, fp_ids=fp_ids,
                tp=tp, fp=fp, fn=fn, n_gt=len(gt_area), n_pred=len(pred_area),
                sum_matched_iou=total_iou,
                mean_matched_iou=ratio(total_iou, tp),
                mean_iou_all_gt=ratio(total_iou, len(gt_area)),
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn), count_error=len(pred_area)-len(gt_area))
