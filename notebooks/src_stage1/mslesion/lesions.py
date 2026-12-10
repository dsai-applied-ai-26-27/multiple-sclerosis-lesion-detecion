"""Lesion = 3D connected component. I fixed these matching rules in advance (plan 7.4),
and they are the same for every method:
  * 26-connectivity
  * components < 3 mm^3 removed from BOTH prediction and ground truth
  * a predicted and a true lesion match if IoU >= 0.35, greedy one-to-one by descending IoU
  * sensitivity check: ISBI-2015 "any overlap" rule
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _structure(connectivity: int):
    rank = {6: 1, 18: 2, 26: 3}[int(connectivity)]
    return ndimage.generate_binary_structure(3, rank)


def label_lesions(mask: np.ndarray, voxel_volume_mm3: float, min_size_mm3: float = 0.0,
                  connectivity: int = 26):
    """Returns (labels int32 [0 = background, 1..n], voxel counts per lesion, volumes mm^3)."""
    lab, n = ndimage.label(mask > 0, structure=_structure(connectivity))
    if n == 0:
        return lab.astype(np.int32), np.zeros(0, np.int64), np.zeros(0)
    counts = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    vols = counts * voxel_volume_mm3
    keep = vols >= min_size_mm3
    remap = np.zeros(n + 1, dtype=np.int32)
    remap[1:][keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
    return remap[lab], counts[keep], vols[keep]


def overlap_matrix(gt_lab, n_gt, pr_lab, n_pr) -> np.ndarray:
    """inter[i, j] = number of voxels shared by GT lesion i+1 and predicted lesion j+1."""
    both = (gt_lab > 0) & (pr_lab > 0)
    idx = gt_lab[both].astype(np.int64) * (n_pr + 1) + pr_lab[both].astype(np.int64)
    inter = np.bincount(idx, minlength=(n_gt + 1) * (n_pr + 1)).reshape(n_gt + 1, n_pr + 1)
    return inter[1:, 1:]


def match_lesions(gt_lab, gt_counts, pr_lab, pr_counts, iou_threshold: float = 0.35) -> dict:
    n_gt, n_pr = len(gt_counts), len(pr_counts)
    gt_match = np.full(n_gt, -1)
    pr_match = np.full(n_pr, -1)
    gt_iou = np.zeros(n_gt)
    gt_dice = np.zeros(n_gt)
    if n_gt and n_pr:
        inter = overlap_matrix(gt_lab, n_gt, pr_lab, n_pr)
        gi, pj = np.nonzero(inter)
        iv = inter[gi, pj].astype(float)
        iou = iv / (gt_counts[gi] + pr_counts[pj] - iv)
        for k in np.argsort(-iou, kind="stable"):
            if iou[k] < iou_threshold:
                break
            g, p = gi[k], pj[k]
            if gt_match[g] < 0 and pr_match[p] < 0:
                gt_match[g], pr_match[p] = p, g
                gt_iou[g] = iou[k]
                gt_dice[g] = 2 * iv[k] / (gt_counts[g] + pr_counts[p])
        gt_any = inter.sum(1) > 0
        pr_any = inter.sum(0) > 0
    else:
        gt_any = np.zeros(n_gt, bool)
        pr_any = np.zeros(n_pr, bool)
    return dict(gt_match=gt_match, pr_match=pr_match, gt_iou=gt_iou, gt_dice=gt_dice,
                gt_detected_any=gt_any, pr_tp_any=pr_any)


def f1_from_counts(tp_gt, n_gt, tp_pr, n_pr):
    sens = tp_gt / n_gt if n_gt else np.nan
    ppv = tp_pr / n_pr if n_pr else np.nan
    if n_gt == 0 and n_pr == 0:
        f1 = 1.0
    elif tp_gt == 0 or tp_pr == 0:
        f1 = 0.0
    else:
        f1 = 2 * sens * ppv / (sens + ppv)
    return sens, ppv, f1


def size_bin(volumes_mm3: np.ndarray, edges) -> np.ndarray:
    """Bin index for each volume; edges like [0, 10, 100, 400, inf]."""
    return np.clip(np.digitize(volumes_mm3, edges[1:-1], right=False), 0, len(edges) - 2)


def quick_lesion_counts(gt_lab, gt_counts, pred_mask, voxel_volume_mm3, lesion_cfg, cand_min_iou=0.1) -> dict:
    """Lesion counts for a binary prediction against pre-labelled GT (used in grid searches).
    f1_l     : lesion F1 with the IoU >= 0.35 one-to-one rule (same as the final evaluation)
    n_gt     : true lesions;   det_iou: found with that strict rule
    det_cand : "candidate" rule - a true lesion is found if SOME predicted lesion overlaps it with
               IoU >= cand_min_iou (several true lesions may share one merged prediction). Unlike plain
               "any overlap", a huge blob covering half the brain does NOT count as finding the lesions in it.
    fp_cand  : predicted lesions that find no true lesion under the candidate rule (false alarms)
    det_any  : ISBI "any overlap" (for information only - fooled by huge blobs at very low thresholds)
    fp_vol   : predicted lesion volume (mm^3) outside the true lesions
    """
    pr_lab, pr_counts, _ = label_lesions(pred_mask, voxel_volume_mm3, lesion_cfg["min_size_mm3"],
                                         lesion_cfg["connectivity"])
    m = match_lesions(gt_lab, gt_counts, pr_lab, pr_counts, lesion_cfg["iou_threshold"])
    tp = int((m["gt_match"] >= 0).sum())
    n_gt, n_pr = len(gt_counts), len(pr_counts)
    if n_gt and n_pr:
        inter = overlap_matrix(gt_lab, n_gt, pr_lab, n_pr).astype(float)
        iou = inter / (gt_counts[:, None] + pr_counts[None, :] - inter)
        det_cand = int((iou.max(1) >= cand_min_iou).sum())
        fp_cand = int((iou.max(0) < cand_min_iou).sum())
    else:
        det_cand, fp_cand = 0, n_pr
    fp_vol = float(((pr_lab > 0) & (gt_lab == 0)).sum() * voxel_volume_mm3)
    return dict(f1_l=f1_from_counts(tp, n_gt, tp, n_pr)[2], n_gt=n_gt, det_iou=tp, det_cand=det_cand,
                det_any=int(m["gt_detected_any"].sum()), n_pr=n_pr, fp_cand=fp_cand, fp_vol=fp_vol)


def quick_lesion_f1(gt_lab, gt_counts, pred_mask, voxel_volume_mm3, lesion_cfg) -> float:
    """Lesion-wise F1 for a binary prediction against pre-labelled GT (used in grid searches)."""
    return quick_lesion_counts(gt_lab, gt_counts, pred_mask, voxel_volume_mm3, lesion_cfg)["f1_l"]
