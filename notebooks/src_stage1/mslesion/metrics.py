"""All evaluation metrics I use. One function, evaluate_case, scores every method in exactly the same way."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .io import bbox
from .lesions import f1_from_counts, label_lesions, match_lesions, size_bin


def dice(gt: np.ndarray, pr: np.ndarray) -> float:
    tp = np.count_nonzero(gt & pr)
    denom = np.count_nonzero(gt) + np.count_nonzero(pr)
    return 1.0 if denom == 0 else 2.0 * tp / denom


def surface_distances(gt: np.ndarray, pr: np.ndarray, spacing):
    """Returns (HD95, ASSD) in mm. (0, 0) if both empty, (nan, nan) if one is empty."""
    if not gt.any() and not pr.any():
        return 0.0, 0.0
    if not gt.any() or not pr.any():
        return np.nan, np.nan
    st = ndimage.generate_binary_structure(3, 1)
    gs = gt ^ ndimage.binary_erosion(gt, st)
    ps = pr ^ ndimage.binary_erosion(pr, st)
    dt_g = ndimage.distance_transform_edt(~gs, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~ps, sampling=spacing)
    d_pg = dt_g[ps]   # predicted surface -> GT surface
    d_gp = dt_p[gs]
    hd95 = max(np.percentile(d_pg, 95), np.percentile(d_gp, 95))
    assd = (d_pg.sum() + d_gp.sum()) / (len(d_pg) + len(d_gp))
    return float(hd95), float(assd)


def evaluate_case(gt: np.ndarray, pr: np.ndarray, spacing, lesion_cfg: dict):
    """gt, pr: boolean 3D arrays on the same grid.

    Returns (case_metrics: dict, lesion_rows: list[dict]).
    """
    assert gt.shape == pr.shape, f"shape mismatch {gt.shape} vs {pr.shape}"
    sl = bbox(gt | pr, margin=3)          # crop: identical results, much faster
    gt, pr = gt[sl], pr[sl]
    vv = float(np.prod(spacing))
    edges = lesion_cfg["size_bins_mm3"]
    names = lesion_cfg["size_bin_names"]

    tp = np.count_nonzero(gt & pr)
    n_g, n_p = np.count_nonzero(gt), np.count_nonzero(pr)
    hd95, assd = surface_distances(gt, pr, spacing)
    vol_g, vol_p = n_g * vv / 1000.0, n_p * vv / 1000.0

    out = dict(
        dice=dice(gt, pr),
        voxel_ppv=tp / n_p if n_p else np.nan,
        voxel_tpr=tp / n_g if n_g else np.nan,
        hd95=hd95, assd=assd,
        vol_gt_ml=vol_g, vol_pred_ml=vol_p,
        avd=abs(vol_p - vol_g) / vol_g if vol_g else np.nan,
    )

    g_lab, g_cnt, g_vol = label_lesions(gt, vv, lesion_cfg["min_size_mm3"], lesion_cfg["connectivity"])
    p_lab, p_cnt, p_vol = label_lesions(pr, vv, lesion_cfg["min_size_mm3"], lesion_cfg["connectivity"])
    m = match_lesions(g_lab, g_cnt, p_lab, p_cnt, lesion_cfg["iou_threshold"])

    n_gt, n_pr = len(g_cnt), len(p_cnt)
    tp_l = int((m["gt_match"] >= 0).sum())
    sens, ppv, f1 = f1_from_counts(tp_l, n_gt, tp_l, n_pr)
    tp_g_any, tp_p_any = int(m["gt_detected_any"].sum()), int(m["pr_tp_any"].sum())
    sens_a, ppv_a, f1_a = f1_from_counts(tp_g_any, n_gt, tp_p_any, n_pr)
    matched_dice = m["gt_dice"][m["gt_match"] >= 0]

    out.update(
        n_gt_lesions=n_gt, n_pred_lesions=n_pr, tp_lesions=tp_l,
        fn_lesions=n_gt - tp_l, fp_per_scan=n_pr - tp_l,
        sens_l=sens, ppv_l=ppv, f1_l=f1,
        sens_l_any=sens_a, ppv_l_any=ppv_a, f1_l_any=f1_a, fp_per_scan_any=n_pr - tp_p_any,
        lesion_dice_mean=float(matched_dice.mean()) if len(matched_dice) else np.nan,
        lesion_dice_min=float(matched_dice.min()) if len(matched_dice) else np.nan,
        count_diff=n_pr - n_gt,
    )

    g_bin = size_bin(g_vol, edges)
    p_bin = size_bin(p_vol, edges)
    for b, name in enumerate(names):
        sel = g_bin == b
        n_b = int(sel.sum())
        out[f"n_gt_{name}"] = n_b
        out[f"tp_{name}"] = int((m["gt_match"][sel] >= 0).sum())
        out[f"sens_l_{name}"] = out[f"tp_{name}"] / n_b if n_b else np.nan
        out[f"fp_{name}"] = int(((m["pr_match"] < 0) & (p_bin == b)).sum())

    rows = []
    for i in range(n_gt):
        rows.append(dict(kind="gt", volume_mm3=float(g_vol[i]), size_bin=names[g_bin[i]],
                         detected=bool(m["gt_match"][i] >= 0), detected_any=bool(m["gt_detected_any"][i]),
                         iou=float(m["gt_iou"][i]), lesion_dice=float(m["gt_dice"][i])))
    for j in range(n_pr):
        rows.append(dict(kind="pred", volume_mm3=float(p_vol[j]), size_bin=names[p_bin[j]],
                         detected=bool(m["pr_match"][j] >= 0), detected_any=bool(m["pr_tp_any"][j]),
                         iou=np.nan, lesion_dice=np.nan))
    return out, rows
