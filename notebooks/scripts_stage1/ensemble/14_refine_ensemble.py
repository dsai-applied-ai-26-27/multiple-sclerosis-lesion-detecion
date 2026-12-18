"""14 - Fix the shape of the ensemble's lesions: grow outlines that are too small, split merged blobs.

Script 13 showed that many missed lesions are not missed at all: they are found but drawn far too small
(poor_outline, predicted spot only ~29 % of the true size), or several lesions are inside one blob
(merged). Both count as a missed lesion AND a false lesion. This script fixes the shapes only:
it never removes a lesion (that is the job of stage 2).

  1. grow  : every lesion of the ensemble (p >= t) grows into the connected voxels around it with
             p >= max(t_low, rel * peak), where peak is the highest probability in that region.
             t_low = t means no growing. rel > 0 stops very confident lesions from growing too far.
             The original lesion is always kept, so nothing gets smaller.
  1b. keep apart (sep): growing can make neighbouring lesions touch and become one blob. With sep, every
             original lesion grows on its own (watershed from the original lesions), and where two grown
             lesions meet, the grown voxels on the border are removed, so they stay separate lesions.
  2. split : a blob with more than one clear peak (peaks at least h higher than the valley between them,
             "h-maxima") is cut along the valleys (watershed). The voxels on the cut are removed so the
             parts stay separate lesions under the 26-connectivity rule.

Every combination of t_low, rel, sep and h is tried on the OUT-OF-FOLD predictions of the 92 training scans
only, and the one with the best mean lesion-wise F1 (Dice as tie-breaker) is kept; if two are equal, the
gentler change wins. It is applied once to the test scans. The probabilities are not changed, only the masks.

Version 1 (without sep) was saved as ensemble_refined. Version 2 adds sep and is saved under its own name,
so both stay available and both are reported:
    python notebooks/scripts_stage1/ensemble/14_refine_ensemble.py --name ensemble_refined_v2

Output: predictions/<name>/{oof,test}/  (mask + the unchanged ensemble probability)
        results/refine_grid[_<name>].csv   (every combination: F1, Dice, lesion sensitivity, false lesions per scan)
        results/refine_choice[_<name>].json
Then:   python notebooks/scripts_stage1/evaluation/11_evaluate.py --split oof && python notebooks/scripts_stage1/evaluation/11_evaluate.py --split test
        python notebooks/scripts_stage1/evaluation/13_missed_lesions.py --method <name>
"""
import _common  # noqa: F401
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from mslesion.config import base_parser, load_config
from mslesion.io import bbox, load_mask, load_prob, pred_paths, read_index, read_splits, save_prediction
from mslesion.lesions import _structure, label_lesions, quick_lesion_counts
from mslesion.logging_utils import get_logger
from mslesion.metrics import dice

SOURCE = "ensemble"
T_LOW = [None, 0.30, 0.25, 0.20, 0.15, 0.10, 0.075, 0.05]   # None = no growing
REL = [0.0, 0.25]                              # 0.5 never helped in version 1
SEP = [False, True]                            # keep grown lesions apart
H = [None, 0.30, 0.20, 0.10]                   # None = no splitting
COUNT_KEYS = ("n_gt", "det_iou", "det_cand", "n_pr", "fp_cand")


def combos():
    out = []
    for tl, rel, sep, h in itertools.product(T_LOW, REL, SEP, H):
        if tl is None and (rel > 0 or sep):
            continue                            # rel and sep only matter when growing
        out.append((tl, rel, sep, h))
    return out


def grow(p, seed, t_low, rel, conn):
    """Seed lesions grow into connected voxels with p >= max(t_low, rel * peak of their region)."""
    st = _structure(conn)
    low_lab, n = ndimage.label(p >= t_low, structure=st)
    if n == 0:
        return seed.copy()
    peak = np.asarray(ndimage.maximum(p, low_lab, np.arange(1, n + 1)))
    thr = np.zeros(n + 1, np.float32)
    thr[1:] = np.maximum(t_low, rel * peak)
    cand = ((p >= thr[low_lab]) & (low_lab > 0)) | seed
    lab, m = ndimage.label(cand, structure=st)
    keep = np.zeros(m + 1, bool)
    keep[np.unique(lab[seed])] = True
    keep[0] = False
    return keep[lab]


def split(p, mask, h, conn):
    """Watershed on -p inside the mask, one basin per h-maximum; the cut voxels are removed."""
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    if not mask.any():
        return mask
    st = _structure(conn)
    pm = np.where(mask, p, 0).astype(np.float32)
    markers, n = ndimage.label(h_maxima(pm, h).astype(bool) & mask, structure=st)
    if n == 0:
        return mask
    ws = watershed(-pm, markers, mask=mask, connectivity=st)
    big = np.iinfo(np.int32).max
    neigh_min = ndimage.minimum_filter(np.where(ws > 0, ws, big).astype(np.int32), footprint=st)
    cut = (ws > 0) & (neigh_min < ws)          # voxel touches a part with a smaller label
    return (mask & ~cut) | (mask & (ws == 0))  # voxels no basin reached stay as they were


def separate(p, seed, grown, conn):
    """Every original lesion keeps only its own part of the grown mask (watershed from the original lesions).
    Grown voxels that touch another lesion's part are removed; original voxels are never removed."""
    from skimage.segmentation import watershed
    st = _structure(conn)
    markers, n = ndimage.label(seed, structure=st)
    if n < 2:
        return grown
    ws = watershed(-np.where(grown, p, 0).astype(np.float32), markers, mask=grown, connectivity=st)
    big = np.iinfo(np.int32).max
    lo = ndimage.minimum_filter(np.where(ws > 0, ws, big).astype(np.int32), footprint=st)
    hi = ndimage.maximum_filter(ws.astype(np.int32), footprint=st)
    border = (ws > 0) & ((lo < ws) | (hi > ws)) & ~seed
    return grown & ~border


def refine(p, t, tl, rel, sep, h, conn):
    m = p >= t
    if tl is not None:
        g = grow(p, m, tl, rel, conn)
        m = separate(p, m, g, conn) if sep else g
    if h is not None:
        m = split(p, m, h, conn)
    return m


def grid_case(job):
    cfg, cid, mask_path, t, C = job
    L = cfg["lesion"]
    p = load_prob(pred_paths(cfg, SOURCE, "oof", cid)[1])
    gt, img = load_mask(mask_path)
    vv = float(np.prod(img.header.get_zooms()[:3]))
    lows = [c[0] for c in C if c[0] is not None]
    sl = bbox(gt | (p >= min(lows + [t])), margin=3)
    p, gt = p[sl], gt[sl]
    g_lab, g_cnt, _ = label_lesions(gt, vv, L["min_size_mm3"], L["connectivity"])
    R = {k: np.zeros(len(C)) for k in ("f1_l", "dice") + COUNT_KEYS}
    for i, (tl, rel, sep, h) in enumerate(C):
        pred = refine(p, t, tl, rel, sep, h, L["connectivity"])
        R["dice"][i] = dice(gt, pred)
        for k, v in quick_lesion_counts(g_lab, g_cnt, pred, vv, L).items():
            if k in R:
                R[k][i] = v
    return cid, R


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--name", default="ensemble_refined",
                    help="output method name (version 1: ensemble_refined, version 2: ensemble_refined_v2)")
    args = ap.parse_args()
    METHOD = args.name
    sfx = "" if METHOD == "ensemble_refined" else f"_{METHOD}"
    cfg = load_config(args.config)
    P, L = cfg["paths"], cfg["lesion"]
    log = get_logger("refine", Path(P["logs"]) / f"14_refine_ensemble{sfx}.log")
    choice = json.load(open(Path(P["results"]) / "ensemble_choice.json"))
    t = float(choice["ensemble"]["t"])
    idx, splits = read_index(cfg), read_splits(cfg)
    ref = idx.set_index("case_id")
    oof = sorted(c for f in splits["folds"] for c in f["val_cases"])
    test = sorted(ref.index[ref.split == "test"])
    C = combos()
    log.info(f"{METHOD}: {SOURCE} (w={choice['ensemble']['w']}, t={t}): {len(C)} combinations on {len(oof)} OOF scans")

    per_case = []
    jobs = [(cfg, c, ref.loc[c, "mask"], t, C) for c in oof]
    with Pool(cfg["num_workers"]) as pool:
        for i, (cid, R) in enumerate(pool.imap_unordered(grid_case, jobs), 1):
            per_case.append(R)
            if i % 10 == 0 or i == len(jobs):
                log.info(f"  {i}/{len(jobs)} scans")

    F = np.mean([R["f1_l"] for R in per_case], 0)
    D = np.mean([R["dice"] for R in per_case], 0)
    S = {k: np.sum([R[k] for R in per_case], 0) for k in COUNT_KEYS}
    rows = [dict(t_low=tl, rel=rel, sep=sep, h=h, f1_l=F[i], dice=D[i],
                 sens_l_iou=S["det_iou"][i] / max(S["n_gt"][i], 1),
                 sens_l_cand=S["det_cand"][i] / max(S["n_gt"][i], 1),
                 fp_per_scan=S["fp_cand"][i] / len(per_case),
                 pred_lesions_per_scan=S["n_pr"][i] / len(per_case)) for i, (tl, rel, sep, h) in enumerate(C)]
    grid = pd.DataFrame(rows)
    out = Path(P["results"]); out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out / f"refine_grid{sfx}.csv", index=False)

    best = grid.sort_values(["f1_l", "dice"], ascending=False, kind="mergesort").iloc[0]
    base = grid[grid.t_low.isna() & grid.h.isna()].iloc[0]
    top = lambda g: g.sort_values(["f1_l", "dice"], ascending=False, kind="mergesort").iloc[0]
    grow_only = top(grid[grid.h.isna() & ~grid.sep])
    grow_sep = top(grid[grid.h.isna() & grid.sep])
    split_only = grid[grid.t_low.isna()].sort_values(["f1_l", "dice"], ascending=False, kind="mergesort").iloc[0]
    fmt = lambda r: (f"t_low={r.t_low}, rel={r.rel}, sep={r.sep}, h={r.h}: F1_L={r.f1_l:.4f} Dice={r.dice:.4f} "
                     f"sens_L={r.sens_l_iou:.3f} FP/scan={r.fp_per_scan:.2f}")
    show = grid.sort_values(["f1_l", "dice"], ascending=False, kind="mergesort").head(10)
    log.info("\n".join([
        "", f"OOF results ({len(per_case)} training scans):",
        f"  unchanged ensemble : {fmt(base)}",
        f"  best grow only     : {fmt(grow_only)}",
        f"  best grow + apart  : {fmt(grow_sep)}",
        f"  best split only    : {fmt(split_only)}",
        f"  best combination   : {fmt(best)}",
        "", "top 10:", show.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
    ]))
    tl = None if pd.isna(best.t_low) else float(best.t_low)
    h = None if pd.isna(best.h) else float(best.h)
    rel, sep = float(best.rel), bool(best.sep)
    json.dump(dict(method=METHOD, source=SOURCE, t=t, t_low=tl, rel=rel, sep=sep, h=h, oof_f1_l=float(best.f1_l),
                   oof_dice=float(best.dice), oof_f1_l_unchanged=float(base.f1_l),
                   oof_dice_unchanged=float(base.dice)),
              open(out / f"refine_choice{sfx}.json", "w"), indent=2)

    for split_name, cases in (("oof", oof), ("test", test)):
        for cid in cases:
            p = load_prob(pred_paths(cfg, SOURCE, split_name, cid)[1])
            m = refine(p, t, tl, rel, sep, h, L["connectivity"])
            save_prediction(cfg, METHOD, split_name, cid, nib.load(ref.loc[cid, "flair"]), m, p)
        log.info(f"wrote {METHOD} {split_name} predictions ({len(cases)}) with t_low={tl}, rel={rel}, sep={sep}, h={h}")
    log.info("Next: python notebooks/scripts_stage1/evaluation/11_evaluate.py --split oof && python notebooks/scripts_stage1/evaluation/11_evaluate.py --split test")


if __name__ == "__main__":
    main()
