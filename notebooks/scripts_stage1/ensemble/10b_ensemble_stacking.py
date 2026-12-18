"""10b - TRAINED ensemble ("stacking"): a logistic regression learns how to combine nnU-Net and Swin UNETR.

Second ensemble variant next to 10 (grid search). For every voxel it gets these features:
    p_nnunet, p_swin, logit(p_nnunet), logit(p_swin), |p_nnunet - p_swin|, p_nnunet * p_swin,
    FLAIR, T1, T2 (z-scored inside the brain)
and learns the probability that the voxel is lesion.

How it avoids cheating
* It is trained ONLY on the out-of-fold (OOF) predictions of the training scans.
* It is checked with its own patient-grouped cross-validation (the same 5 folds): the stacker for
  fold k is trained on OOF voxels of the other 4 folds and predicts fold k. Those cross-validated
  predictions give its honest OOF score and are used to choose the final threshold.
* Then one stacker is trained on all OOF scans and applied once to the test scans.

Which voxels are used
* "candidate" voxels: inside the brain and either model says p >= candidate_min_prob, or the voxel is lesion
  in the ground truth (training only) - plus a random sample of other brain voxels so it also sees "easy" background.
* At prediction time voxels where both models say p < candidate_min_prob are set to 0 directly.

Output: predictions/ensemble_stack/{oof,test}/  + results/stacking_*.csv/json + the trained model (.joblib)
The learned coefficients are logged: they show which feature the stacker relies on.
"""
import _common  # noqa: F401
import json
import time
from multiprocessing import Pool
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mslesion.config import base_parser, load_config
from mslesion.io import (MODALITIES, brain_mask, load_mask, load_nifti, load_prob, pred_paths, read_index,
                         read_splits, save_prediction, zscore_in_mask)
from mslesion.lesions import label_lesions, quick_lesion_f1
from mslesion.logging_utils import get_logger
from mslesion.metrics import dice

FEATURES = ["p_a", "p_b", "logit_a", "logit_b", "abs_diff", "product", "flair_z", "t1_z", "t2_z"]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def load_case(cfg, cid, row, split):
    """Returns probabilities of both members, z-scored images and brain mask for one scan."""
    a, b = cfg["ensemble"]["members"]
    pa = load_prob(pred_paths(cfg, a, split, cid)[1])
    pb = load_prob(pred_paths(cfg, b, split, cid)[1])
    vols = [load_nifti(row[m])[0] for m in MODALITIES]
    brain = brain_mask(*vols)
    z = [zscore_in_mask(v, brain) for v in vols]
    return pa, pb, z, brain


def features_at(pa, pb, z, sel):
    xa, xb = pa[sel], pb[sel]
    return np.stack([xa, xb, logit(xa), logit(xb), np.abs(xa - xb), xa * xb,
                     z[0][sel], z[1][sel], z[2][sel]], axis=1).astype(np.float32)


def sample_job(job):
    """Training voxels of one OOF scan."""
    cfg, cid, row, seed = job
    K = cfg["stacking"]
    rng = np.random.default_rng(seed)
    pa, pb, z, brain = load_case(cfg, cid, row, "oof")
    gt, _ = load_mask(row["mask"])
    cand = brain & ((np.maximum(pa, pb) >= K["candidate_min_prob"]) | gt)
    ci = np.flatnonzero(cand)
    if len(ci) > K["max_candidates_per_scan"]:
        ci = rng.choice(ci, K["max_candidates_per_scan"], replace=False)
    bi = np.flatnonzero(brain & ~cand)
    bi = rng.choice(bi, min(K["background_per_scan"], len(bi)), replace=False)
    idx = np.concatenate([ci, bi])
    sel = np.zeros(gt.size, bool); sel[idx] = True
    sel = sel.reshape(gt.shape)
    return cid, features_at(pa, pb, z, sel), gt[sel].astype(np.uint8)


def predict_case(model, cfg, cid, row, split):
    pa, pb, z, brain = load_case(cfg, cid, row, split)
    cand = brain & (np.maximum(pa, pb) >= cfg["stacking"]["candidate_min_prob"])
    prob = np.zeros(pa.shape, np.float32)
    if cand.any():
        prob[cand] = model.predict_proba(features_at(pa, pb, z, cand))[:, 1]
    return prob


def score_job(job):
    """Dice + lesion F1 for every threshold on one scan's stacked probability."""
    cfg, prob_path, mask_path, thresholds = job
    prob = load_prob(prob_path)
    gt, img = load_mask(mask_path)
    vv = float(np.prod(img.header.get_zooms()[:3]))
    g_lab, g_cnt, _ = label_lesions(gt, vv, cfg["lesion"]["min_size_mm3"], cfg["lesion"]["connectivity"])
    F = [quick_lesion_f1(g_lab, g_cnt, prob >= t, vv, cfg["lesion"]) for t in thresholds]
    D = [dice(gt, prob >= t) for t in thresholds]
    return F, D


def fit(X, y, cfg):
    K = cfg["stacking"]
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=K["C"], max_iter=K["max_iter"], class_weight=K["class_weight"]))
    return model.fit(X, y)


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, K = cfg["paths"], cfg["stacking"]
    log = get_logger("stacking", Path(P["logs"]) / "10b_stacking.log")
    idx, splits = read_index(cfg), read_splits(cfg)
    ref = idx.set_index("case_id")
    rows = {c: ref.loc[c].to_dict() for c in ref.index}
    a, b = cfg["ensemble"]["members"]
    fold_of = {c: f["fold"] for f in splits["folds"] for c in f["val_cases"]}
    oof = sorted(fold_of)
    missing = [c for c in oof for m in (a, b) if not pred_paths(cfg, m, "oof", c)[1].exists()]
    if missing:
        raise SystemExit(f"{len(missing)} OOF probability files missing (run 07 and 09 first), e.g. {missing[:3]}")
    method = K["method_name"]

    # 1. collect training voxels from every OOF scan
    log.info(f"sampling voxels from {len(oof)} OOF scans")
    data = {}
    jobs = [(cfg, c, rows[c], cfg["seed"] + i) for i, c in enumerate(oof)]
    with Pool(cfg["num_workers"]) as pool:
        for i, (cid, X, y) in enumerate(pool.imap_unordered(sample_job, jobs), 1):
            data[cid] = (X, y)
            if i % 10 == 0 or i == len(jobs):
                log.info(f"  {i}/{len(jobs)} scans")
    n_vox = sum(len(v[1]) for v in data.values())
    n_pos = sum(int(v[1].sum()) for v in data.values())
    log.info(f"{n_vox:,} training voxels ({n_pos:,} lesion = {100 * n_pos / n_vox:.1f}%)")

    # 2. patient-grouped cross-validation of the stacker itself
    for f in splits["folds"]:
        k, t0 = f["fold"], time.time()
        tr = [c for c in oof if fold_of[c] != k]
        X = np.concatenate([data[c][0] for c in tr]); y = np.concatenate([data[c][1] for c in tr])
        model = fit(X, y, cfg)
        for cid in f["val_cases"]:
            prob = predict_case(model, cfg, cid, rows[cid], "oof")
            save_prediction(cfg, method, "oof", cid, nib.load(rows[cid]["flair"]), prob >= 0.5, prob)
        log.info(f"fold {k}: stacker trained on {len(y):,} voxels from {len(tr)} scans, "
                 f"predicted {len(f['val_cases'])} held-out scans ({time.time() - t0:.0f}s)")

    # 3. choose threshold on the cross-validated stacker output
    thresholds = np.round(np.array(K["thresholds"], float), 3)
    jobs = [(cfg, pred_paths(cfg, method, "oof", c)[1], rows[c]["mask"], thresholds) for c in oof]
    with Pool(cfg["num_workers"]) as pool:
        res = pool.map(score_job, jobs)
    F, D = np.mean([r[0] for r in res], 0), np.mean([r[1] for r in res], 0)
    curve = pd.DataFrame({"t": thresholds, "f1_l": F, "dice": D})
    best = curve.sort_values(["f1_l", "dice"], ascending=False).iloc[0]
    out = Path(P["results"]); out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / "stacking_threshold_curve.csv", index=False)
    log.info(f"stacker (cross-validated OOF): best t={best.t:.2f}  F1_L={best.f1_l:.4f}  Dice={best.dice:.4f}")
    grid_file = out / "ensemble_choice.json"
    if grid_file.exists():
        g = json.load(open(grid_file))
        log.info(f"grid ensemble (10) for comparison:   w={g['w']:.1f} t={g['t']:.2f}  "
                 f"F1_L={g['oof_f1_l']:.4f}  Dice={g['oof_dice']:.4f}")

    # rewrite OOF masks with the chosen threshold (probabilities stay)
    for c in oof:
        prob = load_prob(pred_paths(cfg, method, "oof", c)[1])
        save_prediction(cfg, method, "oof", c, nib.load(rows[c]["flair"]), prob >= best.t)

    # 4. final stacker on all OOF voxels -> test
    X = np.concatenate([data[c][0] for c in oof]); y = np.concatenate([data[c][1] for c in oof])
    model = fit(X, y, cfg)
    joblib.dump(model, out / "stacking_model.joblib")
    lr = model[-1]
    coefs = pd.DataFrame({"feature": FEATURES, "coefficient": lr.coef_[0]}).sort_values("coefficient", key=abs,
                                                                                         ascending=False)
    coefs.to_csv(out / "stacking_coefficients.csv", index=False)
    log.info("learned coefficients (features are standardised, so sizes are comparable):\n"
             + coefs.round(3).to_string(index=False))
    for cid in splits["test_cases"]:
        prob = predict_case(model, cfg, cid, rows[cid], "test")
        save_prediction(cfg, method, "test", cid, nib.load(rows[cid]["flair"]), prob >= best.t, prob)
    with open(out / "stacking_choice.json", "w") as f:
        json.dump({"threshold": float(best.t), "oof_f1_l": float(best.f1_l), "oof_dice": float(best.dice),
                   "n_train_voxels": int(len(y)), "features": FEATURES}, f, indent=2)
    log.info(f"wrote {len(splits['test_cases'])} test predictions -> predictions/{method}/test. "
             f"Next: python notebooks/scripts_stage1/evaluation/11_evaluate.py")


if __name__ == "__main__":
    main()
