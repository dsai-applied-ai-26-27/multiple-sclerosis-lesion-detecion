"""04 - Simplest baseline: FLAIR intensity threshold.

I use it to show how hard the task is without any learning.

1. Each FLAIR scan is z-scored inside its brain mask (fixes the 13x intensity spread between scanners).
2. A grid of thresholds (z = 1.5 ... 5.0) is tried on ALL TRAINING scans; the one with the best
   mean Dice (or lesion-wise F1, see config baseline.objective) is chosen.
   It is one number, not a learned model, so no CV folds are needed.
3. That threshold is applied once to the test scans.

Output: predictions/threshold/test/<case>.nii.gz  and  results/baseline_threshold_curve.csv/.png
"""
import _common  # noqa: F401
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from mslesion.config import base_parser, load_config
from mslesion.io import (brain_mask, load_mask, load_nifti, read_index, read_splits, save_prediction,
                         training_cases, voxel_spacing, zscore_in_mask)
from mslesion.lesions import label_lesions, quick_lesion_f1
from mslesion.logging_utils import get_logger
from mslesion.metrics import dice


def zflair(row):
    fl, img = load_nifti(row["flair"])
    t1, _ = load_nifti(row["t1"])
    t2, _ = load_nifti(row["t2"])
    brain = brain_mask(fl, t1, t2)
    return zscore_in_mask(fl, brain), brain, img


def score_case(job):
    row, thresholds, lesion_cfg = job
    z, brain, img = zflair(row)
    gt, _ = load_mask(row["mask"])
    vv = float(np.prod(voxel_spacing(img)))
    g_lab, g_cnt, _ = label_lesions(gt, vv, lesion_cfg["min_size_mm3"], lesion_cfg["connectivity"])
    dices, f1s = [], []
    for t in thresholds:
        pred = (z > t) & brain
        dices.append(dice(gt, pred))
        f1s.append(quick_lesion_f1(g_lab, g_cnt, pred, vv, lesion_cfg))
    return row["case_id"], dices, f1s


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, B = cfg["paths"], cfg["baseline"]
    log = get_logger("baseline", Path(P["logs"]) / "04_baseline.log")
    idx = read_index(cfg)
    thresholds = np.round(np.arange(B["z_start"], B["z_stop"] + 1e-9, B["z_step"]), 3)
    train = idx[idx.case_id.isin(training_cases(read_splits(cfg)))]   # QC-excluded scans left out

    log.info(f"tuning threshold on {len(train)} training scans, {len(thresholds)} candidate values")
    D, F = [], []
    jobs = [(r.to_dict(), thresholds, cfg["lesion"]) for _, r in train.iterrows()]
    with Pool(cfg["num_workers"]) as pool:
        for i, (cid, d, f) in enumerate(pool.imap_unordered(score_case, jobs), 1):
            D.append(d); F.append(f)
            if i % 10 == 0 or i == len(jobs):
                log.info(f"  scored {i}/{len(jobs)} training scans")
    curve = pd.DataFrame({"z": thresholds, "dice": np.mean(D, 0), "f1_l": np.mean(F, 0)})
    key = "dice" if B["objective"] == "dice" else "f1_l"
    best = curve.loc[curve[key].idxmax()]
    log.info(f"best threshold z={best.z:.2f}: train Dice {best.dice:.3f}, train lesion-F1 {best.f1_l:.3f}")

    out = Path(P["results"]); out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / "baseline_threshold_curve.csv", index=False)
    with open(out / "baseline_threshold.json", "w") as f:
        json.dump({"z_threshold": float(best.z), "objective": key}, f, indent=2)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        plt.plot(curve.z, curve.dice, label="Dice"); plt.plot(curve.z, curve.f1_l, label="lesion F1")
        plt.axvline(best.z, ls="--", c="k"); plt.xlabel("FLAIR z-score threshold"); plt.legend()
        plt.title("Threshold baseline (training scans)"); plt.tight_layout()
        plt.savefig(out / "baseline_threshold_curve.png", dpi=120); plt.close()
    except Exception as e:
        log.warning(f"plot skipped: {e}")

    test = idx[idx.split == "test"]
    for _, r in test.iterrows():
        z, brain, img = zflair(r.to_dict())
        save_prediction(cfg, "threshold", "test", r.case_id, img, (z > best.z) & brain)
    log.info(f"wrote {len(test)} test predictions -> predictions/threshold/test")


if __name__ == "__main__":
    main()
