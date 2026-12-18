"""05c - Is the low LST-AI score real, or a setup mistake? (test scans, no training)

LST-AI scored Dice 0.39 on our test scans. The FLAMeS paper (La Rosa et al. 2025, J Neuroimaging,
Table 5) also ran LST-AI on MSLesSeg and reports a median Dice of 0.43, so a low score is expected.
This script checks that it is not caused by our setup:
  1. grid   : the LST-AI mask has the same shape and affine as the FLAIR / reference mask
  2. shift  : Dice after moving the LST-AI mask by up to 3 voxels in every direction.
              A much higher Dice after a shift would mean the mask is misaligned.
  3. flip   : Dice after mirroring each axis. A much higher Dice would mean a wrong orientation.
  4. volume : predicted vs true lesion volume (does LST-AI mark far too much or too little?)
  5. median : median Dice of LST-AI and FLAMeS, the number the FLAMeS paper reports

Output: results/test/lst_ai_check.csv  + a short summary in the log
"""
import _common  # noqa: F401
import itertools
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from mslesion.config import base_parser, load_config
from mslesion.io import load_mask, pred_paths, read_index
from mslesion.logging_utils import get_logger
from mslesion.metrics import dice


def shifted(mask, d):
    out = np.zeros_like(mask)
    src = tuple(slice(max(0, -s), mask.shape[k] - max(0, s)) for k, s in enumerate(d))
    dst = tuple(slice(max(0, s), mask.shape[k] - max(0, -s)) for k, s in enumerate(d))
    out[dst] = mask[src]
    return out


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = cfg["paths"]
    log = get_logger("lst_check", Path(P["logs"]) / "05c_check_lst_ai.log")
    test = read_index(cfg).query("split == 'test'")
    shifts = [d for d in itertools.product(range(-3, 4), repeat=3) if any(d)]
    rows = []
    for r in test.itertuples():
        gt, gimg = load_mask(r.mask)
        lst_path = pred_paths(cfg, "lst_ai", "test", r.case_id)[0]
        pr, pimg = load_mask(lst_path)
        same_grid = pr.shape == gt.shape and np.allclose(pimg.affine, gimg.affine, atol=1e-3)
        d0 = dice(gt, pr)
        best_d, best_s = d0, (0, 0, 0)
        for s in shifts:
            ds = dice(gt, shifted(pr, s))
            if ds > best_d:
                best_d, best_s = ds, s
        flips = {f"flip_{ax}": dice(gt, np.flip(pr, ax)) for ax in range(3)}
        vv = float(np.prod(gimg.header.get_zooms()[:3]))
        rows.append(dict(case_id=r.case_id, same_grid=same_grid, dice=d0, best_shift=str(best_s),
                         dice_best_shift=best_d, **flips, vol_true_ml=gt.sum() * vv / 1000,
                         vol_lst_ml=pr.sum() * vv / 1000,
                         lst_orientation="".join(nib.aff2axcodes(pimg.affine)),
                         ref_orientation="".join(nib.aff2axcodes(gimg.affine))))
        log.info(f"{r.case_id}: Dice {d0:.3f}, best shift {best_s} -> {best_d:.3f}, grid ok {same_grid}")
    df = pd.DataFrame(rows)
    out = Path(P["results"]) / "test"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "lst_ai_check.csv", index=False)

    pc = pd.read_csv(out / "per_case_metrics.csv")
    med = pc[pc.method.isin(["lst_ai", "flames"])].groupby("method")[["dice", "f1_l"]].agg(["mean", "median"])
    flip_max = df[[c for c in df.columns if c.startswith("flip_")]].max(axis=1)
    log.info("\n".join([
        "",
        f"1. grid      : {int(df.same_grid.sum())}/{len(df)} scans on the same grid as the reference",
        f"2. shift     : mean Dice {df.dice.mean():.3f} -> best shift {df.dice_best_shift.mean():.3f}; "
        f"scans with no better shift: {int((df.best_shift == '(0, 0, 0)').sum())}/{len(df)}",
        f"3. flip      : mean Dice with the best flip {flip_max.mean():.3f} (unflipped {df.dice.mean():.3f})",
        f"4. volume    : median true {df.vol_true_ml.median():.1f} mL, median LST-AI {df.vol_lst_ml.median():.1f} mL; "
        f"LST-AI marks more than the truth in {int((df.vol_lst_ml > df.vol_true_ml).sum())}/{len(df)} scans",
        f"   orientation: LST-AI {df.lst_orientation.unique().tolist()}, reference {df.ref_orientation.unique().tolist()}",
        "5. mean and median over the test scans (FLAMeS paper, MSLesSeg: LST-AI median Dice 0.43, F1 0.57;",
        "   FLAMeS median Dice 0.74, F1 0.77; their F1 uses no minimum size and no IoU rule):",
        med.round(3).to_string(),
        f"written {out / 'lst_ai_check.csv'}",
    ]))


if __name__ == "__main__":
    main()
