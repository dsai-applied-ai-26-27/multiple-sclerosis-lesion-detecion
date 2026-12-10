"""02 - Patient-grouped 5-fold cross-validation split.

* I keep the official MSLesSeg test patients apart and use them ONCE, at the very end.
* I split the training patients into 5 folds. All timepoints of one patient go into the SAME fold
  (nnU-Net's default split works per scan and would leak patients between training and validation).
* I balance the folds by lesion load: patients are sorted by lesion volume and dealt out in
  shuffled rounds, so every fold gets low-, medium- and high-load patients.

Writes work/splits.json, which every later script uses (script 03 turns it into nnU-Net's splits_final.json).
The split I trained all models with is saved in results/results_stage1/splits.json.
"""
import _common  # noqa: F401
import json
from pathlib import Path

import numpy as np

from mslesion.config import base_parser, load_config
from mslesion.io import read_index
from mslesion.logging_utils import get_logger


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("splits", Path(cfg["paths"]["logs"]) / "02_splits.log")
    idx = read_index(cfg)
    k = cfg["n_folds"]
    rng = np.random.default_rng(cfg["seed"])

    excluded = idx[idx.excluded] if "excluded" in idx else idx.iloc[:0]
    if (excluded.split == "test").any():
        raise SystemExit("a test scan is marked as excluded - not allowed")
    for cid in excluded.case_id:
        log.info(f"not used for training (QC exclusion): {cid}")
    train = idx[(idx.split == "train") & ~idx.case_id.isin(excluded.case_id)]
    test = idx[idx.split == "test"]
    overlap = set(train.patient) & set(test.patient)
    if overlap:
        raise SystemExit(f"patients in both official train and test: {sorted(overlap)}")

    load = train.groupby("patient").lesion_vol_ml.mean().sort_values()
    patients = list(load.index)
    fold_of = {}
    for start in range(0, len(patients), k):
        chunk = patients[start:start + k]
        folds = rng.permutation(k)[:len(chunk)]
        for p, f in zip(chunk, folds):
            fold_of[p] = int(f)

    folds = []
    for f in range(k):
        val_p = sorted(p for p, ff in fold_of.items() if ff == f)
        val_c = sorted(train[train.patient.isin(val_p)].case_id)
        tr_c = sorted(train[~train.patient.isin(val_p)].case_id)
        assert not set(train[train.case_id.isin(tr_c)].patient) & set(val_p)
        folds.append(dict(fold=f, val_patients=val_p, val_cases=val_c, train_cases=tr_c))
        g = train[train.case_id.isin(val_c)]
        log.info(f"fold {f}: val {len(val_p):2d} patients / {len(val_c):2d} scans | "
                 f"train {len(tr_c)} scans | val lesion vol mean {g.lesion_vol_ml.mean():.1f} mL, "
                 f"lesions/scan {g.n_lesions.mean():.1f}")

    out = dict(seed=cfg["seed"], n_folds=k, folds=folds, test_cases=sorted(test.case_id),
               excluded_cases=sorted(excluded.case_id))
    with open(cfg["paths"]["splits_json"], "w") as fh:
        json.dump(out, fh, indent=2)
    log.info(f"test: {len(test)} scans, never used before final evaluation")
    log.info(f"written {cfg['paths']['splits_json']}. Next: python scripts/03_convert_to_nnunet.py")


if __name__ == "__main__":
    main()
