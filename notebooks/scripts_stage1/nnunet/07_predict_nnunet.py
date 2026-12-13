"""07 - nnU-Net predictions, saved as probabilities in my standard format.

  oof : every TRAINING scan is predicted by the ONE fold model that did not see it during training.
        I need these to tune the ensemble without touching the test set, and for stage 2 later.
  test: every TEST scan is predicted by all 5 fold models together (probabilities averaged).

The prediction is the same as `nnUNetv2_predict` (mirror test-time augmentation, Gaussian sliding
window), but scans are done one after another in this process. No helper processes are used, so it
works with the server's small shared memory.

Output: predictions/nnunet/{oof,test}/<case>.nii.gz + <case>_prob.npz
    python notebooks/scripts_stage1/nnunet/07_predict_nnunet.py               # oof + test
    python notebooks/scripts_stage1/nnunet/07_predict_nnunet.py --only test
One fold can be checked as soon as its training is finished (its "final validation"):
    python notebooks/scripts_stage1/nnunet/07_predict_nnunet.py --only oof --folds 0
"""
import _common  # noqa: F401
from pathlib import Path

import nibabel as nib

from mslesion.config import base_parser, load_config
from mslesion.io import pred_paths, read_index, read_splits, save_prediction
from mslesion.logging_utils import get_logger
from mslesion.nnunet_utils import sequential_predict, set_nnunet_env


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--only", choices=["oof", "test"], default=None)
    ap.add_argument("--redo", action="store_true", help="recompute scans that already have a prediction")
    ap.add_argument("--folds", nargs="+", type=int, default=None,
                    help="oof only for these folds (e.g. --folds 0 right after fold 0 finished). Default: all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, N = cfg["paths"], cfg["nnunet"]
    set_nnunet_env(cfg)
    log = get_logger("nnunet_predict", Path(P["logs"]) / "07_predict_nnunet.log")
    idx, splits = read_index(cfg), read_splits(cfg)
    ref = idx.set_index("case_id")
    ds = f"Dataset{N['dataset_id']:03d}_{N['dataset_name']}"
    model_dir = Path(P["nnunet_results"]) / ds / f"{N['trainer']}__{N['plans']}__{N['configuration']}"
    raw = Path(P["nnunet_raw"]) / ds
    if not model_dir.exists():
        raise SystemExit(f"no trained model at {model_dir} - run 06 first")

    def files(cid, folder):
        return [raw / folder / f"{cid}_{ch:04d}.nii.gz" for ch in range(3)]

    def todo(cids, split):
        return [c for c in cids if args.redo or not pred_paths(cfg, "nnunet", split, c)[1].exists()]

    def storer(split):
        def store(cid, seg, prob, dt):
            save_prediction(cfg, "nnunet", split, cid, nib.load(ref.loc[cid, "flair"]), seg, prob)
        return store

    if args.only in (None, "oof"):
        for f in splits["folds"]:
            if args.folds is not None and f["fold"] not in args.folds:
                continue
            if not (model_dir / f"fold_{f['fold']}" / "checkpoint_final.pth").exists():
                log.warning(f"fold {f['fold']}: no checkpoint_final.pth yet (training not finished) - skipped")
                continue
            cids = todo(f["val_cases"], "oof")
            log.info(f"fold {f['fold']}: {len(cids)} held-out training scans to predict")
            if cids:
                sequential_predict(model_dir, [f["fold"]], [(c, files(c, "imagesTr")) for c in cids], storer("oof"), log)

    if args.only in (None, "test"):
        missing = [k for k in N["folds"] if not (model_dir / f"fold_{k}" / "checkpoint_final.pth").exists()]
        if missing:
            raise SystemExit(f"test needs all folds, but folds {missing} are not finished yet. "
                             f"Use --only oof --folds ... for finished folds.")
        cids = todo(splits["test_cases"], "test")
        log.info(f"test: {len(cids)} scans, ensemble of folds {N['folds']}")
        if cids:
            sequential_predict(model_dir, N["folds"], [(c, files(c, "imagesTs")) for c in cids], storer("test"), log)
    log.info("done. Next: Swin UNETR (08) or evaluation (11)")


if __name__ == "__main__":
    main()
