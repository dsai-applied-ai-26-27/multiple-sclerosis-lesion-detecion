"""09 - Swin UNETR predictions, in the same format as the nnU-Net predictions (07).

  oof : every training scan is predicted by the fold model that did not train on it
        (config swin.predict_checkpoint: last.pt = final epoch, the same as nnU-Net; or best.pt)
  test: every test scan is predicted by all 5 fold models, and their probabilities are averaged
Mirror test-time augmentation (8 flips) is on by default (config swin.tta), so it matches nnU-Net.

I used last.pt on purpose: best.pt was picked on the held-out fold itself, so using it would make the
out-of-fold scores look slightly better than they really are.

Output: predictions/swin_unetr/{oof,test}/<case>.nii.gz + <case>_prob.npz

    python notebooks/scripts_stage1/swin/09_predict_swin_unetr.py            # OOF + test
    python notebooks/scripts_stage1/swin/09_predict_swin_unetr.py --only oof
"""
import _common  # noqa: F401
import time
from pathlib import Path

import nibabel as nib
import torch

from mslesion.config import base_parser, load_config
from mslesion.io import read_index, read_splits, save_prediction
from mslesion.logging_utils import get_logger
from mslesion.swin import build_model, case_dicts, eval_transforms, predict_volume


def load_fold(fold, S, cfg, device):
    name = S.get("predict_checkpoint", "last")
    ck = torch.load(Path(cfg["paths"]["swin_runs"]) / f"fold_{fold}" / f"{name}.pt", map_location=device, weights_only=False)
    m = build_model(S).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck["epoch"]


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--only", choices=["oof", "test"], default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    S = cfg["swin"]
    log = get_logger("swin_predict", Path(cfg["paths"]["logs"]) / "09_predict_swin.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx, splits = read_index(cfg), read_splits(cfg)
    ref = idx.set_index("case_id")
    tf = eval_transforms()

    def run(model_list, case_ids, split):
        for i, d in enumerate(case_dicts(idx, case_ids), 1):
            t0 = time.time()
            img = tf(d)["image"].unsqueeze(0).to(device)
            prob = sum(predict_volume(m, img, S, tta=S["tta"]) for m in model_list) / len(model_list)
            save_prediction(cfg, "swin_unetr", split, d["case_id"], nib.load(ref.loc[d["case_id"], "flair"]),
                            prob >= 0.5, prob)
            log.info(f"  [{split} {i}/{len(case_ids)}] {d['case_id']} {time.time() - t0:.1f}s")

    if args.only in (None, "oof"):
        for f in splits["folds"]:
            m, ep = load_fold(f["fold"], S, cfg, device)
            log.info(f"fold {f['fold']} ({S.get('predict_checkpoint', 'last')}.pt, epoch {ep}): {len(f['val_cases'])} held-out scans")
            run([m], f["val_cases"], "oof")
            del m; torch.cuda.empty_cache()
    if args.only in (None, "test"):
        models = [load_fold(f["fold"], S, cfg, device)[0] for f in splits["folds"]]
        log.info(f"test: {len(splits['test_cases'])} scans, ensemble of {len(models)} fold models")
        run(models, splits["test_cases"], "test")
    log.info("done. Next: the ensemble of nnU-Net and Swin UNETR (10)")


if __name__ == "__main__":
    main()
