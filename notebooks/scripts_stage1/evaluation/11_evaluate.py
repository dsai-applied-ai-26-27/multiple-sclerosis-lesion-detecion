"""11 - One scoring script for EVERY method (same masks, same lesion rules, same code).

For each method folder in predictions/ and each scan it computes:
  voxel level : Dice, voxel PPV, voxel TPR, HD95, ASSD, lesion volume, AVD
  lesion level: lesion F1 / sensitivity / precision, false positives per scan (IoU >= 0.35 rule)
                + the same with the looser ISBI "any overlap" rule
                + lesion-wise Dice (mean, worst), count difference
  per size bin: sensitivity and false positives for very_small / small / medium / large lesions

    python notebooks/scripts_stage1/evaluation/11_evaluate.py                 # test set (final results)
    python notebooks/scripts_stage1/evaluation/11_evaluate.py --split oof     # cross-validation results on training scans
    python notebooks/scripts_stage1/evaluation/11_evaluate.py --split oof --methods nnunet --folds 0   # one finished fold only

Output: results/<split>/per_case_metrics.csv   (one row per method x scan)
        results/<split>/per_lesion.csv          (one row per lesion, for size plots)
        with --folds: results/oof_fold<k>/...   (separate folder, never overwrites the full oof results)
"""
import _common  # noqa: F401
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from mslesion.config import base_parser, load_config
from mslesion.io import load_mask, pred_paths, read_index, read_splits, voxel_spacing
from mslesion.logging_utils import get_logger
from mslesion.metrics import evaluate_case


def eval_job(job):
    cfg, method, split, cid, mask_path = job
    gt, img = load_mask(mask_path)
    pr, pimg = load_mask(pred_paths(cfg, method, split, cid)[0])
    if pr.shape != gt.shape:
        raise ValueError(f"{method}/{cid}: prediction shape {pr.shape} != GT {gt.shape}")
    m, lesions = evaluate_case(gt, pr, voxel_spacing(img), cfg["lesion"])
    for l in lesions:
        l.update(method=method, case_id=cid)
    return dict(method=method, case_id=cid, **m), lesions


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--split", choices=["test", "oof"], default="test")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--folds", nargs="+", type=int, default=None,
                    help="oof only: evaluate just the held-out scans of these folds (e.g. right after fold 0)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = cfg["paths"]
    log = get_logger("evaluate", Path(P["logs"]) / "11_evaluate.log")
    idx, splits = read_index(cfg), read_splits(cfg)
    ref = idx.set_index("case_id")
    if args.folds is not None and args.split != "oof":
        raise SystemExit("--folds only works with --split oof")
    folds = [f for f in splits["folds"] if args.folds is None or f["fold"] in args.folds]
    cases = splits["test_cases"] if args.split == "test" else sorted(c for f in folds for c in f["val_cases"])
    out_name = args.split if args.folds is None else "oof_fold" + "_".join(map(str, sorted(args.folds)))

    methods = args.methods or cfg["evaluate"]["methods"] or sorted(
        d.name for d in Path(P["predictions"]).iterdir() if (d / args.split).is_dir())
    jobs = []
    for m in methods:
        have = [c for c in cases if pred_paths(cfg, m, args.split, c)[0].exists()]
        if len(have) < len(cases):
            log.warning(f"{m}: only {len(have)}/{len(cases)} {args.split} predictions found - "
                        f"{'SKIPPED' if not have else 'evaluating available ones (not comparable!)'}")
        jobs += [(cfg, m, args.split, c, ref.loc[c, "mask"]) for c in have]
    log.info(f"evaluating {len(jobs)} predictions from {len(methods)} methods: {methods}")

    rows, lesions = [], []
    with Pool(cfg["num_workers"]) as pool:
        for i, (r, l) in enumerate(pool.imap_unordered(eval_job, jobs), 1):
            rows.append(r); lesions += l
            if i % 20 == 0 or i == len(jobs):
                log.info(f"  {i}/{len(jobs)}")
    out = Path(P["results"]) / out_name
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values(["method", "case_id"])
    df.to_csv(out / "per_case_metrics.csv", index=False)
    pd.DataFrame(lesions).to_csv(out / "per_lesion.csv", index=False)

    summary = df.groupby("method")[["dice", "f1_l", "sens_l", "ppv_l", "fp_per_scan", "hd95", "avd"]].mean()
    log.info("mean over scans:\n" + summary.round(3).to_string())
    log.info(f"written {out}/per_case_metrics.csv. Next: python notebooks/scripts_stage1/evaluation/12_stats_and_tables.py --split {args.split}")


if __name__ == "__main__":
    main()
