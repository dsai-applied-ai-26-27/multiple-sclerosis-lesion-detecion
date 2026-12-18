"""10 - Ensemble nnU-Net + Swin UNETR:  p = w * p_nnunet + (1 - w) * p_swin,  lesion = p >= t

Everything is chosen by grid search on the OUT-OF-FOLD predictions of the training scans only.
The test set is not touched; the chosen settings are applied to it once at the end.

Two operating points of the same ensemble are saved:
  1. ensemble            : (w, t) with the best mean lesion-wise F1 (Dice as tie-breaker)
                           -> balanced result, compared with LST-AI / FLAMeS in the paper
  2. ensemble_candidates : (w, t) that finds >= target_sensitivity of all true lesions with the fewest
                           false alarms per scan -> high-recall hand-off for stage 2 (FP filter)
                           (config ensemble.candidates)
w = 1 is "nnU-Net alone", w = 0 is "Swin alone", so the grid also shows whether combining helps.

Output: predictions/ensemble/{oof,test}/, predictions/ensemble_candidates/{oof,test}/  (prob + mask)
        results/ensemble_grid.csv     (every w, t: F1, Dice, lesion sensitivity, false alarms per scan)
        results/ensemble_grid.png     (F1 heat map)
        results/ensemble_candidates_curve.png (sensitivity vs false alarms per scan, like a FROC curve)
        results/ensemble_choice.json  (both chosen settings with their OOF scores)
"""
import _common  # noqa: F401
import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from mslesion.config import base_parser, load_config
from mslesion.io import bbox, load_mask, load_prob, pred_paths, read_index, read_splits, save_prediction
from mslesion.lesions import label_lesions, quick_lesion_counts
from mslesion.logging_utils import get_logger
from mslesion.metrics import dice

COUNT_KEYS = ("n_gt", "det_iou", "det_cand", "det_any", "n_pr", "fp_cand", "fp_vol")


def grid_case(job):
    cfg, cid, mask_path, weights, thresholds = job
    a, b = cfg["ensemble"]["members"]
    pa = load_prob(pred_paths(cfg, a, "oof", cid)[1])
    pb = load_prob(pred_paths(cfg, b, "oof", cid)[1])
    gt, img = load_mask(mask_path)
    vv = float(np.prod(img.header.get_zooms()[:3]))
    sl = bbox(gt | (np.maximum(pa, pb) >= min(thresholds)), margin=3)
    pa, pb, gt = pa[sl], pb[sl], gt[sl]
    g_lab, g_cnt, _ = label_lesions(gt, vv, cfg["lesion"]["min_size_mm3"], cfg["lesion"]["connectivity"])
    min_iou = float((cfg["ensemble"].get("candidates") or {}).get("min_iou", 0.1))
    shape = (len(weights), len(thresholds))
    R = {k: np.zeros(shape) for k in ("f1_l", "dice") + COUNT_KEYS}
    for i, w in enumerate(weights):
        p = w * pa + (1 - w) * pb
        for j, t in enumerate(thresholds):
            pred = p >= t
            R["dice"][i, j] = dice(gt, pred)
            for k, v in quick_lesion_counts(g_lab, g_cnt, pred, vv, cfg["lesion"], min_iou).items():
                R[k][i, j] = v
    return cid, R


def write_predictions(cfg, ref, method, w, t, splits_cases, log):
    a, b = cfg["ensemble"]["members"]
    for split, cases in splits_cases:
        for cid in cases:
            pa = load_prob(pred_paths(cfg, a, split, cid)[1])
            pb = load_prob(pred_paths(cfg, b, split, cid)[1])
            p = w * pa + (1 - w) * pb
            save_prediction(cfg, method, split, cid, nib.load(ref.loc[cid, "flair"]), p >= t, p)
        log.info(f"wrote {method} {split} predictions ({len(cases)}) with w={w:.1f}, t={t:.2f}")


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config)
    E, P = cfg["ensemble"], cfg["paths"]
    C = E.get("candidates") or {"enabled": False}
    log = get_logger("ensemble", Path(P["logs"]) / "10_ensemble.log")
    idx, splits = read_index(cfg), read_splits(cfg)
    ref = idx.set_index("case_id")
    a, b = E["members"]
    weights = np.round(np.arange(0, 1 + 1e-9, E["weight_step"]), 3)
    f1_thresholds = [round(float(t), 4) for t in E["thresholds"]]
    cand_thresholds = [round(float(t), 4) for t in C.get("thresholds", [])] if C.get("enabled") else []
    thresholds = np.array(sorted(set(f1_thresholds) | set(cand_thresholds)), float)
    oof = sorted(c for f in splits["folds"] for c in f["val_cases"])
    missing = [c for c in oof for m in (a, b) if not pred_paths(cfg, m, "oof", c)[1].exists()]
    if missing:
        raise SystemExit(f"{len(missing)} OOF probability files missing (run 07 and 09 first), e.g. {missing[:3]}")

    log.info(f"grid: {len(weights)} weights x {len(thresholds)} thresholds on {len(oof)} OOF scans")
    per_case = []
    jobs = [(cfg, c, ref.loc[c, "mask"], weights, thresholds) for c in oof]
    with Pool(cfg["num_workers"]) as pool:
        for i, (cid, R) in enumerate(pool.imap_unordered(grid_case, jobs), 1):
            per_case.append(R)
            if i % 10 == 0 or i == len(jobs):
                log.info(f"  {i}/{len(jobs)} scans")

    # F1 / Dice: mean over scans. Sensitivity: pooled over ALL true lesions (= "x % of lesions found").
    F = np.mean([R["f1_l"] for R in per_case], 0)
    D = np.mean([R["dice"] for R in per_case], 0)
    S = {k: np.sum([R[k] for R in per_case], 0) for k in COUNT_KEYS}
    n_scans = len(per_case)
    rows = []
    for i, w in enumerate(weights):
        for j, t in enumerate(thresholds):
            rows.append(dict(w=w, t=round(float(t), 4), f1_l=F[i, j], dice=D[i, j],
                             sens_l_cand=S["det_cand"][i, j] / max(S["n_gt"][i, j], 1),
                             sens_l_iou=S["det_iou"][i, j] / max(S["n_gt"][i, j], 1),
                             sens_l_any=S["det_any"][i, j] / max(S["n_gt"][i, j], 1),
                             fp_per_scan=S["fp_cand"][i, j] / n_scans,
                             fp_vol_ml_per_scan=S["fp_vol"][i, j] / n_scans / 1000,
                             pred_lesions_per_scan=S["n_pr"][i, j] / n_scans))
    grid = pd.DataFrame(rows)
    out = Path(P["results"]); out.mkdir(parents=True, exist_ok=True)
    grid.sort_values(["w", "t"]).to_csv(out / "ensemble_grid.csv", index=False)

    # ---- 1. balanced operating point (best lesion F1), only on the original threshold list
    g1 = grid[grid.t.isin(f1_thresholds)].sort_values(["f1_l", "dice"], ascending=False)
    best = g1.iloc[0]
    for w, name in [(1.0, a), (0.0, b)]:
        g = g1[np.isclose(g1.w, w)].iloc[0]
        log.info(f"{name:>10s} alone : best t={g.t:.2f}  F1_L={g.f1_l:.4f}  Dice={g.dice:.4f}")
    log.info(f"  ensemble   : w={best.w:.1f} t={best.t:.2f}  F1_L={best.f1_l:.4f}  Dice={best.dice:.4f}  "
             f"sens_L(candidate rule)={best.sens_l_cand:.3f}  false alarms/scan={best.fp_per_scan:.1f}")
    choice = {"members": [a, b],
              "ensemble": {"w": float(best.w), "t": float(best.t), "oof_f1_l": float(best.f1_l),
                           "oof_dice": float(best.dice), "oof_sens_l_cand": float(best.sens_l_cand),
                           "oof_fp_per_scan": float(best.fp_per_scan)}}
    # kept at top level too, for scripts/notes that read the old format
    choice.update(w=float(best.w), t=float(best.t), oof_f1_l=float(best.f1_l), oof_dice=float(best.dice))

    # ---- 2. high-recall operating point for stage 2
    cand = None
    if C.get("enabled"):
        sens_col = "sens_l_iou" if C.get("rule", "candidate") == "iou" else "sens_l_cand"
        target = float(C["target_sensitivity"])
        g2 = grid[grid.t.isin(cand_thresholds)]
        ok = g2[g2[sens_col] >= target]
        if len(ok):
            cand = ok.sort_values(["fp_per_scan", sens_col], ascending=[True, False]).iloc[0]
        else:
            cand = g2.sort_values([sens_col, "fp_per_scan"], ascending=[False, True]).iloc[0]
            log.warning(f"no setting reaches {sens_col} >= {target:.2f} on OOF; using the most sensitive one "
                        f"({cand[sens_col]:.3f}). Add lower thresholds in ensemble.candidates.thresholds.")
        log.info(f"  candidates : w={cand.w:.1f} t={cand.t:.2f}  {sens_col}={cand[sens_col]:.3f} "
                 f"(target {target:.2f})  false alarms/scan={cand.fp_per_scan:.1f}  "
                 f"F1_L={cand.f1_l:.4f}  Dice={cand.dice:.4f}")
        choice["candidates"] = {"method": C["method_name"], "w": float(cand.w), "t": float(cand.t),
                                "rule": C.get("rule", "candidate"), "min_iou": float(C.get("min_iou", 0.1)), "target_sensitivity": target,
                                "oof_sensitivity": float(cand[sens_col]),
                                "oof_fp_per_scan": float(cand.fp_per_scan),
                                "oof_fp_vol_ml_per_scan": float(cand.fp_vol_ml_per_scan),
                                "oof_f1_l": float(cand.f1_l), "oof_dice": float(cand.dice)}
        # sensitivity / false-alarm trade-off at the chosen weight, in the log
        curve = g2[np.isclose(g2.w, cand.w)].sort_values("t")
        log.info("  trade-off at w=%.1f:\n%s" % (cand.w, curve[["t", sens_col, "fp_per_scan", "fp_vol_ml_per_scan", "f1_l"]]
                                                  .round(3).to_string(index=False)))
    with open(out / "ensemble_choice.json", "w") as f:
        json.dump(choice, f, indent=2)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        Fm = grid[grid.t.isin(f1_thresholds)].pivot(index="w", columns="t", values="f1_l")
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(Fm.values, aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(range(Fm.shape[1]), [f"{t:.2f}" for t in Fm.columns], rotation=45)
        ax.set_yticks(range(Fm.shape[0]), [f"{w:.1f}" for w in Fm.index])
        ax.set_xlabel("threshold t"); ax.set_ylabel(f"weight w of {a}")
        ax.set_title("OOF mean lesion-wise F1"); fig.colorbar(im)
        fig.tight_layout(); fig.savefig(out / "ensemble_grid.png", dpi=120); plt.close(fig)
        if cand is not None:
            fig, ax = plt.subplots(figsize=(6, 4.5))
            for w, name in [(1.0, a), (0.0, b), (float(cand.w), f"ensemble w={cand.w:.1f}")]:
                c = grid[np.isclose(grid.w, w)].sort_values("t")
                ax.plot(c.fp_per_scan, c[sens_col], marker="o", ms=3, label=name)
            ax.axhline(float(C["target_sensitivity"]), color="grey", ls="--", lw=1, label="target")
            ax.scatter([cand.fp_per_scan], [cand[sens_col]], color="red", zorder=5, label="chosen")
            ax.set_xlabel("false alarms per scan"); ax.set_ylabel(f"lesion sensitivity ({C.get('rule')})")
            ax.set_title("OOF: lesions found vs false alarms"); ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(out / "ensemble_candidates_curve.png", dpi=120); plt.close(fig)
    except Exception as e:
        log.warning(f"plot skipped: {e}")

    sc = (("oof", oof), ("test", splits["test_cases"]))
    write_predictions(cfg, ref, "ensemble", float(best.w), float(best.t), sc, log)
    if cand is not None:
        write_predictions(cfg, ref, C["method_name"], float(cand.w), float(cand.t), sc, log)
    log.info("Next: python notebooks/scripts_stage1/evaluation/11_evaluate.py  (stage 2 gets predictions/%s/)" %
             (C["method_name"] if cand is not None else "ensemble"))


if __name__ == "__main__":
    main()
