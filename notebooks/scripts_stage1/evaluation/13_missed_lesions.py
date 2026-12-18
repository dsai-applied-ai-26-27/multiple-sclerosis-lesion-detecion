"""13 - Why does stage 1 miss lesions? (analysis of the final ensemble, no training)

Every true lesion of every scan is put into exactly ONE group, checked in this order:
  detected       : matched by a predicted lesion with IoU >= 0.35 (the evaluation rule)
  merged         : touched by a predicted lesion that also touches other true lesions
                   (one blob covers several lesions -> splitting the blob could recover it)
  poor_outline   : touched by a predicted lesion of its own, but IoU < 0.35
                   (found, but drawn too big / too small / shifted)
  too_small_pred : the ensemble says p >= t inside it, but the predicted spot is under 3 mm^3 and was removed
  weak           : not marked, highest ensemble probability inside it 0.10 - t
  faint          : not marked, highest ensemble probability inside it 0.02 - 0.10
  unseen         : not marked, highest ensemble probability inside it < 0.02
For every not-marked lesion I also store whether nnU-Net or Swin ALONE reaches t inside it
("seen by one model"), because averaging can hide a lesion that only one model finds.

The false lesions are summarised too: how many there are per size, and how confident the ensemble was
about them (mean probability), which is what a stage-2 filter would work with.

By default it runs on the final ensemble (--method ensemble) and on the out-of-fold predictions of the
92 training scans (--split oof). --method ensemble_refined analyses the output of script 14. Running it on
the test scans (--split test) is only descriptive: nothing is tuned on it.

Output: results/<split>/missed_lesions/per_true_lesion.csv, per_predicted_lesion.csv, summary.txt,
        missed_by_size.png
"""
import _common  # noqa: F401
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from mslesion.config import base_parser, load_config
from mslesion.io import load_mask, load_prob, pred_paths, read_index, read_splits
from mslesion.lesions import label_lesions, match_lesions, overlap_matrix, size_bin
from mslesion.logging_utils import get_logger

GROUPS = ["detected", "merged", "poor_outline", "too_small_pred", "weak", "faint", "unseen"]


def analyse_case(job):
    cfg, method, split, cid, fold, mask_path, t = job
    L = cfg["lesion"]
    a, b = cfg["ensemble"]["members"]
    gt, img = load_mask(mask_path)
    vv = float(np.prod(img.header.get_zooms()[:3]))
    pred, _ = load_mask(pred_paths(cfg, method, split, cid)[0])
    p = load_prob(pred_paths(cfg, method, split, cid)[1])
    pa = load_prob(pred_paths(cfg, a, split, cid)[1])
    pb = load_prob(pred_paths(cfg, b, split, cid)[1])

    g_lab, g_cnt, g_vol = label_lesions(gt, vv, L["min_size_mm3"], L["connectivity"])
    p_lab, p_cnt, p_vol = label_lesions(pred, vv, L["min_size_mm3"], L["connectivity"])
    m = match_lesions(g_lab, g_cnt, p_lab, p_cnt, L["iou_threshold"])
    n_gt, n_pr = len(g_cnt), len(p_cnt)
    inter = overlap_matrix(g_lab, n_gt, p_lab, n_pr) if n_gt and n_pr else np.zeros((n_gt, n_pr))
    idx = np.arange(1, n_gt + 1)
    mx = lambda q: np.asarray(ndimage.maximum(q, g_lab, idx)) if n_gt else np.zeros(0)
    max_p, max_a, max_b = mx(p), mx(pa), mx(pb)

    true_rows = []
    for g in range(n_gt):
        best_iou, n_shared, ratio = 0.0, 0, np.nan
        if n_pr and inter[g].any():
            j = int(np.argmax(inter[g]))
            iv = inter[g, j]
            best_iou = iv / (g_cnt[g] + p_cnt[j] - iv)
            n_shared = int((inter[:, j] > 0).sum())
            ratio = p_cnt[j] / g_cnt[g]
        if m["gt_match"][g] >= 0:
            grp = "detected"
        elif n_shared >= 2:
            grp = "merged"
        elif n_shared == 1:
            grp = "poor_outline"
        elif max_p[g] >= t:
            grp = "too_small_pred"
        elif max_p[g] >= 0.10:
            grp = "weak"
        elif max_p[g] >= 0.02:
            grp = "faint"
        else:
            grp = "unseen"
        true_rows.append(dict(case_id=cid, fold=fold, lesion=g + 1, volume_mm3=g_vol[g], group=grp,
                              best_iou=best_iou, true_lesions_in_blob=n_shared, pred_to_true_size=ratio,
                              max_p_ensemble=max_p[g], max_p_nnunet=max_a[g], max_p_swin=max_b[g],
                              seen_by_one_model=bool(grp in ("weak", "faint", "unseen")
                                                     and max(max_a[g], max_b[g]) >= t)))

    pred_rows = []
    if n_pr:
        pidx = np.arange(1, n_pr + 1)
        mean_p = np.asarray(ndimage.mean(p, p_lab, pidx))
        max_pp = np.asarray(ndimage.maximum(p, p_lab, pidx))
        touches = inter.sum(0) > 0 if n_gt else np.zeros(n_pr, bool)
        for j in range(n_pr):
            kind = "true" if m["pr_match"][j] >= 0 else ("touches_true" if touches[j] else "false")
            pred_rows.append(dict(case_id=cid, fold=fold, lesion=j + 1, volume_mm3=p_vol[j], kind=kind,
                                  mean_p=mean_p[j], max_p=max_pp[j]))
    return true_rows, pred_rows


def pct_table(df, row_key, col_key, cols):
    tab = pd.crosstab(df[row_key], df[col_key]).reindex(columns=cols, fill_value=0)
    tab["total"] = tab.sum(axis=1)
    share = tab[cols].div(tab["total"], axis=0).mul(100).round(1)
    return tab, share


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--split", choices=["oof", "test"], default="oof")
    ap.add_argument("--method", default="ensemble", help="ensemble (default) or ensemble_refined (script 14)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, L = cfg["paths"], cfg["lesion"]
    method = args.method
    log = get_logger("missed", Path(P["logs"]) / f"13_missed_lesions_{method}_{args.split}.log")
    choice = json.load(open(Path(P["results"]) / "ensemble_choice.json"))
    t = float(choice["ensemble"]["t"])
    ref = read_index(cfg).set_index("case_id")
    splits = read_splits(cfg)
    if args.split == "oof":
        cases = [(c, f["fold"]) for f in splits["folds"] for c in f["val_cases"]]
    else:
        cases = [(c, -1) for c in ref.index[ref.split == "test"]]
    log.info(f"{method} (w={choice['ensemble']['w']}, t={t}) on {len(cases)} {args.split} scans")

    jobs = [(cfg, method, args.split, c, f, ref.loc[c, "mask"], t) for c, f in cases]
    T, Pr = [], []
    with Pool(cfg["num_workers"]) as pool:
        for i, (tr, pr) in enumerate(pool.imap_unordered(analyse_case, jobs), 1):
            T += tr; Pr += pr
            if i % 10 == 0 or i == len(jobs):
                log.info(f"  {i}/{len(jobs)} scans")
    T, Pr = pd.DataFrame(T), pd.DataFrame(Pr)
    names, edges = L["size_bin_names"], L["size_bins_mm3"]
    T["size"] = [names[k] for k in size_bin(T.volume_mm3.values, edges)]
    Pr["size"] = [names[k] for k in size_bin(Pr.volume_mm3.values, edges)]

    out = Path(P["results"]) / args.split / ("missed_lesions" if method == "ensemble" else f"missed_lesions_{method}")
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "per_true_lesion.csv", index=False)
    Pr.to_csv(out / "per_predicted_lesion.csv", index=False)

    n = len(T)
    counts = T.group.value_counts().reindex(GROUPS, fill_value=0)
    tab, share = pct_table(T, "size", "group", GROUPS)
    tab, share = tab.reindex(names, fill_value=0), share.reindex(names).fillna(0.0)
    missed = T[T.group != "detected"]
    unmarked = T[T.group.isin(["weak", "faint", "unseen"])]
    fp = Pr[Pr.kind == "false"]
    fp_tab = pd.crosstab(pd.Categorical(fp["size"], categories=names),
                         pd.cut(fp.mean_p, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]), dropna=False,
                         rownames=["size"], colnames=["mean probability"])

    lines = [
        f"Missed-lesion analysis: {method} (w={choice['ensemble']['w']}, t={t}), {args.split}, "
        f"{len(cases)} scans, {n} true lesions",
        "",
        "1. Every true lesion in one group",
        *(f"   {g:<15} {counts[g]:>5}  ({100 * counts[g] / n:5.1f} %)" for g in GROUPS),
        "",
        "2. Groups by lesion size (number of lesions)",
        tab.to_string(),
        "",
        "   same in % of the lesions of that size",
        share.to_string(),
        "",
        "3. Missed lesions (not detected)",
        f"   {len(missed)} missed. Could be recovered without retraining, in principle:",
        f"     merged       {counts['merged']:>5}  -> split the blobs (e.g. watershed on the probability map)",
        f"     poor_outline {counts['poor_outline']:>5}  -> refine the outline;"
        f" median predicted/true size {missed[missed.group == 'poor_outline'].pred_to_true_size.median():.2f}",
        f"     too_small    {counts['too_small_pred']:>5}  -> keep spots under 3 mm^3 (rule is fixed, so not allowed)",
        f"     weak         {counts['weak']:>5}  -> lower threshold / per-lesion threshold",
        f"   Hard to recover: faint {counts['faint']}, unseen {counts['unseen']}",
        f"   Not marked but seen by ONE model alone (p >= {t}): {int(unmarked.seen_by_one_model.sum())}"
        f" of {len(unmarked)}",
        "",
        f"4. Predicted lesions ({len(Pr)}): true {int((Pr.kind == 'true').sum())}, "
        f"touching a true lesion but IoU < {L['iou_threshold']} {int((Pr.kind == 'touches_true').sum())}, "
        f"false (no overlap with any true lesion) {len(fp)} = {len(fp) / len(cases):.1f} per scan",
        "   false lesions by size and mean ensemble probability:",
        fp_tab.to_string(),
        "   median mean probability: false "
        f"{fp.mean_p.median():.2f}  vs  true {Pr[Pr.kind == 'true'].mean_p.median():.2f}",
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    log.info("\n" + "\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = np.zeros(len(names))
    colors = ["#2e7d32", "#f9a825", "#fb8c00", "#8d6e63", "#64b5f6", "#1e88e5", "#b0bec5"]
    for g, c in zip(GROUPS, colors):
        v = share[g].fillna(0).values
        ax.bar(names, v, bottom=bottom, label=g, color=c)
        bottom += v
    ax.set_ylabel("% of true lesions of that size")
    ax.set_title(f"What happens to the true lesions ({args.split}, {n} lesions)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "missed_by_size.png", dpi=120); plt.close(fig)
    log.info(f"written {out}")


if __name__ == "__main__":
    main()
