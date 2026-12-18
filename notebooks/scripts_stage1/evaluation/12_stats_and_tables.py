"""12 - Final numbers, statistics, tables and figures.

* per method: mean +- SD, median (IQR) and 95% bootstrap CI (resampling patients) for every metric
* paired Wilcoxon signed-rank test, reference method vs every other method, per metric,
  Holm correction for multiple comparisons
  (only 22 test patients: treat CIs as the main result, p-values as secondary)
* three tables: segmentation + volume (9_1), detection (9_2), detection per lesion size (9_3)
* figures: box plots, sensitivity per lesion size, Bland-Altman of lesion volume

    python notebooks/scripts_stage1/evaluation/12_stats_and_tables.py --split test
Output: results/<split>/tables/*.csv + *.md, results/<split>/figures/*.png
"""
import _common  # noqa: F401
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from mslesion.config import base_parser, load_config
from mslesion.logging_utils import get_logger

SEG_COLS = ["dice", "hd95", "voxel_ppv", "voxel_tpr", "avd"]
DET_COLS = ["f1_l", "sens_l", "ppv_l", "fp_per_scan", "sens_l_small"]


def bootstrap_ci(x, n, rng, alpha=0.05):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    order = np.argsort(p[ok]); m = ok.sum()
    adj = np.maximum.accumulate((m - np.arange(m)) * p[ok][order])
    tmp = np.empty(m); tmp[order] = np.minimum(adj, 1)
    out[ok] = tmp
    return out


def to_markdown(df: pd.DataFrame) -> str:
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [str(v) for v in r]) + " |")
    return "\n".join(lines)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--split", choices=["test", "oof"], default="test")
    args = ap.parse_args()
    cfg = load_config(args.config)
    St = cfg["stats"]
    base = Path(cfg["paths"]["results"]) / args.split
    log = get_logger("stats", Path(cfg["paths"]["logs"]) / "12_stats.log")
    df = pd.read_csv(base / "per_case_metrics.csv")
    lesions = pd.read_csv(base / "per_lesion.csv")
    tdir, fdir = base / "tables", base / "figures"
    tdir.mkdir(exist_ok=True); fdir.mkdir(exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    methods = list(df.method.unique())
    num_cols = [c for c in df.columns if c not in ("method", "case_id") and pd.api.types.is_numeric_dtype(df[c])]

    # ---- long summary: every metric, every method
    rows = []
    for m, g in df.groupby("method"):
        for c in num_cols:
            x = g[c].dropna()
            lo, hi = bootstrap_ci(x, St["n_bootstrap"], rng, St["alpha"])
            rows.append(dict(method=m, metric=c, n=len(x), mean=x.mean(), sd=x.std(), median=x.median(),
                             q1=x.quantile(.25), q3=x.quantile(.75), ci_low=lo, ci_high=hi))
    summ = pd.DataFrame(rows)
    summ.to_csv(tdir / "summary_all_metrics.csv", index=False)

    def fmt_table(cols, name):
        t = pd.DataFrame(index=pd.Index(methods, name="method"))
        for c in cols:
            if c not in df.columns:
                continue
            s = summ[summ.metric == c].set_index("method")
            t[c] = [f"{s.loc[m, 'mean']:.3f} ± {s.loc[m, 'sd']:.3f}" if m in s.index else "" for m in methods]
        t.to_csv(tdir / f"{name}.csv")
        (tdir / f"{name}.md").write_text(to_markdown(t), encoding="utf-8")
        log.info(f"\n{name}\n{to_markdown(t)}")

    fmt_table(SEG_COLS, "table_9_1_segmentation_volume")
    fmt_table(DET_COLS, "table_9_2_detection")
    bins = cfg["lesion"]["size_bin_names"]
    fmt_table([f"sens_l_{b}" for b in bins] + [f"fp_{b}" for b in bins], "table_9_3_detection_by_size")

    # ---- pooled sensitivity per size bin (all lesions together, more stable than per-scan mean)
    gl = lesions[lesions.kind == "gt"]
    pooled = gl.groupby(["method", "size_bin"]).agg(n=("detected", "size"), sensitivity=("detected", "mean"),
                                                   sensitivity_any=("detected_any", "mean")).reset_index()
    pooled.to_csv(tdir / "pooled_sensitivity_by_size.csv", index=False)

    # ---- paired tests vs reference
    refm = St["reference_method"] if St["reference_method"] in methods else methods[0]
    tests = []
    for c in St["test_metrics"]:
        if c not in df.columns:
            continue
        piv = df.pivot(index="case_id", columns="method", values=c)
        for m in methods:
            if m == refm:
                continue
            pair = piv[[refm, m]].dropna()
            diff = pair[refm] - pair[m]
            try:
                p = wilcoxon(pair[refm], pair[m]).pvalue if (diff != 0).any() else 1.0
            except ValueError:
                p = np.nan
            lo, hi = bootstrap_ci(diff, St["n_bootstrap"], rng, St["alpha"])
            tests.append(dict(metric=c, reference=refm, other=m, n=len(pair), mean_diff=diff.mean(),
                              diff_ci_low=lo, diff_ci_high=hi, p_wilcoxon=p))
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = holm(tests.p_wilcoxon)
        tests["significant"] = tests.p_holm < St["alpha"]
        tests.to_csv(tdir / "paired_tests_vs_reference.csv", index=False)
        log.info(f"\npaired tests vs {refm}:\n" + tests.round(4).to_string(index=False))

    # ---- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for c in ["dice", "f1_l", "fp_per_scan", "sens_l"]:
        fig, ax = plt.subplots(figsize=(1.3 * len(methods) + 2, 4))
        ax.boxplot([df[df.method == m][c].dropna() for m in methods], showmeans=True)
        ax.set_xticks(range(1, len(methods) + 1), methods, rotation=30, ha="right")
        ax.set_title(f"{c} per scan ({args.split})"); fig.tight_layout()
        fig.savefig(fdir / f"box_{c}.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        s = pooled[pooled.method == m].set_index("size_bin").reindex(bins)
        ax.bar(np.arange(len(bins)) + i * width, s.sensitivity, width, label=m)
    ax.set_xticks(np.arange(len(bins)) + 0.4 - width / 2, bins); ax.set_ylim(0, 1)
    ax.set_ylabel("lesion sensitivity (IoU≥0.35)"); ax.legend(fontsize=8); ax.set_title("Detection by lesion size")
    fig.tight_layout(); fig.savefig(fdir / "sensitivity_by_size.png", dpi=120); plt.close(fig)

    n = len(methods); cols = min(n, 4); rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(4 * cols, 3.5 * rows_), squeeze=False)
    for ax, m in zip(axes.ravel(), methods):
        g = df[df.method == m]
        mean, diff = (g.vol_pred_ml + g.vol_gt_ml) / 2, g.vol_pred_ml - g.vol_gt_ml
        md, sd = diff.mean(), diff.std()
        ax.scatter(mean, diff, s=12)
        for y, ls in ((md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")):
            ax.axhline(y, ls=ls, c="k", lw=1)
        ax.set_title(f"{m}: bias {md:+.2f} mL"); ax.set_xlabel("mean volume (mL)"); ax.set_ylabel("pred − GT (mL)")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(fdir / "bland_altman_volume.png", dpi=120); plt.close(fig)

    log.info(f"tables -> {tdir}\nfigures -> {fdir}")


if __name__ == "__main__":
    main()
