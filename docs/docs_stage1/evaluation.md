# Stage 1: evaluation and analysis

Every method (our models, the ensemble versions and the baselines) is scored by the same script, with the
same lesion rules, so the numbers can be compared directly. After that, the statistics and tables are made,
and the missed lesions of the ensemble are analysed.

## Code

```
notebooks/scripts_stage1/evaluation/
├── _common.py                 makes the shared code in src_stage1 importable
├── 11_evaluate.py             scores every method on every scan
├── 12_stats_and_tables.py     summary statistics, paired tests, tables and figures
└── 13_missed_lesions.py       why lesions are missed (analysis only, no training)
notebooks/src_stage1/mslesion/metrics.py   all metrics, in one function used for every method
```

All scripts are run from the repository root and read `notebooks/configs_stage1/config.yaml`.

## 11: scoring

For every method and every scan, the script computes:

- **Voxel level:** Dice, voxel precision and sensitivity, HD95, ASSD, lesion volume and the absolute volume
  difference (AVD).
- **Lesion level:** lesion F1, sensitivity and precision, and false lesions per scan. A lesion is a 3D
  connected component (26-connectivity, at least 3 mm³), and a true and a predicted lesion match if their
  IoU is at least 0.35, one to one. The same numbers are also computed with the looser ISBI-2015 rule
  (any overlap counts), because many papers use it.
- **By lesion size:** sensitivity and false lesions for very small (< 10 mm³), small (10–100 mm³), medium
  (100–400 mm³) and large (> 400 mm³) lesions.

```bash
python notebooks/scripts_stage1/evaluation/11_evaluate.py --split oof    # 92 training scans, out-of-fold
python notebooks/scripts_stage1/evaluation/11_evaluate.py --split test   # 22 test scans
```

## 12: statistics, tables and figures

- For each method and metric: mean ± SD, median and quartiles, and a 95% bootstrap confidence interval.
- **Paired tests:** the ensemble is compared with every other method on the same scans (Wilcoxon signed-rank
  test), with Holm correction for the many comparisons. With only 22 test scans, I treat the confidence
  intervals as the main result and the p-values as secondary.
- Three tables (segmentation and volume, detection, detection by lesion size), and figures: box plots,
  sensitivity by lesion size, and a Bland-Altman plot of lesion volume.

```bash
python notebooks/scripts_stage1/evaluation/12_stats_and_tables.py --split test
python notebooks/scripts_stage1/evaluation/12_stats_and_tables.py --split oof
```

## 13: why lesions are missed

Every true lesion is put into exactly one group, checked in this order:

| Group | Meaning |
|---|---|
| detected | matched by a predicted lesion (IoU ≥ 0.35) |
| merged | touched by a predicted lesion that also touches other true lesions |
| poor_outline | touched by its own predicted lesion, but IoU < 0.35 (too big, too small or shifted) |
| too_small_pred | the ensemble marks it, but the marked spot is under 3 mm³ and is removed |
| weak | not marked; highest probability inside it between 0.10 and the threshold |
| faint | not marked; highest probability between 0.02 and 0.10 |
| unseen | not marked; highest probability below 0.02 |

It also checks whether nnU-Net or Swin **alone** would have found a missed lesion, and describes the false
lesions by size and confidence. The analysis runs on the out-of-fold predictions, so nothing is tuned on the
test scans.

```bash
python notebooks/scripts_stage1/evaluation/13_missed_lesions.py                              # the ensemble
python notebooks/scripts_stage1/evaluation/13_missed_lesions.py --method ensemble_refined     # after script 14
```
