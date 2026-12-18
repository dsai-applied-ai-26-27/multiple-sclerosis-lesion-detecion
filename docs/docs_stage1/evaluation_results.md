# Stage 1: final results

The result files are in `results/results_stage1/evaluation/`, separately for the 92 training scans
(`oof/`, out-of-fold) and the 22 test scans (`test/`):

| File | What it is |
|---|---|
| `per_case_metrics.csv` | every metric for every method and scan |
| `per_lesion.csv` | one row per lesion (size, matched or not) |
| `tables/` | summary of all metrics, the paired tests, and the three result tables (`.csv` and `.md`) |
| `figures/` | box plots, sensitivity by lesion size, Bland-Altman plot of lesion volume |
| `oof/missed_lesions/`, `oof/missed_lesions_ensemble_refined/` | the missed-lesion analysis (script 13) |

## Test set (22 scans)

| Method | Dice | Lesion F1 | Lesion sensitivity | Lesion precision | False lesions per scan |
|---|---|---|---|---|---|
| **Ensemble + grown outlines (final)** | 0.697 | **0.618** | 0.564 | **0.714** | **6.5** |
| Ensemble (nnU-Net + Swin UNETR) | **0.707** | 0.595 | 0.564 | 0.649 | 9.8 |
| nnU-Net | 0.702 | 0.586 | 0.543 | 0.652 | 10.1 |
| Swin UNETR | 0.695 | 0.588 | 0.555 | 0.651 | 9.8 |
| FLAMeS | 0.648 | 0.514 | 0.537 | 0.518 | 15.0 |
| LST-AI | 0.386 | 0.278 | 0.322 | 0.264 | 31.5 |
| FLAIR threshold | 0.355 | 0.087 | 0.270 | 0.061 | 126.7 |

Two versions are not in the table: `ensemble_candidates` (the high-recall setting, Dice 0.678, F1 0.536) and
`ensemble_stack` (the learned combination, Dice 0.668, F1 0.507).

**What it shows:**

1. **The ensemble is the best on Dice, and the grown outlines are the best on finding lesions.** Growing
   the outlines raised lesion F1 from 0.595 to 0.618 and cut the false lesions by a third (9.8 → 6.5 per
   scan). The cost is a small drop in Dice (0.707 → 0.697), because some outlines become slightly too wide.
2. **All our models clearly beat both published tools.** Against FLAMeS, the ensemble has 5.8 Dice points
   more (significant after correction, p = 0.005), 8.1 lesion F1 points more (p = 0.005 before correction,
   not significant after the strict correction over all comparisons), 5.2 fewer false lesions per scan and
   13 points higher lesion precision (both significant).
3. **On the test set, the ensemble is not significantly better than nnU-Net or Swin alone**, and the grown
   outlines are not significantly better than the ensemble. With 22 scans, differences of 1–2 points can't
   be proven. On the 92 training scans the ensemble is significantly better than both models alone (Dice
   +1.4 to 1.5 points, lesion F1 +2.5 to 2.8 points), but its settings were chosen on those same scans, so
   that is supporting evidence only.
4. **The test scores are a little lower than the out-of-fold scores** (ensemble Dice 0.747 → 0.707). This is
   normal: the settings were tuned on the training scans, and the test patients are new.

### Comparison with the MSLesSeg challenge

The same 22 test scans were used in the MSLesSeg challenge at ICPR 2024, which ranked teams by mean Dice
([challenge report](https://arxiv.org/abs/2410.07924)). The winner reached 0.715, the next two nnU-Net
teams 0.708, and the 4th team 0.697. Our ensemble (0.707) would place about 3rd to 4th of 16 teams. We
calculated Dice with our own code, and the teams did not see their test scores, so this is an approximate
comparison. All of our settings were chosen on the training scans only.

## Out-of-fold (92 training scans)

| Method | Dice | Lesion F1 | Lesion sensitivity | Lesion precision | False lesions per scan |
|---|---|---|---|---|---|
| Ensemble + grown outlines | 0.744 | **0.666** | **0.677** | **0.679** | **8.1** |
| Ensemble | **0.747** | 0.635 | 0.658 | 0.637 | 9.4 |
| nnU-Net | 0.732 | 0.607 | 0.611 | 0.623 | 9.4 |
| Swin UNETR | 0.733 | 0.610 | 0.630 | 0.616 | 10.0 |

## Why lesions are missed (script 13, out-of-fold)

Out of 2,449 true lesions in the training scans:

| Group | Ensemble | Ensemble + grown outlines |
|---|---|---|
| detected | 1,535 (62.7%) | 1,591 (65.0%) |
| merged | 142 | 209 |
| poor_outline | 235 | 138 |
| too_small_pred | 13 | 0 |
| weak | 132 | 120 |
| faint | 84 | 83 |
| unseen | 308 | 308 |

- **Growing fixed outlines that were too small.** Before growing, the predicted lesion of a "poor outline"
  case was only about 29% of the true size (median); after growing, the remaining poor outlines are mostly
  too big (about 2×).
- **Growing also merged some neighbours** (merged 142 → 209), which is why "keep apart" was tested in
  script 14.
- **About 16% of the lesions (faint + unseen, ~390) are hardly seen by either model.** Most of them are very
  small or small. Of 108 very small lesions (< 10 mm³), only 3 to 4 are found by any version.
- **False lesions are less confident than real ones:** after growing, their median mean probability is 0.40,
  against 0.74 for real lesions. This is what a stage-2 filter can use.
