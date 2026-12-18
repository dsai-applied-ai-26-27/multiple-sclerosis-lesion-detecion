# Stage 1: ensemble and post-processing results

The result files are in `results/results_stage1/ensemble/`:

| File | What it is |
|---|---|
| `ensemble_grid.csv`, `ensemble_grid.png` | every weight and threshold with its out-of-fold scores, and the F1 heat map |
| `ensemble_candidates_curve.png` | lesion sensitivity against false lesions per scan for the high-recall setting |
| `ensemble_choice.json` | the chosen settings with their out-of-fold scores |
| `stacking_choice.json`, `stacking_coefficients.csv`, `stacking_threshold_curve.csv` | the learned combination (10b) |
| `refine_grid.csv`, `refine_choice.json` | every outline setting tried by script 14, and the chosen one |
| `refine_grid_ensemble_refined_v2.csv`, `refine_choice_ensemble_refined_v2.json` | the same with the "keep apart" option |

All numbers on this page are out-of-fold (92 training scans). The grid scripts count false lesions with a
looser rule than the final evaluation, so the false-lesion numbers of the final methods are taken from
script 11 (`evaluation_results.md`).

## Weighted average

The best threshold for each weight:

| nnU-Net weight | Swin weight | Best threshold | Lesion F1 | Dice |
|---|---|---|---|---|
| 100% | 0% | 0.20 | 0.619 | 0.735 |
| 80% | 20% | 0.20 | 0.627 | 0.743 |
| 70% | 30% | 0.25 | 0.632 | 0.747 |
| **60%** | **40%** | **0.35** | **0.635** | **0.747** |
| 50% | 50% | 0.40 | 0.634 | 0.747 |
| 40% | 60% | 0.45 | 0.633 | 0.742 |
| 20% | 80% | 0.50 | 0.625 | 0.736 |
| 0% | 100% | 0.40 | 0.613 | 0.734 |

**Chosen: 60% nnU-Net + 40% Swin, threshold 0.35.** Combining helps: every mix between 30% and 70% is
better than either model alone, and the curve is flat near the top, so the exact weight matters little.
The models alone also do better with a lower threshold than the usual 0.5.

The high-recall setting (`ensemble_candidates`, 80% nnU-Net, threshold 0.02) was meant to find at least
90% of the true lesions. It reached 79%, which shows that about a fifth of the lesions are never marked by
either model, even at a very low threshold.

## Learned combination (stacking)

The logistic regression was clearly worse than the simple average: out-of-fold lesion F1 **0.548** at its
best threshold (0.20), against 0.635, and Dice 0.726 against 0.747. Its largest weight went to the FLAIR
intensity, which makes it mark more bright tissue and therefore more false lesions. With our amount of
data, the simple weighted average is the better choice.

## Growing outlines (script 14)

| Version | Lesion F1 | Dice |
|---|---|---|
| Ensemble, unchanged | 0.635 | 0.747 |
| Grow to t_low = 0.15 | 0.652 | 0.748 |
| Grow to t_low = 0.10 | 0.661 | 0.747 |
| Grow to t_low = 0.075 | 0.666 | 0.746 |
| **Grow to t_low = 0.05 (chosen)** | **0.666** | **0.744** |
| Grow + keep apart (best, t_low = 0.075) | 0.661 | 0.746 |
| Split merged lesions only | no gain | |

- **Growing works:** lesion F1 rises by 3 points, while Dice stays almost the same. The gain levels off
  at t_low = 0.05–0.075, so lower values were not needed. The two were equal, and the fixed rule picked
  0.05.
- **Keeping grown lesions apart did not help.** It kept neighbouring lesions separate, but it also kept
  broken-off pieces of one lesion apart, which growing had joined back together. The two effects
  cancelled out.
- **Splitting merged blobs did not help** on its own either.

The final stage-1 method is therefore the ensemble with grown outlines (`ensemble_refined`, t_low = 0.05).
The "keep apart" version picked the same setting, so it is identical to `ensemble_refined` and was not
evaluated separately.
