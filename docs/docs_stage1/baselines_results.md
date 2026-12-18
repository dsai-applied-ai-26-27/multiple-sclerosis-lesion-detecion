# Stage 1: baseline results

The result files are in `results/results_stage1/baselines/`:

| File | What it is |
|---|---|
| `baseline_threshold.json` | the chosen FLAIR cut-off |
| `baseline_threshold_curve.csv`, `.png` | Dice and lesion F1 for every cut-off, on the training scans |
| `cost_lst_ai.csv`, `cost_flames.csv` | time per test scan |
| `lst_ai_check.csv` | the LST-AI checks of script 05c, one row per test scan |

The test scores of the baselines are reported together with our models in `evaluation_results.md`.

## FLAIR threshold

The cut-offs from z = 1.5 to 5.0 were tried on the training scans. The best mean Dice was at **z = 1.7**
(Dice 0.376, lesion F1 0.073). On the test scans this gives Dice 0.355 and lesion F1 0.087, with about
127 false lesions per scan. A bright-voxel rule finds the large lesions but also marks a lot of normal
bright tissue, so learning is clearly needed.

## LST-AI and FLAMeS

Both tools ran without problems on all 22 test scans. LST-AI needed about 13 seconds per scan and
FLAMeS about 10 seconds (median, on the L40S GPU).

| Test set (22 scans) | Dice (mean) | Dice (median) | Lesion F1 (mean) |
|---|---|---|---|
| FLAMeS | 0.648 | 0.677 | 0.514 |
| LST-AI | 0.386 | 0.418 | 0.278 |

## Is the low LST-AI score real?

Yes. The checks of script 05c found no setup problem:

| Check | Result |
|---|---|
| Grid | 22 of 22 masks on the same grid as our scans; both in LAS orientation |
| Shift | the best shift raises the mean Dice only from 0.386 to 0.388; 17 of 22 scans are best without any shift |
| Flip | mirroring makes it much worse (best mirrored Dice 0.073) |
| Volume | LST-AI marks less than the truth: median 3.5 mL against 5.6 mL; it marks more than the truth in only 7 of 22 scans |
| Median Dice | 0.418, close to the 0.43 that the FLAMeS paper reports for LST-AI on MSLesSeg |

So LST-AI simply under-segments MSLesSeg, which matches what the FLAMeS authors found. Our FLAMeS median
(0.677) is lower than the 0.74 in their paper. They tested on a different set of MSLesSeg scans (51 instead
of our 22) and used a different skull-stripping, so a small difference is expected.
