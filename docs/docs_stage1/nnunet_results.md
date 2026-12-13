# Stage 1: nnU-Net results

The result files are in `results/results_stage1/nnunet/`:

| File | What it is |
|---|---|
| `plans.json` | the network and preprocessing nnU-Net chose (ResEnc M) |
| `dataset.json`, `dataset_fingerprint.json` | dataset description and nnU-Net's statistics of it |
| `fold_X/epoch_metrics.csv` | one row per epoch (losses, pseudo Dice, learning rate, time, GPU memory) |
| `fold_X/progress.png` | nnU-Net's training curves |
| `fold_X/training_log.txt` | nnU-Net's own log: the configuration and split it used, every epoch, every restart (all restarts joined into one file, in time order) |
| `oof_per_case_metrics.csv` | out-of-fold scores for each of the 92 training scans |

## What nnU-Net chose

nnU-Net planned a 3D network with patches of 128 × 128 × 128 voxels at 1 mm, a batch size of 2, and
6 stages with 32 to 320 feature maps. Each channel (FLAIR, T1, T2) is z-score normalised per scan.

## Training

All five folds were trained in parallel on one L40S GPU (about 8.7 GB of GPU memory each). One epoch took
about 4.4 minutes, so a fold needed roughly three days of pure training. Because of server restarts
the runs took from 25 November to 2 December 2026, and each fold reached its full 1000 epochs.

After a restart nnU-Net goes back to its last checkpoint, which it saves every 50 epochs. The epochs
between that checkpoint and the restart were therefore trained twice and appear twice in
`epoch_metrics.csv`; the later row is the one that counts.

nnU-Net's "pseudo Dice" in the curves was 0.76–0.84 at the end. It is measured on random patches during
training, so it is higher than the real Dice on whole scans and is only useful for following the
training.

## Out-of-fold results

Each of the 92 training scans was predicted by the model that did not see it. These are the numbers I
compare the other methods with. The lesion-wise numbers use the rule from the README: a lesion counts as
found if a predicted lesion matches it with IoU ≥ 0.35.

| Fold | Scans | Dice | Lesion F1 | Lesion sensitivity | Lesion precision | False lesions per scan |
|---|---|---|---|---|---|---|
| 0 | 17 | 0.759 | 0.651 | 0.657 | 0.657 | 6.9 |
| 1 | 15 | 0.717 | 0.577 | 0.573 | 0.609 | 10.5 |
| 2 | 25 | 0.724 | 0.615 | 0.591 | 0.653 | 10.6 |
| 3 | 19 | 0.717 | 0.606 | 0.625 | 0.607 | 9.3 |
| 4 | 16 | 0.744 | 0.577 | 0.611 | 0.569 | 9.3 |
| **All** | **92** | **0.732** | **0.607** | **0.611** | **0.623** | **9.4** |

The Dice varies from scan to scan (standard deviation 0.124, median 0.768). The weakest scan is
P020_T2 with a Dice of 0.342.

With the looser ISBI-2015 rule (a lesion counts as found if it overlaps by at least one voxel), the
lesion F1 rises to 0.778. A large part of the gap comes from lesions that are found but outlined
differently from the reference, or merged with a neighbour.

### By lesion size

| Lesion size | Reference lesions | Found | Sensitivity | False lesions of this size |
|---|---|---|---|---|
| very small (< 10 mm³) | 108 | 3 | 0.03 | 191 |
| small (10–100 mm³) | 1442 | 747 | 0.52 | 517 |
| medium (100–400 mm³) | 620 | 434 | 0.70 | 114 |
| large (> 400 mm³) | 279 | 226 | 0.81 | 44 |

Most of the errors are in small lesions. Very small lesions are almost never found, and most of the
false lesions are very small or small. This is the main motivation for stage 2, which looks at each
predicted lesion again and removes the ones that are probably false.
