# Stage 1: Swin UNETR results

The result files are in `results/results_stage1/swin/`:

| File | What it is |
|---|---|
| `fold_X/epoch_metrics.csv` | one row per epoch (training loss, learning rate, time, GPU memory); every 10th epoch also has the validation Dice and lesion F1 |
| `fold_X/progress.png` | training curves |
| `fold_X/training_log.txt` | the training log: settings, every epoch, every restart and the final summary |
| `oof_per_case_metrics.csv` | out-of-fold scores for each of the 92 training scans |

The start of fold 0's log has two short test runs (2 epochs on 4 scans) from 2 December, before the real
training. In the first one only 94 of 126 pretrained encoder tensors were loaded, because MONAI names
two layers differently from the checkpoint. This was fixed before the real run, and every real run loaded
all 126.

## Training

Folds 0, 1 and 2 were trained in parallel on one L40S GPU from 2 to 8 December 2026. Folds 3 and 4 followed
from 11 to 13 December, after a short break in which the server was needed for another project. Each fold used about 9.9 GB of GPU
memory.

| Fold | Training scans | Median time per epoch | Pure training time |
|---|---|---|---|
| 0 | 75 | 65 s | 66 h |
| 1 | 77 | 67 s | 67 h |
| 2 | 67 | 59 s | 64 h |
| 3 | 73 | 43 s | 44 h |
| 4 | 76 | 44 s | 45 h |

Folds 3 and 4 were faster because only two folds shared the GPU instead of three. Our server was shut down
several times, often at night, so the runs were resumed 9 times for folds 0–2 and
3 times for folds 3–4. Because a checkpoint is saved after every epoch, no epoch was trained twice, and
each fold reached all 3333 epochs.

### Validation during training

Every 10 epochs, the model was checked on the whole held-out scans of its fold (threshold 0.5, no
test-time augmentation):

| Fold | Best lesion F1 (epoch) | Best Dice (epoch) | Final lesion F1 | Final Dice |
|---|---|---|---|---|
| 0 | 0.666 (939) | 0.763 (1169) | 0.639 | 0.756 |
| 1 | 0.617 (739) | 0.740 (549) | 0.568 | 0.724 |
| 2 | 0.622 (1249) | 0.734 (1269) | 0.604 | 0.724 |
| 3 | 0.607 (729) | 0.705 (919) | 0.576 | 0.693 |
| 4 | 0.617 (459) | 0.750 (459) | 0.572 | 0.736 |

The validation scores were highest between epochs 450 and 1300 and then stayed level or dropped slightly
until the end, while the training loss kept going down. So Swin was clearly not under-trained, and about
1500 epochs would probably have given almost the same result in half the time.

The best epochs are shown only for reference. They were picked on the held-out fold itself, so using them
would make the out-of-fold scores too optimistic. All predictions use the final epoch, as for nnU-Net.

## Out-of-fold results

Each of the 92 training scans was predicted by the model that did not see it (final epoch, with mirror
test-time augmentation). The lesion-wise numbers use the rule from the README: a lesion counts as found if
a predicted lesion matches it with IoU ≥ 0.35.

| Fold | Scans | Dice | Lesion F1 | Lesion sensitivity | Lesion precision | False lesions per scan |
|---|---|---|---|---|---|---|
| 0 | 17 | 0.763 | 0.643 | 0.672 | 0.628 | 8.4 |
| 1 | 15 | 0.729 | 0.580 | 0.628 | 0.552 | 13.9 |
| 2 | 25 | 0.731 | 0.626 | 0.600 | 0.680 | 9.7 |
| 3 | 19 | 0.705 | 0.609 | 0.619 | 0.627 | 8.3 |
| 4 | 16 | 0.741 | 0.578 | 0.646 | 0.548 | 10.9 |
| **All** | **92** | **0.733** | **0.610** | **0.630** | **0.616** | **10.0** |

Swin UNETR and nnU-Net end up almost level: nnU-Net had Dice 0.732 and lesion F1 0.607 on the same scans
(see `nnunet_results.md`). Swin finds a few more lesions (sensitivity 0.630 vs 0.611) but also marks a
few more false ones (10.0 vs 9.4 per scan).

The Dice varies from scan to scan (standard deviation 0.133, median 0.765). The weakest scan is P017_T1
with a Dice of 0.369. With the looser ISBI-2015 rule (a lesion counts as found if it overlaps by at least
one voxel), the lesion F1 rises to 0.761.

### By lesion size

| Lesion size | Reference lesions | Found | Sensitivity | False lesions of this size |
|---|---|---|---|---|
| very small (< 10 mm³) | 108 | 3 | 0.03 | 181 |
| small (10–100 mm³) | 1442 | 781 | 0.54 | 575 |
| medium (100–400 mm³) | 620 | 447 | 0.72 | 124 |
| large (> 400 mm³) | 279 | 235 | 0.84 | 44 |

The pattern is the same as for nnU-Net: very small lesions are almost never found, and most false lesions
are very small or small. Swin finds slightly more small, medium and large lesions than nnU-Net. The two models
are combined in the next step (the ensemble), and the test-set results of all methods are reported
together in the evaluation.
