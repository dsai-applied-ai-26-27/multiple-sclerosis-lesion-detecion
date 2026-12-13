# Stage 1: nnU-Net

nnU-Net is the first of the two stage-1 models (the second is Swin UNETR). I chose it because it is the
strongest standard baseline for 3D medical segmentation: it sets up the network, the preprocessing and
the training schedule by itself from the dataset, so the result does not depend on my own tuning.
The **ResEnc M** preset (a U-Net with residual blocks) was used, which is the recommended nnU-Net v2
setup for a single GPU.

## Code

```
notebooks/
├── scripts_stage1/nnunet/
│   ├── _common.py                 makes the shared code in src_stage1 importable
│   ├── 03_convert_to_nnunet.py    data -> nnU-Net folder format + my folds
│   ├── 06_train_nnunet.py         planning, preprocessing and training of the 5 folds
│   └── 07_predict_nnunet.py       out-of-fold and test predictions
└── src_stage1/
    ├── mslesion/nnunet_utils.py   nnU-Net settings + a prediction loop without shared memory
    └── nnunet/nnUNetTrainerLogged.py   standard nnU-Net trainer + extra logging
```

All scripts are run from the repository root and read `notebooks/configs_stage1/config.yaml`
(section `nnunet`). They need the outputs of the data preparation (scripts 00–02).

## 03: converting the data

nnU-Net expects a fixed folder layout and file names. Each scan becomes three image files, one per
channel (FLAIR = 0, T1 = 1, T2 = 2), and one mask file with the values 0 and 1. The official test scans go
into `imagesTs/` and `labelsTs/`. nnU-Net never looks at the test masks; they are only used in the final
evaluation. The excluded scan P049_T2 is left out.

The script also writes `dataset.json` (channels and labels) and `splits_final.json`. That second file is
important: it contains **my patient-grouped folds** from `splits.json`. nnU-Net's own split works per
scan, so two timepoints of the same patient could end up on both sides of a fold, which would make the
validation scores too optimistic.

No intensities are changed here, because nnU-Net normalises every scan itself (z-score per channel).

```bash
python notebooks/scripts_stage1/nnunet/03_convert_to_nnunet.py
```

## 06: training

The script does four things:

1. It copies my trainer (`nnUNetTrainerLogged`) into the installed nnU-Net package, so nnU-Net can find
   it by name.
2. It runs nnU-Net's planning and preprocessing with the ResEnc M planner. This is where nnU-Net decides
   the patch size, the network depth and the batch size.
3. It replaces nnU-Net's split with my `splits_final.json`.
4. It trains the folds, each for 1000 epochs of 250 steps with 2 patches per step (the nnU-Net default).

The training was run in the background on the JupyterHub server. Our server was restarted several times
during the runs, so the script can continue where it stopped (`--resume`). nnU-Net then goes back to its
last checkpoint, which it saves every 50 epochs.

```bash
nohup python notebooks/scripts_stage1/nnunet/06_train_nnunet.py --folds 0 > nnunet_fold0.out 2>&1 &
# after a restart:
nohup python notebooks/scripts_stage1/nnunet/06_train_nnunet.py --folds 0 --skip-preprocess --resume > nnunet_fold0.out 2>&1 &
```

## The trainer

`nnUNetTrainerLogged` is the standard nnU-Net trainer. **Nothing about the training is changed**: same
loss (Dice + cross-entropy), same augmentation, same learning-rate schedule. I only added:

- an `epoch_metrics.csv` file per fold with one row per epoch (training and validation loss, nnU-Net's
  pseudo Dice, learning rate, time per epoch, GPU memory), plus the same values in TensorBoard;
- a setting for the number of epochs, which was useful for short test runs;
- an option to skip nnU-Net's final validation. That step crashed on our server (see below), and script
  07 does the same job.

## 07: predictions

Two sets of predictions are made:

- **Out-of-fold (OOF):** every training scan is predicted by the one fold model that did not see it.
  These predictions are used for every later decision (ensemble weights, thresholds, stage 2), so the
  test set stays untouched until the end.
- **Test:** every test scan is predicted by all five fold models, and their probabilities are averaged.

The prediction itself is the same as nnU-Net's own (`nnUNetv2_predict`): sliding window with Gaussian
weighting and mirroring as test-time augmentation. Each scan is saved as a mask (`.nii.gz`) and a
probability map (`_prob.npz`) in the format all my scripts use.

```bash
python notebooks/scripts_stage1/nnunet/07_predict_nnunet.py            # OOF + test
python notebooks/scripts_stage1/nnunet/07_predict_nnunet.py --only oof
```

## Why there is my own prediction loop

`nnUNetv2_predict` and nnU-Net's final validation pass scans between helper processes through shared
memory (`/dev/shm`). On our JupyterHub server this memory is only 64 MB, so both crashed with
"No space left on device". The function `sequential_predict()` in `nnunet_utils.py` does the same
prediction one scan after another in a single process, so no shared memory is needed. For the same
reason, data augmentation during training runs in the main process (`nnUNet_n_proc_DA=0`). This makes
training slower, but it does not change the results.
