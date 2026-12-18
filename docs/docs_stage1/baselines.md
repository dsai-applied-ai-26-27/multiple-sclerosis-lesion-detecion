# Stage 1: baselines

To know whether our models are actually good, they need something to be compared with. I used three
baselines, from the simplest possible method to the strongest published tools that anyone can download.
None of them is trained on our data, and all of them run only on the 22 test scans.

## Code

```
notebooks/scripts_stage1/baselines/
├── _common.py                 makes the shared code in src_stage1 importable
├── 04_baseline_threshold.py   FLAIR intensity threshold (no learning)
├── 05a_run_lst_ai.py          LST-AI, a published pretrained MS lesion tool
├── 05b_run_flames.py          FLAMeS, a published pretrained nnU-Net for MS lesions
└── 05c_check_lst_ai.py        checks that the low LST-AI score is not a setup mistake
```

All scripts are run from the repository root and read `notebooks/configs_stage1/config.yaml`.
Their predictions are saved in the same format as our own models, so script 11 scores them in exactly
the same way.

## 04: FLAIR threshold

MS lesions are bright on FLAIR, so the simplest possible method is to mark every voxel that is bright
enough. Each FLAIR is first z-scored inside the brain (this removes the large brightness differences
between scanners), and then one cut-off is chosen on the training scans. It is a single number, not a
learned model, so no cross-validation is needed. The cut-off with the best mean Dice is then applied once
to the test scans.

This baseline shows how hard the task is without any learning: any real model should beat it easily.

```bash
python notebooks/scripts_stage1/baselines/04_baseline_threshold.py
```

## 05a: LST-AI

[LST-AI](https://doi.org/10.1016/j.nicl.2024.103611) (Wiltgen et al. 2024) is an ensemble of three
3D U-Nets that uses T1 and FLAIR. It was trained on 491 scans from one hospital in Munich, so it has never
seen MSLesSeg, which makes it a fair comparison. Our scans are already skull-stripped, so it is run with
the `--stripped` option.

LST-AI needs a different PyTorch version than nnU-Net, so I installed it in its own environment
(`.venv_lst`). The script calls it from there, so it is still run from the normal environment.

```bash
python notebooks/scripts_stage1/baselines/05a_run_lst_ai.py --cases P054_T1   # one scan first
python notebooks/scripts_stage1/baselines/05a_run_lst_ai.py                   # all 22 test scans
```

## 05b: FLAMeS

[FLAMeS](https://doi.org/10.1101/2025.05.19.25327707) (La Rosa et al. 2025) is an nnU-Net trained on
FLAIR scans from several centres. Its weights are published on Hugging Face, so it runs with the nnU-Net
we already use, with the same settings as the authors' own app. The FLAMeS paper used MSLesSeg only as an
external test set, never for training, so this comparison is fair too. It is the strongest published
competitor.

The FLAMeS authors recommend a different skull-stripping tool (SynthStrip) than the one used for MSLesSeg.
This is a small difference, and it is reported.

```bash
python notebooks/scripts_stage1/baselines/05b_run_flames.py --download   # first time: download the weights
python notebooks/scripts_stage1/baselines/05b_run_flames.py
```

## 05c: is the low LST-AI score real?

LST-AI scored much lower than I expected, so before reporting it I checked that our setup was not the
reason. The script checks five things on the 22 test scans:

1. **Grid:** the LST-AI masks have the same size and position as our scans.
2. **Shift:** does the Dice improve if the LST-AI mask is moved by up to 3 voxels? A big improvement
   would mean the masks are misaligned.
3. **Flip:** does the Dice improve if the mask is mirrored? That would mean a wrong orientation.
4. **Volume:** does LST-AI mark far too much or too little?
5. **Median Dice** of LST-AI and FLAMeS, which is the number the FLAMeS paper reports for MSLesSeg.

```bash
python notebooks/scripts_stage1/baselines/05c_check_lst_ai.py
```
