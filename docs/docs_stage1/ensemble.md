# Stage 1: ensemble and post-processing

nnU-Net and Swin UNETR are combined into one prediction, and the lesion outlines of that combination are
then improved. Every setting here is chosen on the **out-of-fold predictions** of the 92 training scans
only. The test scans are not looked at; the chosen settings are applied to them once at the end.

## Code

```
notebooks/scripts_stage1/ensemble/
├── _common.py                 makes the shared code in src_stage1 importable
├── 10_ensemble_grid.py        weighted average of nnU-Net and Swin, weight and threshold by grid search
├── 10b_ensemble_stacking.py   a learned combination (logistic regression), as a comparison
└── 14_refine_ensemble.py      grows lesion outlines that are too small (and tests splitting merged lesions)
```

All scripts are run from the repository root and read `notebooks/configs_stage1/config.yaml`. They need
the out-of-fold and test predictions of nnU-Net (07) and Swin UNETR (09).

## 10: weighted average (grid search)

For every voxel, the two probabilities are averaged with a weight w:

```
p = w × p_nnunet + (1 − w) × p_swin        lesion where p ≥ t
```

The script tries w = 0, 0.1, …, 1 and t = 0.02 … 0.70 on the out-of-fold predictions. w = 1 means
"nnU-Net alone" and w = 0 "Swin alone", so the same grid also shows whether combining helps at all. The
pair with the best mean lesion F1 is kept (Dice breaks ties).

The script saves a second setting of the same ensemble, `ensemble_candidates`. It uses a very low
threshold so that it finds as many true lesions as possible, and was meant as the input for a stage-2
filter that removes false lesions.

```bash
python notebooks/scripts_stage1/ensemble/10_ensemble_grid.py
```

## 10b: learned combination (stacking)

As a comparison to the simple average, I also tried a learned combination: a logistic regression that
gets, for every voxel, both probabilities, their logits, their difference and product, and the FLAIR, T1
and T2 intensities. To avoid cheating, it is trained only on out-of-fold predictions, and its own score
comes from a second patient-grouped cross-validation over the same 5 folds.

```bash
python notebooks/scripts_stage1/ensemble/10b_ensemble_stacking.py
```

## 14: growing outlines that are too small

Script 13 showed that many "missed" lesions are actually found, but drawn far too small. At the edge of
a lesion the probability often drops below the threshold, so only the core is marked. Under our
evaluation rule (IoU ≥ 0.35) such a lesion counts as missed **and** as a false lesion.

Script 14 fixes the shapes, and never removes a lesion:

1. **Grow:** every lesion of the ensemble grows into the connected voxels around it, as long as their
   probability is still at least `t_low`. It only grows from lesions that were already there, so it can't
   create new ones.
2. **Keep apart** (tested, not used): growing can make two neighbouring lesions touch. This option lets
   each lesion grow on its own and keeps a border between them.
3. **Split** (tested, not used): a blob with several clear peaks is cut along the valleys between them.

All combinations are tried on the out-of-fold predictions, and the one with the best mean lesion F1 is
kept. If two are equal, the gentler change wins. The result is saved as `ensemble_refined`, the final
stage-1 method.

```bash
python notebooks/scripts_stage1/ensemble/14_refine_ensemble.py
python notebooks/scripts_stage1/ensemble/14_refine_ensemble.py --name ensemble_refined_v2   # with "keep apart"
```
