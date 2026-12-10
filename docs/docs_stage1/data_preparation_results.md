# Stage 1 – Data preparation: results

I ran scripts 01 and 02 on the server on 23 November 2026. The output files are in `results/results_stage1/`:

| File | From | What it contains |
|---|---|---|
| `qc_summary.txt` | 01 | the excluded and suspicious scans and why |
| `qc_report.csv` | 01 | the QC measurements for every scan |
| `splits.json` | 02 | the 5 folds, the test scans and the excluded scans |
| `02_splits.log` | 02 | size and lesion load of each fold |

## The dataset

MSLesSeg has 115 scans:
- **Training:** 93 scans from 53 patients. Some patients were scanned once and some two or three times.
- **Test:** the official test set of 22 scans from 22 patients.

Every scan has FLAIR, T1 and T2 plus an expert lesion mask. They come already skull-stripped and registered to the
same grid.

## Quality control

| Status | Training | Test | Total |
|---|---|---|---|
| ok | 85 | 22 | 107 |
| suspicious (kept) | 7 | 0 | 7 |
| excluded | 1 | 0 | 1 |

Only one scan had to be excluded. In **P049_T2** the T1 image is practically empty: its brain region does not overlap
the FLAIR at all. The raw T1 of this scan has only 31 slices, so there is nothing usable to give the model.

Seven scans were flagged as suspicious:

| Scan | Finding | Probable reason |
|---|---|---|
| P044_T1, P045_T1, P053_T1 | the FLAIR brain region is 3.3–3.5 L, while T1 and T2 are around 2.0–2.3 L | skull not fully removed in FLAIR |
| P024_T1, P052_T2 | the T2 brain region is 3.3–3.5 L, while FLAIR is 1.6–2.1 L | skull or neck left in T2 |
| P015_T1, P020_T1 | flagged when our team went through the scans | T1 possibly misaligned with FLAIR |

It was reassuring that the automatic checks agreed with what our team found by looking at the scans. P049_T2 was
excluded, and the five skull and coverage problems were all caught. The two possible misalignments are the only ones that
had to be added by hand, which makes sense because the automatic alignment check was turned off.

I kept all seven suspicious scans for training. In each case only one sequence is affected, and the lesion masks are
drawn on FLAIR:
- Extra skull or neck is tissue outside the brain. The two-out-of-three brain mask and the intensity normalisation
  inside the models are meant to deal with that.
- A slight misalignment adds some noise, but I did not think it was a reason to throw the scan away.

All 22 test scans passed QC.

## Cross-validation split

After leaving out P049_T2, 92 training scans from 53 patients went into the split.

| Fold | Validation patients | Validation scans | Training scans | Mean lesion volume (mL) | Lesions per scan |
|---|---|---|---|---|---|
| 0 | 11 | 17 | 75 | 12.6 | 23.6 |
| 1 | 10 | 15 | 77 | 11.3 | 29.7 |
| 2 | 11 | 25 | 67 | 12.3 | 31.6 |
| 3 | 11 | 19 | 73 | 12.6 | 23.2 |
| 4 | 10 | 16 | 76 | 12.1 | 23.2 |

The lesion load came out well balanced, with a mean lesion volume between 11.3 and 12.6 mL in every fold. The number
of scans per fold differs more (15 to 25). That is expected, because the split is by patient and patients have different
numbers of timepoints. Fold 2 simply got more patients with three scans. The number of lesions per scan also varies a
bit (23 to 32), since the folds were balanced on lesion volume and not on lesion count.

With this split, every training scan is in exactly one validation fold. Its out-of-fold prediction comes from the
model that never saw it during training. I used these out-of-fold predictions for every decision about models and the
ensemble, and kept the 22 test scans for a single final evaluation.

nnU-Net, Swin UNETR and the ensemble were all trained and evaluated with this exact `splits.json`.
