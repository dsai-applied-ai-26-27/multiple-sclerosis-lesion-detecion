# Stage 1 – Data preparation (scripts 00–02)

This is the first part of my pipeline. Before training anything I wanted to be sure the data was complete, that I knew
which scans had problems, and that the cross-validation split was fixed once and never changed again. Scripts 00–02 do
exactly that. Everything that was run later (baselines, nnU-Net, Swin UNETR, the ensemble and the evaluation) reads the two
files they produce: the scan list `work/index.csv` and the split `work/splits.json`.

## How the code is organised

| Folder | What is in it |
|---|---|
| `notebooks/scripts_stage1/` | the scripts, numbered in the order they are run |
| `notebooks/src_stage1/mslesion/` | shared code that the scripts import (you never run these files directly) |
| `notebooks/configs_stage1/config.yaml` | all settings in one place |
| `results/results_stage1/` | the outputs from my run on the server |
| `work/` | created when the scripts run; holds the index, QC pictures, logs and later the models (not in git) |

The shared code is kept in a separate package so that every step uses the same definitions. For example, what counts as a
lesion is written once in `lesions.py` and every script imports it from there. The modules used in this stage are:

- `config.py` reads the config file and turns the folder names in it into full paths
- `io.py` loads and saves scans and predictions, builds the brain mask, and reads the index and the split
- `lesions.py` has the lesion definition and the lesion matching
- `qc.py` has the automatic quality checks and draws the QC pictures
- `logging_utils.py` writes timestamped logs to the screen and to `work/logs/`

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The only thing to change is `paths.root` in `notebooks/configs_stage1/config.yaml`. It should point to the folder that
contains `data/MSLesSeg`. Setting `export MSL_ROOT=/path/to/folder` works too. All scripts are run from the repository
root. (`requirements.txt` also explains how PyTorch was replaced to match the server's GPU driver, but that only matters
for training.)

## 00 – Download and check the data

```bash
python notebooks/scripts_stage1/00_download_mslesseg.py
python notebooks/scripts_stage1/00_download_mslesseg.py --with-raw   # also the raw scans, 1.3 GB
```

This downloads MSLesSeg from Figshare (dataset 27919209, CC BY 4.0). It checks every file against its MD5 checksum
and unzips a file only if the target folder is still empty. I wanted it to be safe to run again, so files that are
already there and correct are skipped. On our server the data had already been uploaded, so in practice this script
only confirmed that the zip files were complete.

## 01 – Check every scan and build the index

```bash
python notebooks/scripts_stage1/01_verify_dataset.py
```

The script first finds all scans under `train/` and `test/` and reads the patient, timepoint and sequence from the file
names. A case ID like `P015_T1` means patient 15, timepoint 1; these are the dataset's own codes.

Then it checks each scan. I did not want to rely only on looking at pictures, so I wrote checks that run on every scan:

| Check | What is checked | What happens if it fails |
|---|---|---|
| Structure | all 4 files are there, same size and position, mask contains only 0 and 1 and is not empty | excluded |
| Coverage | how well the T1 and T2 brain regions overlap the FLAIR brain region (Dice) | below 0.3 the sequence is basically empty → excluded; below 0.8 the skull was probably left in or part of the brain is missing → suspicious |
| Alignment | mutual information between FLAIR and T1/T2, compared with copies shifted by ±3 mm | switched off (see below) |
| Manual list | scans our team had already flagged when we looked through the data | suspicious |

I had planned the alignment check as a way to catch misregistered sequences, but it did not work on this dataset. The
T1 and T2 images in MSLesSeg were upsampled from thick slices and are quite blurry. Because of that, more than half of
the normal scans failed the check, so it could not tell good scans from bad ones. It was therefore turned off, but the numbers
are still saved in the report.

Each scan ends up with one of three statuses:

- **ok**: nothing was found.
- **suspicious**: kept for training, but worth looking at.
- **excluded**: every later script leaves it out.

Test scans are never excluded. If something is wrong with one, it is only reported, because I wanted the test set to
stay exactly the official one.

The script writes:
- `work/index.csv`, which lists all scans with their file paths, status, reasons, lesion volume and number of lesions.
- `work/qc/summary.txt` and `work/qc/qc_report.csv`.
- For every flagged scan, a folder with a `reason.txt` and a `snapshot.png`.

If a decision looks wrong after checking the pictures, it can be overridden in the config (`qc.force_exclude` or
`qc.force_keep`), and 01 and 02 are run again. I only allowed myself to do this before training, never after seeing any
results.

The brain mask relies on the fact that the scans are already skull-stripped, so brain simply means non-zero voxels.
A voxel counts as brain if it is non-zero in at least two of the three sequences. That way one bad sequence (skull
left in, or almost empty) does not ruin the mask.

## 01b – Picture of any scan

```bash
python notebooks/scripts_stage1/01b_qc_snapshots.py --cases P015_T1 P016_T1
```

This is a small helper I used to compare a flagged scan with a normal one. Each picture shows FLAIR, T1 and T2 at four
axial slices. The yellow line is the FLAIR brain outline and red marks the lesions. The pictures are saved to
`work/qc/manual/`.

## 02 – Cross-validation split

```bash
python notebooks/scripts_stage1/02_make_splits.py
```

The official test patients are kept completely apart and used only once, at the very end. The training patients
(minus the excluded scans) are split into 5 folds.

The most important rule is that all timepoints of the same patient go into the same fold. Many patients in MSLesSeg
have two or three scans, and they look very similar. If one of them were in training and another in validation, the
validation score would be too optimistic. nnU-Net's default split works per scan and would make exactly that mistake,
so I make my own split and give it to nnU-Net.

I also wanted every fold to have a similar mix of light and heavy cases. So the patients are sorted by their mean lesion
volume and deal them out in shuffled rounds of five. The seed is fixed at 42, so the same index always gives the same
split.

The result is `work/splits.json`. For each fold it lists the validation patients, the validation scans and the
training scans, plus the test scans and the excluded scans. All trained models depend on this exact file. A copy
is in `results/results_stage1/splits.json`, and it should not be regenerated once training has started.

## Lesion definition

These rules were fixed before any model was trained, and every method in the project is scored with them:

- A lesion is a 3D connected component, using 26-connectivity.
- Components smaller than 3 mm³ are removed, from both the prediction and the ground truth.
- A predicted lesion and a true lesion match if their IoU is at least 0.35. Each lesion can be matched only once, and
  the pairs with the highest IoU are taken first.
- The looser ISBI-2015 rule, where any overlap counts as a detection, is also reported as a sensitivity check.
