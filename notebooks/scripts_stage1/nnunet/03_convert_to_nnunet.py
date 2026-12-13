"""03 - Put the data into nnU-Net's folder format.

    nnUNet_raw/Dataset501_MSLesSeg/
        imagesTr/P001_T1_0000.nii.gz   FLAIR   (channel 0)
                 P001_T1_0001.nii.gz   T1      (channel 1)
                 P001_T1_0002.nii.gz   T2      (channel 2)
        labelsTr/P001_T1.nii.gz        mask as uint8 (0/1)
        imagesTs/...                   official test scans
        labelsTs/...                   test masks (nnU-Net ignores them, I use them only for evaluation)
        dataset.json
        splits_final.json              my patient-grouped folds (06 copies it to nnUNet_preprocessed)

The excluded scan (P049_T2) is left out. No intensity change is made here, because nnU-Net
z-scores each scan itself.
"""
import _common  # noqa: F401
import json
import shutil
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mslesion.config import base_parser, load_config
from mslesion.io import MODALITIES, load_nifti, read_index, read_splits, save_mask, training_cases
from mslesion.logging_utils import get_logger


def copy_image(src, dst):
    src, dst = Path(src), Path(dst)
    if src.name.endswith(".nii.gz"):
        shutil.copyfile(src, dst)
    else:  # .nii -> .nii.gz
        import nibabel as nib
        nib.save(nib.load(str(src)), str(dst))


def convert(job):
    row, img_dir, lbl_dir = job
    for ch, mod in enumerate(MODALITIES):
        copy_image(row[mod], img_dir / f"{row['case_id']}_{ch:04d}.nii.gz")
    data, img = load_nifti(row["mask"])
    save_mask(data > 0.5, img, lbl_dir / f"{row['case_id']}.nii.gz")
    return row["case_id"]


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, N = cfg["paths"], cfg["nnunet"]
    log = get_logger("nnunet_convert", Path(P["logs"]) / "03_convert.log")
    idx, splits = read_index(cfg), read_splits(cfg)
    ds = Path(P["nnunet_raw"]) / f"Dataset{N['dataset_id']:03d}_{N['dataset_name']}"
    dirs = {s: ds / s for s in ["imagesTr", "labelsTr", "imagesTs", "labelsTs"]}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # only scans that are in the splits (QC-excluded training scans are left out)
    ref = idx.set_index("case_id")
    train_ids, test_ids = training_cases(splits), splits["test_cases"]
    jobs = [(dict(ref.loc[c].to_dict(), case_id=c), dirs["imagesTr"], dirs["labelsTr"]) for c in train_ids]
    jobs += [(dict(ref.loc[c].to_dict(), case_id=c), dirs["imagesTs"], dirs["labelsTs"]) for c in test_ids]
    with Pool(cfg["num_workers"]) as pool:
        for i, cid in enumerate(pool.imap_unordered(convert, jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                log.info(f"converted {i}/{len(jobs)}")

    n_train = len(train_ids)
    dataset_json = {
        "channel_names": {str(i): m.upper() for i, m in enumerate(MODALITIES)},
        "labels": {"background": 0, "lesion": 1},
        "numTraining": n_train,
        "file_ending": ".nii.gz",
        "name": N["dataset_name"],
        "description": "MSLesSeg (Guarnera et al. 2025, CC BY 4.0), MNI 1mm, skull-stripped",
    }
    with open(ds / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)

    nn_splits = [{"train": f["train_cases"], "val": f["val_cases"]} for f in splits["folds"]]
    with open(ds / "splits_final.json", "w") as f:
        json.dump(nn_splits, f, indent=2)
    n_tr_files = len(list(dirs["imagesTr"].glob("*.nii.gz")))
    assert n_tr_files == 3 * n_train, f"expected {3 * n_train} training images, found {n_tr_files}"
    log.info(f"dataset written to {ds}  ({n_train} train scans, {len(test_ids)} test scans, "
             f"{len(splits.get('excluded_cases', []))} excluded by QC)")
    log.info("Next: python notebooks/scripts_stage1/nnunet/06_train_nnunet.py")


if __name__ == "__main__":
    main()
