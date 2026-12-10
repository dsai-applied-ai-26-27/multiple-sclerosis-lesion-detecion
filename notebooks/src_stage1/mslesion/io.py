"""Reading/writing scans, the dataset index and predictions in ONE standard format.

I save the predictions of every method the same way, so scripts 10/11/12 can read all of them:
    <paths.predictions>/<method>/<split>/<case_id>.nii.gz        binary mask, uint8, same grid as FLAIR
    <paths.predictions>/<method>/<split>/<case_id>_prob.npz      optional, key "prob", float16,
                                                                 lesion probability in nibabel axis order
    split = "oof"  (training scans, predicted by the fold model that did NOT train on them)
          | "test" (official MSLesSeg test scans)
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

MODALITIES = ["flair", "t1", "t2"]


# ------------------------------------------------------------------ scans ---
def load_nifti(path, dtype=np.float32):
    img = nib.load(str(path))
    return np.asarray(img.dataobj, dtype=dtype), img


def voxel_spacing(img) -> tuple[float, float, float]:
    return tuple(float(z) for z in img.header.get_zooms()[:3])


def load_mask(path) -> tuple[np.ndarray, nib.Nifti1Image]:
    data, img = load_nifti(path)
    return data > 0.5, img


def save_mask(mask: np.ndarray, ref_img, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(np.uint8)
    out = nib.Nifti1Image(mask.astype(np.uint8), ref_img.affine, hdr)
    out.header.set_slope_inter(1, 0)
    nib.save(out, str(path))


def save_prob(prob: np.ndarray, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, prob=prob.astype(np.float16))


def load_prob(path) -> np.ndarray:
    with np.load(path) as f:
        return f["prob"].astype(np.float32)


def brain_mask(*volumes: np.ndarray) -> np.ndarray:
    """Scans are skull-stripped, so brain = non-zero voxels.

    With 3 sequences a voxel counts as brain if it is non-zero in at least 2 of them (majority vote).
    This is robust to the problems found in QC: one sequence with the skull left in (too big) or
    one almost-empty sequence (too small). With 1-2 sequences: non-zero in any of them."""
    count = np.zeros(volumes[0].shape, dtype=np.uint8)
    for v in volumes:
        count += (v != 0)
    return count >= (2 if len(volumes) >= 3 else 1)


def training_cases(splits: dict) -> list[str]:
    """All training scans that are used (= union of the validation folds; QC-excluded scans are not in it)."""
    return sorted(c for f in splits["folds"] for c in f["val_cases"])


def zscore_in_mask(vol: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = vol[mask]
    mu, sd = float(vals.mean()), float(vals.std())
    out = np.zeros_like(vol, dtype=np.float32)
    out[mask] = (vol[mask] - mu) / max(sd, 1e-8)
    return out


def bbox(mask: np.ndarray, margin: int = 2):
    """Slices of the bounding box of mask (+margin). Whole volume if mask is empty."""
    if not mask.any():
        return tuple(slice(0, s) for s in mask.shape)
    idx = np.nonzero(mask)
    return tuple(slice(max(int(i.min()) - margin, 0), min(int(i.max()) + margin + 1, s))
                 for i, s in zip(idx, mask.shape))


# ------------------------------------------------------------------ index ---
def read_index(cfg) -> pd.DataFrame:
    p = cfg["paths"]["index_csv"]
    if not Path(p).exists():
        raise FileNotFoundError(f"{p} not found - run scripts/01_verify_dataset.py first")
    return pd.read_csv(p)


def read_splits(cfg) -> dict:
    import json
    p = cfg["paths"]["splits_json"]
    if not Path(p).exists():
        raise FileNotFoundError(f"{p} not found - run scripts/02_make_splits.py first")
    with open(p) as f:
        return json.load(f)


def case_row(index: pd.DataFrame, case_id: str) -> pd.Series:
    return index.set_index("case_id").loc[case_id]


# ------------------------------------------------------------ predictions ---
def pred_dir(cfg, method: str, split: str) -> Path:
    return Path(cfg["paths"]["predictions"]) / method / split


def pred_paths(cfg, method: str, split: str, case_id: str) -> tuple[Path, Path]:
    d = pred_dir(cfg, method, split)
    return d / f"{case_id}.nii.gz", d / f"{case_id}_prob.npz"


def save_prediction(cfg, method, split, case_id, ref_img, seg: np.ndarray, prob: np.ndarray | None = None):
    seg_p, prob_p = pred_paths(cfg, method, split, case_id)
    save_mask(seg, ref_img, seg_p)
    if prob is not None:
        save_prob(prob, prob_p)


# ------------------------------------------------------------------- misc ---
def run_cmd(cmd: list[str], logger, env=None, log_file: Path | None = None) -> int:
    """Run a command, streaming its output to the logger (and optionally a file)."""
    logger.info("$ " + " ".join(str(c) for c in cmd))
    fh = open(log_file, "a", encoding="utf-8") if log_file else None
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=env, bufsize=1)
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            logger.info("  " + line)
        if fh:
            fh.write(line + "\n"); fh.flush()
    proc.wait()
    if fh:
        fh.close()
    if proc.returncode != 0:
        raise RuntimeError(f"command failed with exit code {proc.returncode}: {' '.join(map(str, cmd))}")
    return proc.returncode
