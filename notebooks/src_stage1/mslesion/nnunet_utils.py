"""nnU-Net helpers: environment variables from config.yaml, and a prediction loop without helper processes.

Why I wrote my own prediction loop: `nnUNetv2_predict` passes scans between helper processes through
shared memory (/dev/shm). On our JupyterHub server /dev/shm is tiny, so it crashed with
"unable to allocate shared memory ... No space left on device". sequential_predict() does the same
prediction (same model, same 5-fold ensemble, same mirror test-time augmentation, same pre- and
post-processing), one scan after another in a single process, so no shared memory is needed.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np


def nnunet_env(cfg, epochs=None) -> dict:
    P = cfg["paths"]
    env = dict(os.environ,
               nnUNet_raw=str(P["nnunet_raw"]),
               nnUNet_preprocessed=str(P["nnunet_preprocessed"]),
               nnUNet_results=str(P["nnunet_results"]))
    if epochs is not None:
        env["NNUNET_NUM_EPOCHS"] = str(epochs)
    N = cfg.get("nnunet") or {}
    n_da = N.get("num_proc_da")
    if n_da is not None:                      # number of data-augmentation helper processes in training
        env["nnUNet_n_proc_DA"] = str(n_da)
    if not N.get("final_validation", True):   # read by nnUNetTrainerLogged
        env["NNUNET_SKIP_FINAL_VAL"] = "1"
    return env


def set_nnunet_env(cfg):
    """nnU-Net reads these at import time, so set them before importing nnunetv2 in this process."""
    os.environ.update({k: v for k, v in nnunet_env(cfg).items() if k.startswith("nnUNet")})


def sitk_to_nib(arr_zyx: np.ndarray) -> np.ndarray:
    """nnU-Net (SimpleITK reader) gives arrays as (z, y, x); nibabel uses (x, y, z) for the same file."""
    return np.ascontiguousarray(arr_zyx.transpose(2, 1, 0))


def sequential_predict(model_dir, folds, cases, on_result, log, checkpoint="checkpoint_final.pth",
                       tta=True, device="cuda"):
    """model_dir: <nnUNet_results>/DatasetXXX/<trainer>__<plans>__<config>
    folds:     e.g. [0, 1, 2, 3, 4] (probabilities are averaged over them)
    cases:     list of (case_id, [channel_0_file, channel_1_file, ...])
    on_result: function(case_id, seg_xyz: bool array, prob_xyz: float array of the lesion class, seconds)
    """
    import torch
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=tta,
                                perform_everything_on_device=True, device=torch.device(device),
                                verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(model_dir), use_folds=tuple(folds), checkpoint_name=checkpoint)
    io = SimpleITKIO()
    for i, (cid, files) in enumerate(cases, 1):
        t0 = time.time()
        img, props = io.read_images([str(f) for f in files])
        seg, probs = predictor.predict_single_npy_array(img, props, None, None, True)
        prob = sitk_to_nib(np.asarray(probs[1], dtype=np.float32))
        seg = sitk_to_nib(np.asarray(seg) > 0)
        dt = time.time() - t0
        on_result(cid, seg, prob, dt)
        log.info(f"  [{i}/{len(cases)}] {cid}: {int(seg.sum())} lesion voxels, {dt:.0f}s")
        del img, probs
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
