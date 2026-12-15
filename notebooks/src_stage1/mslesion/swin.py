"""Swin UNETR helpers shared by training (08) and prediction (09).

What is in here: the model, loading of MONAI's pretrained Swin encoder, the MONAI transforms
(normalisation, patch sampling, augmentation), and sliding-window prediction with optional mirror
test-time augmentation. I kept all of it in one file, so that training and prediction always use exactly
the same model and the same preprocessing.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import torch

from .io import MODALITIES


def build_model(S: dict) -> torch.nn.Module:
    from monai.networks.nets import SwinUNETR
    kw = dict(in_channels=len(MODALITIES), out_channels=2, feature_size=S["feature_size"],
              use_checkpoint=S["use_checkpoint"])
    try:            # MONAI <= 1.4 needs img_size, newer versions removed it
        return SwinUNETR(img_size=tuple(S["roi_size"]), **kw)
    except TypeError:
        return SwinUNETR(**kw)


def load_pretrained_encoder(model, S: dict, cache_dir: Path, log) -> None:
    """Loads MONAI's self-supervised Swin encoder (pre-trained on about 5,000 CT scans, 1 input channel).
    The first layer is expanded from 1 to 3 input channels (weights copied and divided by 3)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cache_dir / "model_swinvit.pt"
    if not ckpt_path.exists():
        log.info(f"downloading pretrained Swin encoder from {S['pretrained_url']}")
        torch.hub.download_url_to_file(S["pretrained_url"], str(ckpt_path))
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # official MONAI file
    sd = ckpt.get("state_dict", ckpt)
    own = model.state_dict()
    loaded, skipped = 0, []
    for k, v in sd.items():
        name = "swinViT." + k.replace("module.", "", 1).replace(".fc1.", ".linear1.").replace(".fc2.", ".linear2.")
        if name not in own:
            skipped.append(k); continue
        if own[name].shape == v.shape:
            own[name] = v; loaded += 1
        elif "patch_embed" in name and v.dim() == own[name].dim() and v.shape[1] == 1:
            own[name] = v.repeat(1, own[name].shape[1], *[1] * (v.dim() - 2)) / own[name].shape[1]
            loaded += 1
        else:
            skipped.append(k)
    model.load_state_dict(own)
    n_enc = sum(1 for k in own if k.startswith("swinViT."))
    log.info(f"pretrained encoder: loaded {loaded}/{n_enc} encoder tensors "
             f"({len(skipped)} checkpoint tensors unused, e.g. SSL heads)")
    if loaded < 0.8 * n_enc:
        log.warning("less than 80% of encoder weights loaded - check MONAI version / checkpoint")


def _binarize(x):
    return (x > 0.5).float()


def base_transforms():
    from monai import transforms as T
    keys = MODALITIES + ["label"]
    return [
        T.LoadImaged(keys=keys, image_only=True),
        T.EnsureChannelFirstd(keys=keys),
        T.ConcatItemsd(keys=MODALITIES, name="image", dim=0),
        T.DeleteItemsd(keys=MODALITIES),
        T.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),  # z-score inside brain
        T.Lambdad(keys="label", func=_binarize),
        T.EnsureTyped(keys=["image", "label"], track_meta=False),
    ]


def train_transforms(S: dict):
    from monai import transforms as T
    roi = S["roi_size"]
    k = ["image", "label"]
    return T.Compose(base_transforms() + [
        T.SpatialPadd(keys=k, spatial_size=roi),
        T.RandCropByPosNegLabeld(keys=k, label_key="label", image_key="image", image_threshold=0,
                                 spatial_size=roi, pos=S["pos"], neg=S["neg"], num_samples=S["num_samples"]),
        T.RandFlipd(keys=k, prob=0.5, spatial_axis=0),
        T.RandFlipd(keys=k, prob=0.5, spatial_axis=1),
        T.RandFlipd(keys=k, prob=0.5, spatial_axis=2),
        T.RandAffined(keys=k, prob=0.2, rotate_range=(0.26, 0.26, 0.26), scale_range=(0.1, 0.1, 0.1),
                      mode=("bilinear", "nearest"), padding_mode="zeros"),
        T.RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        T.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
    ])


def eval_transforms():
    from monai import transforms as T
    return T.Compose(base_transforms())


def case_dicts(index, case_ids):
    r = index.set_index("case_id").loc[list(case_ids)]
    return [dict(case_id=cid, flair=row.flair, t1=row.t1, t2=row.t2, label=row["mask"]) for cid, row in r.iterrows()]


def amp_dtype(S):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(S["amp_dtype"])


@torch.no_grad()
def predict_volume(model, image: torch.Tensor, S: dict, tta: bool = False) -> np.ndarray:
    """image: (1, C, X, Y, Z) on device. Returns lesion probability (X, Y, Z) as float32 numpy."""
    from monai.inferers import sliding_window_inference
    dt = amp_dtype(S)
    flips = [()]
    if tta:
        flips = [c for r in range(4) for c in itertools.combinations((2, 3, 4), r)]
    acc = None
    for dims in flips:
        x = torch.flip(image, dims) if dims else image
        with torch.autocast("cuda", dtype=dt, enabled=dt is not None and image.is_cuda):
            logits = sliding_window_inference(x, S["roi_size"], S["sw_batch_size"], model,
                                              overlap=S["sw_overlap"], mode="gaussian")
        p = torch.softmax(logits.float(), dim=1)
        p = torch.flip(p, dims) if dims else p
        acc = p if acc is None else acc + p
    return (acc / len(flips))[0, 1].cpu().numpy()
