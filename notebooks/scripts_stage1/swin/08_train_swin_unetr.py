"""08 - Train Swin UNETR (transformer encoder + CNN decoder, from MONAI) on the SAME patient-grouped folds.

Swin UNETR is the second stage-1 model, next to nnU-Net. What the script does for each fold:
  * the encoder starts from MONAI's self-supervised pretrained Swin weights (transfer learning)
  * input: FLAIR + T1 + T2, z-scored inside the brain; random 96^3 patches, 2 of 3 centred on a lesion
  * loss: Dice + cross-entropy (the same family as nnU-Net)
  * every epoch: training loss, learning rate, time and GPU memory are logged
  * every `val_every` epochs: sliding-window validation on the WHOLE held-out scans
    -> val_dice and val_lesion_f1, with the same lesion rules as the final evaluation
  * best.pt = best validation score (config swin.select_metric), kept only for reference;
    last.pt = the latest epoch, used for resuming and for the predictions in 09

Logs for each fold in <swin_runs>/fold_<k>/ :
    train.log, epoch_metrics.csv, progress.png, tensorboard/

I ran it in the background on the JupyterHub server (I ran up to 3 folds at once, each in its own process):
    nohup python notebooks/scripts_stage1/swin/08_train_swin_unetr.py --folds 0 > swin_fold0.out 2>&1 &
After a server restart, a fold continues from its last epoch with:
    nohup python notebooks/scripts_stage1/swin/08_train_swin_unetr.py --folds 0 --resume > swin_fold0.out 2>&1 &
Quick test before the real run (2 epochs, 4 scans, validation at the end):
    python notebooks/scripts_stage1/swin/08_train_swin_unetr.py --folds 0 --debug
"""
import _common  # noqa: F401
import math
import time
from pathlib import Path

import numpy as np
import torch

from mslesion.config import base_parser, load_config
from mslesion.io import read_index, read_splits
from mslesion.lesions import label_lesions, quick_lesion_f1
from mslesion.logging_utils import EpochLogger, get_logger
from mslesion.metrics import dice
from mslesion.swin import (amp_dtype, build_model, case_dicts, eval_transforms, load_pretrained_encoder,
                           predict_volume, train_transforms)


def set_seed(seed):
    import random
    from monai.utils import set_determinism
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    set_determinism(seed=seed)


def lr_lambda(S):
    w, n = S["warmup_epochs"], S["num_epochs"]
    def f(epoch):
        if epoch < w:
            return (epoch + 1) / w
        return 0.5 * (1 + math.cos(math.pi * (epoch - w) / max(n - w, 1)))
    return f


def validate(model, loader, S, lesion_cfg, device):
    model.eval()
    dices, f1s = [], []
    for batch in loader:
        img = batch["image"].to(device)
        gt = batch["label"][0, 0].numpy() > 0.5
        prob = predict_volume(model, img, S, tta=False)
        pred = prob >= 0.5
        dices.append(dice(gt, pred))
        g_lab, g_cnt, _ = label_lesions(gt, 1.0, lesion_cfg["min_size_mm3"], lesion_cfg["connectivity"])
        f1s.append(quick_lesion_f1(g_lab, g_cnt, pred, 1.0, lesion_cfg))  # MSLesSeg voxels are 1 mm^3
    model.train()
    return float(np.mean(dices)), float(np.mean(f1s))


def train_fold(fold, cfg, args):
    from monai.data import CacheDataset, DataLoader
    from monai.losses import DiceCELoss

    S = dict(cfg["swin"])
    if args.epochs:
        S["num_epochs"] = args.epochs
    run_dir = Path(cfg["paths"]["swin_runs"]) / f"fold_{fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"swin_f{fold}", run_dir / "train.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"] + fold)

    idx, splits = read_index(cfg), read_splits(cfg)
    f = splits["folds"][fold]
    tr_ids, va_ids = f["train_cases"], f["val_cases"]
    if args.debug:
        tr_ids, va_ids = tr_ids[:4], va_ids[:2]
        S.update(num_epochs=2, val_every=1, warmup_epochs=1)
    log.info(f"fold {fold}: {len(tr_ids)} train scans, {len(va_ids)} val scans, device {device}")
    if idx.set_index("case_id").loc[tr_ids + va_ids, ["sx", "sy", "sz"]].prod(axis=1).sub(1).abs().max() > 1e-3:
        log.warning("voxels are not 1 mm^3 - validation lesion F1 assumes 1 mm^3")

    nw = cfg["num_workers"]
    tr_ds = CacheDataset(case_dicts(idx, tr_ids), train_transforms(S), cache_rate=S["cache_rate"], num_workers=nw)
    va_ds = CacheDataset(case_dicts(idx, va_ids), eval_transforms(), cache_rate=S["cache_rate"], num_workers=nw)
    lw = int(S.get("loader_workers", nw))
    tr_dl = DataLoader(tr_ds, batch_size=S["batch_size"], shuffle=True, num_workers=lw, pin_memory=True,
                       persistent_workers=lw > 0)
    va_dl = DataLoader(va_ds, batch_size=1, num_workers=0)

    model = build_model(S).to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False, batch=True)
    opt = torch.optim.AdamW(model.parameters(), lr=S["lr"], weight_decay=S["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(S))
    dt = amp_dtype(S)
    use_amp = dt is not None and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dt == torch.float16)
    except (AttributeError, TypeError):  # older PyTorch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp and dt == torch.float16)

    start, best, best_epoch = 0, -1.0, -1
    last_ckpt = run_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        start, best, best_epoch = ck["epoch"] + 1, ck["best"], ck["best_epoch"]
        log.info(f"resumed from epoch {ck['epoch']} (best {S['select_metric']}={best:.4f} @ {best_epoch})")
        if start >= S["num_epochs"]:
            log.info("fold already finished"); return
    elif S["use_pretrained"]:
        load_pretrained_encoder(model, S, Path(cfg["paths"]["pretrained"]), log)

    elog = EpochLogger(run_dir, log, start_epoch=start)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(f"Swin UNETR {n_params:.1f}M params | roi {S['roi_size']} | batch {S['batch_size']}x{S['num_samples']} "
             f"patches | {S['num_epochs']} epochs | amp {S['amp_dtype']}")

    for epoch in range(start, S["num_epochs"]):
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        losses = []
        for batch in tr_dl:
            x, y = batch["image"].to(device, non_blocking=True), batch["label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dt or torch.bfloat16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), S["grad_clip"])
            scaler.step(opt); scaler.update()
            losses.append(loss.item())
        lr = opt.param_groups[0]["lr"]
        sched.step()

        metrics = dict(train_loss=float(np.mean(losses)), lr=lr)
        is_val = (epoch + 1) % S["val_every"] == 0 or epoch + 1 == S["num_epochs"]
        if is_val:
            tv = time.time()
            vd, vf = validate(model, va_dl, S, cfg["lesion"], device)
            metrics.update(val_dice=vd, val_lesion_f1=vf, val_time_s=time.time() - tv)
            score = vf if S["select_metric"] == "lesion_f1" else vd
            if score > best:
                best, best_epoch = score, epoch
                torch.save({"model": model.state_dict(), "epoch": epoch, "score": score, "swin_cfg": S}, run_dir / "best.pt")
                log.info(f"  new best {S['select_metric']} = {score:.4f} -> best.pt")
        metrics.update(epoch_time_s=time.time() - t0,
                       gpu_max_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0)
        elog.log(epoch, **metrics)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch},
                   last_ckpt)
    elog.close()
    log.info(f"fold {fold} done. best {S['select_metric']} = {best:.4f} at epoch {best_epoch}")


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--folds", nargs="+", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--debug", action="store_true", help="2 epochs on 4 scans, to test the setup")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for fold in args.folds:
        train_fold(fold, cfg, args)


if __name__ == "__main__":
    main()
