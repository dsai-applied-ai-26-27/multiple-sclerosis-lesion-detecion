"""Logging helpers.

get_logger   -> timestamped messages to the console AND a log file.
EpochLogger  -> one row per epoch to CSV + TensorBoard + a progress.png plot,
                so I can follow training progress live on the server:
                    tail -f <run>/train.log
                    tensorboard --logdir <run>/tensorboard
"""
from __future__ import annotations

import csv
import logging
import math
import sys
from pathlib import Path


def get_logger(name: str, log_file: str | Path | None = None, level=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve() for h in logger.handlers):
            fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


class EpochLogger:
    """Writes epoch metrics to <out_dir>/epoch_metrics.csv, TensorBoard and progress.png.

    On resume, rows with epoch >= start_epoch are dropped so the CSV stays consistent.
    """

    def __init__(self, out_dir: str | Path, logger: logging.Logger | None = None,
                 start_epoch: int = 0, use_tensorboard: bool = True):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.out_dir / "epoch_metrics.csv"
        self.png_path = self.out_dir / "progress.png"
        self.logger = logger
        self.history: list[dict] = []
        if self.csv_path.exists() and start_epoch > 0:
            with open(self.csv_path, newline="") as f:
                for row in csv.DictReader(f):
                    ep = int(float(row["epoch"]))           # older files wrote "12.0"
                    if ep < start_epoch:
                        self.history.append({**{k: _to_float(v) for k, v in row.items()}, "epoch": ep})
        self._tb = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb = SummaryWriter(str(self.out_dir / "tensorboard"))
            except Exception as e:  # tensorboard not installed -> CSV/PNG still work
                if logger:
                    logger.warning(f"TensorBoard disabled ({e})")

    def log(self, epoch: int, **metrics):
        row = {"epoch": epoch, **{k: float(v) for k, v in metrics.items()}}
        self.history.append(row)
        self._write_csv()
        if self._tb is not None:
            for k, v in metrics.items():
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    self._tb.add_scalar(k, float(v), epoch)
            self._tb.flush()
        if self.logger:
            parts = [f"{k}={_fmt(v)}" for k, v in metrics.items()]
            self.logger.info(f"epoch {epoch:4d} | " + " | ".join(parts))
        self._plot()

    def _write_csv(self):
        keys: list[str] = []
        for r in self.history:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(self.csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in self.history:
                w.writerow({k: r.get(k, "") for k in keys})

    def _plot(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return
        ep = [r["epoch"] for r in self.history]
        loss_keys = [k for k in self.history[-1] if "loss" in k]
        metric_keys = [k for k in self.history[-1] if k.startswith("val_") and "loss" not in k]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for k in loss_keys:
            axes[0].plot(ep, [r.get(k, math.nan) for r in self.history], label=k)
        axes[0].set_xlabel("epoch"); axes[0].set_title("loss"); axes[0].legend()
        for k in metric_keys:
            pts = [(r["epoch"], r[k]) for r in self.history if k in r and not math.isnan(r[k])]
            if pts:
                axes[1].plot(*zip(*pts), marker="o", label=k)
        axes[1].set_xlabel("epoch"); axes[1].set_title("validation"); axes[1].set_ylim(0, 1)
        if metric_keys:
            axes[1].legend()
        fig.tight_layout()
        fig.savefig(self.png_path, dpi=100)
        plt.close(fig)

    def close(self):
        if self._tb is not None:
            self._tb.close()


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _fmt(v):
    if isinstance(v, float):
        if abs(v) >= 1000 or (abs(v) < 1e-3 and v != 0):
            return f"{v:.3e}"
        return f"{v:.4f}"
    return str(v)
