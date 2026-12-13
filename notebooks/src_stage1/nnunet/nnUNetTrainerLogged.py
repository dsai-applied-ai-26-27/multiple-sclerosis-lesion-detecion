"""nnUNetTrainerLogged = the standard nnU-Net v2 trainer + extra per-epoch logging.

Training itself is UNCHANGED (same loss, augmentation and schedule). What I added:
  * the number of epochs can be set with the env var NNUNET_NUM_EPOCHS (default 1000)
  * after every epoch one row is appended to <fold_dir>/epoch_metrics.csv:
        epoch, train_loss, val_loss, pseudo_dice, ema_pseudo_dice, lr, epoch_time_s, gpu_max_mem_gb
  * the same values are written to TensorBoard: <fold_dir>/tensorboard
  * nnU-Net's final validation is skipped when NNUNET_SKIP_FINAL_VAL=1 (it crashed on the server's
    small shared memory; 07_predict_nnunet.py does that job instead)
nnU-Net's own training_log_*.txt and progress.png are still written as usual.

notebooks/scripts_stage1/nnunet/06_train_nnunet.py copies this file into the installed nnunetv2
package (nnunetv2/training/nnUNetTrainer/), so nnU-Net can find it by name with -tr nnUNetTrainerLogged.
"""
import csv
import math
import os

import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerLogged(nnUNetTrainer):
    # No __init__ override: nnU-Net reads the exact argument names of __init__ (for checkpoints), so a
    # subclass with a different signature crashes (KeyError: 'args'). Epochs are set in initialize() instead,
    # which runs before the learning-rate schedule is built (also when resuming with --c).
    _tb = None

    def initialize(self):
        self.num_epochs = int(os.environ.get("NNUNET_NUM_EPOCHS", self.num_epochs))
        super().initialize()

    def on_train_start(self):
        super().on_train_start()
        if self.local_rank == 0:
            # keep only rows of epochs BEFORE the one we start at: a fresh start clears the file (e.g. after the
            # 2-epoch test); a resume drops rows logged after the last checkpoint (they are trained again)
            csv_path = os.path.join(self.output_folder, "epoch_metrics.csv")
            if os.path.exists(csv_path):
                try:
                    with open(csv_path, newline="") as f:
                        rows = list(csv.DictReader(f))
                    keep = [r for r in rows if int(float(r["epoch"])) < self.current_epoch]
                    if keep:
                        with open(csv_path, "w", newline="") as f:
                            w = csv.DictWriter(f, fieldnames=list(rows[0]))
                            w.writeheader(); w.writerows(keep)
                    else:
                        os.remove(csv_path)
                except Exception as e:
                    self.print_to_log_file(f"nnUNetTrainerLogged: could not tidy epoch_metrics.csv ({e!r})")
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb = SummaryWriter(os.path.join(self.output_folder, "tensorboard"))
            except Exception as e:
                self.print_to_log_file(f"TensorBoard disabled: {e}")
            self.print_to_log_file(f"nnUNetTrainerLogged: num_epochs = {self.num_epochs}")

    def _history(self) -> dict:
        """nnU-Net's per-epoch value lists. Older versions: self.logger.my_fantastic_logging.
        Newer versions wrap it in a MetaLogger (e.g. .local_logger.my_fantastic_logging)."""
        lg = self.logger
        if hasattr(lg, "my_fantastic_logging"):
            return lg.my_fantastic_logging
        for sub in ("local_logger", "logger", "nnunet_logger"):
            s = getattr(lg, sub, None)
            if s is not None and hasattr(s, "my_fantastic_logging"):
                return s.my_fantastic_logging
        for v in vars(lg).values():                     # any other wrapped logger
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                if hasattr(x, "my_fantastic_logging"):
                    return x.my_fantastic_logging
        return {}

    def on_epoch_end(self):
        epoch = self.current_epoch
        super().on_epoch_end()  # nnU-Net logging, checkpointing, epoch counter
        if self.local_rank != 0:
            return
        try:                    # my extra logging must NEVER stop a multi-day training run
            self._write_epoch_row(epoch)
        except Exception as e:
            self.print_to_log_file(f"nnUNetTrainerLogged: epoch_metrics.csv not written this epoch ({e!r})")

    def _write_epoch_row(self, epoch):
        log = self._history()

        def last(key):
            v = log.get(key, [])
            return float(v[epoch]) if len(v) > epoch else math.nan

        row = {
            "epoch": epoch,
            "train_loss": last("train_losses"),
            "val_loss": last("val_losses"),
            "pseudo_dice": last("mean_fg_dice"),
            "ema_pseudo_dice": last("ema_fg_dice"),
            "lr": last("lrs"),
            "epoch_time_s": last("epoch_end_timestamps") - last("epoch_start_timestamps"),
            "gpu_max_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
        }
        path = os.path.join(self.output_folder, "epoch_metrics.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        if self._tb is not None:
            for k, v in row.items():
                if k != "epoch" and not math.isnan(v):
                    self._tb.add_scalar(k, v, epoch)
            self._tb.flush()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def perform_actual_validation(self, *args, **kwargs):
        # nnU-Net's end-of-training validation uses helper processes + shared memory (/dev/shm).
        # Skipped when config nnunet.final_validation is false: 07 + 11 do the same job without shared memory.
        if os.environ.get("NNUNET_SKIP_FINAL_VAL") == "1":
            self.print_to_log_file("final validation skipped (config nnunet.final_validation: false); "
                                   "07_predict_nnunet.py makes the out-of-fold predictions instead")
            return
        return super().perform_actual_validation(*args, **kwargs)

    def on_train_end(self):
        super().on_train_end()
        if self._tb is not None:
            self._tb.close()
