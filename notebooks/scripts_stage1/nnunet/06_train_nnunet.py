"""06 - Train nnU-Net (ResEnc M preset), 5 folds, with per-epoch logging.

What the script does (each step can be skipped or resumed):
  1. installs my trainer class (nnUNetTrainerLogged) into the nnunetv2 package
  2. runs nnUNetv2_plan_and_preprocess with the ResEnc M planner     (skip with --skip-preprocess)
  3. copies MY patient-grouped splits_final.json into nnUNet_preprocessed, so that no patient
     ends up in both training and validation
  4. trains the requested folds one after another

I ran it in the background on the JupyterHub server, so it keeps going when the browser is closed:
    nohup python notebooks/scripts_stage1/nnunet/06_train_nnunet.py > nnunet_train.out 2>&1 &
Progress can be followed with:
    tail -f <nnUNet_results>/Dataset501_MSLesSeg/nnUNetTrainerLogged__*/fold_0/epoch_metrics.csv
    tensorboard --logdir <nnUNet_results>/Dataset501_MSLesSeg
After a server restart, training is resumed with:
    nohup python notebooks/scripts_stage1/nnunet/06_train_nnunet.py --skip-preprocess --resume > nnunet_train.out 2>&1 &

Quick test before the real run (2 epochs, fold 0):
    python notebooks/scripts_stage1/nnunet/06_train_nnunet.py --folds 0 --epochs 2
"""
import _common  # noqa: F401
import json
import os
import shutil
from pathlib import Path

from mslesion.config import PROJECT_ROOT, base_parser, load_config
from mslesion.io import run_cmd
from mslesion.logging_utils import get_logger
from mslesion.nnunet_utils import nnunet_env


def install_trainer(log):
    import nnunetv2
    src = PROJECT_ROOT / "notebooks" / "src_stage1" / "nnunet" / "nnUNetTrainerLogged.py"
    dst = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer" / "nnUNetTrainerLogged.py"
    if not dst.exists() or dst.read_text() != src.read_text():
        shutil.copyfile(src, dst)
        log.info(f"installed trainer -> {dst}")
    else:
        log.info("trainer already installed")


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--folds", nargs="*", type=int, default=None, help="default: config nnunet.folds")
    ap.add_argument("--epochs", type=int, default=None, help="default: config nnunet.num_epochs")
    ap.add_argument("--skip-preprocess", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from the latest checkpoint (--c)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, N = cfg["paths"], cfg["nnunet"]
    log = get_logger("nnunet_train", Path(P["logs"]) / "06_train_nnunet.log")
    folds = args.folds if args.folds is not None else N["folds"]
    epochs = args.epochs or N["num_epochs"]
    env = nnunet_env(cfg, epochs)
    dsid = str(N["dataset_id"])
    ds_name = f"Dataset{N['dataset_id']:03d}_{N['dataset_name']}"
    for k in ("nnunet_preprocessed", "nnunet_results"):
        Path(P[k]).mkdir(parents=True, exist_ok=True)

    install_trainer(log)

    if not args.skip_preprocess:
        run_cmd(["nnUNetv2_plan_and_preprocess", "-d", dsid, "-pl", N["planner"], "-c", N["configuration"],
                 "-np", str(N["num_processes_preprocessing"]), "--verify_dataset_integrity"],
                log, env=env, log_file=Path(P["logs"]) / "06_preprocess_console.log")

    src_split = Path(P["nnunet_raw"]) / ds_name / "splits_final.json"
    dst_split = Path(P["nnunet_preprocessed"]) / ds_name / "splits_final.json"
    shutil.copyfile(src_split, dst_split)
    with open(dst_split) as f:
        n = len(json.load(f))
    log.info(f"using my patient-grouped splits ({n} folds) -> {dst_split}")

    fold_root = Path(P["nnunet_results"]) / ds_name / f"{N['trainer']}__{N['plans']}__{N['configuration']}"
    for fold in folds:
        log.info(f"===== training fold {fold} ({epochs} epochs, {N['plans']}) =====")
        cmd = ["nnUNetv2_train", dsid, N["configuration"], str(fold), "-tr", N["trainer"], "-p", N["plans"]]
        if args.resume:
            cmd.append("--c")
        else:
            # Fresh start: remove the final checkpoint of an EARLIER run (e.g. the 2-epoch test). nnU-Net does not
            # delete it, and a later --resume would load it first (instead of checkpoint_latest.pth).
            old = fold_root / f"fold_{fold}" / "checkpoint_final.pth"
            if old.exists():
                old.rename(old.with_name("checkpoint_final_OLD_RUN.pth"))
                log.warning(f"fresh start: old {old.name} renamed to checkpoint_final_OLD_RUN.pth")
        run_cmd(cmd, log, env=env, log_file=Path(P["logs"]) / f"06_train_fold{fold}_console.log")
        log.info(f"fold {fold} finished")
    log.info("all requested folds done. Next: python notebooks/scripts_stage1/nnunet/07_predict_nnunet.py")


if __name__ == "__main__":
    main()
