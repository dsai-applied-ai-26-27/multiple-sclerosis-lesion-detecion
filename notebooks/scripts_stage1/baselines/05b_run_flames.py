"""05b - Benchmark: FLAMeS (La Rosa et al. 2025; pretrained nnU-Net on FLAIR only, no training). Test scans only.

FLAMeS is distributed as nnU-Net weights on Hugging Face (repo FrancescoLR/FLAMeS-model, file
Dataset004_WML.zip), so it runs with the nnU-Net we install anyway (no Docker). Settings are the same as in
the authors' own web app: dataset 004, configuration 3d_fullres, trainer nnUNetTrainer_8000epochs.

    python notebooks/scripts_stage1/baselines/05b_run_flames.py --download     # first time: download + unzip weights (~ a few hundred MB)
    python notebooks/scripts_stage1/baselines/05b_run_flames.py                # later runs

Leakage check: the FLAMeS paper (medRxiv 10.1101/2025.05.19.25327707) evaluates on MSLesSeg (n=51) as an
EXTERNAL dataset (with MSSEG-2 and a clinical cohort), so MSLesSeg was not used for training -> fair benchmark.
I compared our FLAMeS result with the MSLesSeg score published there as a check of the setup (see 05c).

Input: our FLAIR (already skull-stripped, 1 mm). The authors recommend SynthStrip skull-stripping; MSLesSeg
was stripped with a different tool, which is a small, reportable difference.
Output: predictions/flames/test/<case>.nii.gz  + results/cost_flames.csv
"""
import _common  # noqa: F401
import os
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from mslesion.config import base_parser, expand, load_config
from mslesion.io import read_index, save_prediction
from mslesion.logging_utils import get_logger


def download(F, results_dir: Path, log):
    from huggingface_hub import hf_hub_download
    results_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"downloading {F['hf_file']} from Hugging Face repo {F['hf_repo']} ...")
    z = hf_hub_download(repo_id=F["hf_repo"], filename=F["hf_file"], cache_dir=str(results_dir / ".hf_cache"))
    root = results_dir.resolve()
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            if not str((results_dir / m.filename).resolve()).startswith(str(root)):
                raise RuntimeError(f"unsafe path in zip: {m.filename}")
        zf.extractall(results_dir)
    log.info(f"unzipped into {results_dir}")


def find_model_dir(results_dir: Path, F) -> Path:
    name = f"{F['trainer']}__{F['plans']}__{F['configuration']}"
    hits = [p for p in results_dir.rglob(name) if p.is_dir()]
    if not hits:
        found = [str(p.relative_to(results_dir)) for p in results_dir.rglob("*__*__*") if p.is_dir()]
        raise SystemExit(f"model folder '{name}' not found under {results_dir}. Found: {found}. "
                         f"Adjust flames.trainer / plans / configuration in config.yaml.")
    return hits[0]


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--download", action="store_true", help="download and unzip the FLAMeS weights first")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, F = cfg["paths"], cfg["flames"]
    log = get_logger("flames", Path(P["logs"]) / "05b_flames.log")
    results_dir = Path(expand(F["results_dir"]))
    if args.download:
        download(F, results_dir, log)

    model_dir = find_model_dir(results_dir, F)
    nnunet_results = model_dir.parent.parent          # <nnUNet_results>/Dataset004_WML/<trainer__plans__config>
    folds = F["folds"] or sorted(p.name.replace("fold_", "") for p in model_dir.glob("fold_*")
                                  if (p / "checkpoint_final.pth").exists())
    if not folds:
        raise SystemExit(f"no fold_*/checkpoint_final.pth in {model_dir}")
    log.info(f"FLAMeS model: {model_dir} | folds {folds}")
    log.info("MSLesSeg was an external test set in the FLAMeS paper (not training data) -> fair comparison.")
    test = read_index(cfg).query("split == 'test'")
    ref = test.set_index("case_id")

    # one scan after another in this process (no helper processes -> no shared memory needed)
    os.environ.setdefault("nnUNet_results", str(nnunet_results))
    os.environ.setdefault("nnUNet_raw", str(results_dir))
    os.environ.setdefault("nnUNet_preprocessed", str(results_dir))
    from mslesion.nnunet_utils import sequential_predict
    costs = []

    def store(cid, seg, prob, dt):
        save_prediction(cfg, "flames", "test", cid, nib.load(ref.loc[cid, "flair"]), seg)
        costs.append({"case_id": cid, "seconds": dt})

    sequential_predict(model_dir, folds, [(r.case_id, [r.flair]) for r in test.itertuples()], store, log)
    Path(P["results"]).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(costs).to_csv(Path(P["results"]) / "cost_flames.csv", index=False)
    log.info(f"done -> predictions/flames/test ({np.mean([c['seconds'] for c in costs]):.0f}s per scan on average)")


if __name__ == "__main__":
    main()
