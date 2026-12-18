"""05a - Benchmark: LST-AI (Wiltgen et al. 2024; pretrained, no training). Runs on the 22 test scans.

LST-AI uses T1 + FLAIR. It was trained on 491 scans from one hospital in Munich, so it has never seen
MSLesSeg (fair comparison). Our scans are already skull-stripped -> flag --stripped.

I installed it ONCE in its own environment, because it needs a different PyTorch than nnU-Net
(run in the project folder):
    python -m venv .venv_lst
    .venv_lst/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126
    .venv_lst/bin/pip install --pre lst-ai
.venv_lst does not need to be activated: this script calls .venv_lst/bin/lst directly (config lst_ai.command).
The script itself runs from the normal environment (.venv).

    python notebooks/scripts_stage1/baselines/05a_run_lst_ai.py --cases P054_T1     # first try one scan
    python notebooks/scripts_stage1/baselines/05a_run_lst_ai.py                     # all 22 test scans

The binary mask (space-flair_seg-lst.nii.gz) is in FLAIR space = our grid; if the grid differs for any
reason, it is resampled back with nearest neighbour. Inference time per scan is saved (cost table).
Output: predictions/lst_ai/test/<case>.nii.gz  + results/cost_lst_ai.csv
"""
import _common  # noqa: F401
import shutil
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from mslesion.config import base_parser, expand, load_config
from mslesion.io import pred_paths, read_index, run_cmd, save_prediction
from mslesion.logging_utils import get_logger


def find_seg(out_dir: Path) -> Path:
    exact = out_dir / "space-flair_seg-lst.nii.gz"
    if exact.exists():
        return exact
    cands = [p for p in out_dir.rglob("*.nii*") if "seg" in p.name.lower() and "annotated" not in p.name.lower()
             and "prob" not in p.name.lower() and "mni" not in p.name.lower()]
    if not cands:
        raise FileNotFoundError(f"no segmentation found in {out_dir}: {[p.name for p in out_dir.rglob('*')]}")
    return sorted(cands, key=lambda p: len(p.name))[0]


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--cases", nargs="*", help="only these case ids (for a first test)")
    ap.add_argument("--redo", action="store_true", help="recompute scans that already have a prediction")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, L = cfg["paths"], cfg["lst_ai"]
    log = get_logger("lst_ai", Path(P["logs"]) / "05a_lst_ai.log")
    cmd0 = expand(L["command"])
    if shutil.which(cmd0) is None and not Path(cmd0).exists():
        raise SystemExit(f"LST-AI not found at {cmd0}. Install it first (see the top of this script).")
    test = read_index(cfg).query("split == 'test'")
    if args.cases:
        test = test[test.case_id.isin(args.cases)]

    costs = []
    for i, r in enumerate(test.itertuples(), 1):
        if not args.redo and pred_paths(cfg, "lst_ai", "test", r.case_id)[0].exists():
            log.info(f"[{i}/{len(test)}] {r.case_id}: already done (use --redo to recompute)")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            out, work = Path(tmp) / "out", Path(tmp) / "work"
            out.mkdir(); work.mkdir()
            cmd = [cmd0, "--t1", r.t1, "--flair", r.flair, "--output", str(out), "--temp", str(work),
                   "--device", str(L["device"]), "--threads", str(L.get("threads", 8)), *L["extra_args"]]
            t0 = time.time()
            run_cmd(cmd, log, log_file=Path(P["logs"]) / "05a_lst_ai_console.log")
            dt = time.time() - t0
            seg_img = nib.load(str(find_seg(out)))
            ref = nib.load(r.flair)
            if seg_img.shape != ref.shape or not np.allclose(seg_img.affine, ref.affine, atol=1e-3):
                from nibabel.processing import resample_from_to
                log.warning(f"{r.case_id}: LST-AI output grid differs, resampling (nearest) to FLAIR grid")
                seg_img = resample_from_to(seg_img, ref, order=0)
            seg = np.asarray(seg_img.dataobj) > 0.5
            save_prediction(cfg, "lst_ai", "test", r.case_id, ref, seg)
            costs.append({"case_id": r.case_id, "seconds": dt})
            log.info(f"[{i}/{len(test)}] {r.case_id}: {int(seg.sum())} lesion voxels, {dt:.0f}s")
    if costs:
        Path(P["results"]).mkdir(parents=True, exist_ok=True)
        cost_file = Path(P["results"]) / "cost_lst_ai.csv"
        old = pd.read_csv(cost_file) if cost_file.exists() else pd.DataFrame()
        new = pd.concat([old, pd.DataFrame(costs)]).drop_duplicates("case_id", keep="last")
        new.to_csv(cost_file, index=False)
    log.info("done -> predictions/lst_ai/test")


if __name__ == "__main__":
    main()
