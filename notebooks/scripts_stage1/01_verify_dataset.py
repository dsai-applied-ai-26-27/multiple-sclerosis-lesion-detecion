"""01 - Find every scan, check all of them automatically, and write the dataset index and a QC report.

I give every scan a status (rules in notebooks/src_stage1/mslesion/qc.py, thresholds in the config under `qc:`):
  ok          nothing found
  suspicious  I keep it for training, but it is worth a look
  excluded    not usable -> every later script leaves it out of training

Output
  work/index.csv                      all scans + status + reasons + QC measurements (read by every later script)
  work/qc/qc_report.csv               the same QC columns, one row per scan
  work/qc/summary.txt                 short readable list of all excluded / suspicious scans and why
  work/qc/excluded/<case>/            one folder per excluded scan:
  work/qc/suspicious/<case>/            reason.txt, snapshot.png and links to its FLAIR/T1/T2/MASK files
                                        (the original data is never moved or changed)

After looking at the pictures I can override the automatic decision in config.yaml:
  qc.force_exclude: {P015_T1: "T1 clearly shifted"}     -> exclude a suspicious scan
  qc.force_keep:    {P0xx_Tx: "looked fine"}            -> keep a scan the checks flagged
and then run 01 and 02 again. I make these decisions BEFORE training, never based on test results.
Test scans are never excluded (I only report problems there).

I parse the file names robustly: patient "P<n>", timepoint "T<n>" (optional), sequence = last "_" token
(FLAIR/T1/T2/MASK), split = a folder named train/test in the path. Files outside train/test (e.g. RAW) are ignored.
The script exits with code 1 only for problems that make the dataset unusable (e.g. a broken TEST scan, unparsable names).
"""
import _common  # noqa: F401
import os
import re
import shutil
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from mslesion.config import base_parser, load_config
from mslesion.io import MODALITIES, brain_mask, load_nifti, voxel_spacing
from mslesion.lesions import label_lesions
from mslesion.logging_utils import get_logger
from mslesion.qc import assess, snapshot

SEQ_ALIASES = {"FLAIR": "flair", "T1": "t1", "T1W": "t1", "T2": "t2", "T2W": "t2",
               "MASK": "mask", "SEG": "mask", "LABEL": "mask", "LESION": "mask"}


def parse(path: Path, root: Path):
    stem = path.name.replace(".nii.gz", "").replace(".nii", "")
    tokens = stem.split("_")
    seq = SEQ_ALIASES.get(tokens[-1].upper())
    folders = path.relative_to(root).parts[:-1]
    lower = [p.lower() for p in folders]
    split = "train" if any(p in ("train", "training") for p in lower) else \
            "test" if any(p in ("test", "testing") for p in lower) else None
    pm = re.search(r"(?:^|_)P(\d+)(?:_|$)", stem)
    if pm is None:
        pm = next((m for p in reversed(folders) if (m := re.fullmatch(r"P(\d+)", p))), None)
    tp = None
    for t in tokens[:-1]:
        if m := re.fullmatch(r"T(\d+)", t):
            tp = int(m.group(1))
    if tp is None:
        tp = next((int(m.group(1)) for p in folders if (m := re.fullmatch(r"T(\d+)", p))), 1)
    if seq is None or pm is None or split is None:
        return None
    return split, int(pm.group(1)), tp, seq


def check_case(args):
    cid, split, files, lesion_cfg, qc_cfg = args
    data, imgs, structural, info = {}, {}, [], {}
    for k in MODALITIES + ["mask"]:
        arr, img = load_nifti(files[k])
        data[k], imgs[k] = arr, img
    ref = imgs["flair"]
    for k in ["t1", "t2", "mask"]:
        if imgs[k].shape != ref.shape:
            structural.append(f"{k.upper()} shape {imgs[k].shape} differs from FLAIR {ref.shape}")
        elif not np.allclose(imgs[k].affine, ref.affine, atol=1e-3):
            structural.append(f"{k.upper()} position (affine) differs from FLAIR")
    u = np.unique(data["mask"])
    if not np.all(np.isin(u, [0, 1])):
        structural.append(f"mask is not binary (values {u[:6]})")
    mask = data["mask"] > 0.5
    if not mask.any():
        structural.append("lesion mask is empty")
    sp = voxel_spacing(ref)
    vv = float(np.prod(sp))
    info.update(shape="x".join(map(str, ref.shape)), sx=sp[0], sy=sp[1], sz=sp[2], dtype=str(ref.get_data_dtype()))
    if not structural:
        _, _, vols = label_lesions(mask, vv, lesion_cfg["min_size_mm3"], lesion_cfg["connectivity"])
        brain = brain_mask(data["flair"], data["t1"], data["t2"])
        info.update(lesion_vol_ml=mask.sum() * vv / 1000, n_lesions=len(vols),
                    flair_median_brain=float(np.median(data["flair"][brain])) if brain.any() else np.nan,
                    brain_vol_ml=brain.sum() * vv / 1000,
                    lesion_vox_outside_brain=int((mask & ~brain).sum()))
    info.update(assess(data, structural, qc_cfg))
    return cid, info


def write_case_folder(qc_dir: Path, row: pd.Series, log):
    d = qc_dir / row.status / row.case_id
    d.mkdir(parents=True, exist_ok=True)
    lines = [f"case:    {row.case_id}  ({row.split}, patient {row.patient}, timepoint {row.timepoint})",
             f"status:  {row.status.upper()}", "reasons:"]
    lines += [f"  - {r}" for r in row.qc_reasons.split(" | ") if r]
    lines += ["", "measurements:"]
    for k in ("t1_overlap_flair", "t2_overlap_flair", "t1_align_gain", "t2_align_gain",
              "flair_brain_ml", "t1_brain_ml", "t2_brain_ml"):
        if k in row and pd.notna(row[k]):
            lines.append(f"  {k:18s} {row[k]:.4f}")
    lines += ["", "original files (not modified):"] + [f"  {m.upper():5s} {row[m]}" for m in MODALITIES + ["mask"]]
    (d / "reason.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for m in MODALITIES + ["mask"]:
        link = d / f"{m.upper()}.nii.gz"
        try:
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(row[m], link)
        except OSError:
            pass   # no symlinks allowed (e.g. Windows): the paths are listed in reason.txt
    try:
        snapshot({m: row[m] for m in MODALITIES + ["mask"]}, d / "snapshot.png",
                 f"{row.case_id} - {row.status.upper()}: {row.qc_reasons}")
    except Exception as e:  # e.g. broken file that cannot be drawn
        log.warning(f"{row.case_id}: no snapshot ({e})")


def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, Q = cfg["paths"], cfg["qc"]
    log = get_logger("verify", Path(P["logs"]) / "01_verify.log")
    root = Path(P["mslesseg"])
    files = sorted(p for p in root.rglob("*.nii*") if "__MACOSX" not in p.parts and not p.name.startswith("."))
    log.info(f"found {len(files)} NIfTI files under {root}")
    if not files:
        sys.exit("no NIfTI files found - check paths.root / paths.mslesseg in config.yaml")

    cases, unparsed, ignored = defaultdict(dict), [], []
    for f in files:
        lower = [p.lower() for p in f.relative_to(root).parts[:-1]]
        if not any(p in ("train", "training", "test", "testing") for p in lower):
            ignored.append(f)
            continue
        r = parse(f, root)
        if r is None:
            unparsed.append(f)
            continue
        split, pid, tp, seq = r
        cases[(split, pid, tp)][seq] = f
    if ignored:
        log.warning(f"ignored {len(ignored)} files outside train/ and test/ (e.g. {ignored[0].relative_to(root)})")
    if unparsed:
        for f in unparsed[:10]:
            log.error(f"could not parse: {f.relative_to(root)}")
        sys.exit(f"{len(unparsed)} files could not be parsed - adjust parse() to the file naming")

    rows, jobs = [], []
    for (split, pid, tp), d in sorted(cases.items()):
        cid = f"P{pid:03d}_T{tp}"
        base = dict(case_id=cid, patient=f"P{pid:03d}", timepoint=tp, split=split,
                    **{m: str(d.get(m, "")) for m in MODALITIES + ["mask"]})
        missing = [k.upper() for k in MODALITIES + ["mask"] if k not in d]
        if missing:
            rows.append(dict(base, status="excluded", qc_reasons=f"missing files: {missing}"))
        else:
            rows.append(base)
            jobs.append((cid, split, {k: d[k] for k in MODALITIES + ["mask"]}, cfg["lesion"], Q))

    results = {}
    with Pool(cfg["num_workers"]) as pool:
        for i, (cid, info) in enumerate(pool.imap_unordered(check_case, jobs), 1):
            results[cid] = info
            if i % 10 == 0 or i == len(jobs):
                log.info(f"inspected {i}/{len(jobs)} scans")
    df = pd.DataFrame([dict(r, **results.get(r["case_id"], {})) for r in rows])
    df["qc_reasons"] = df.qc_reasons.fillna("")

    # manual decisions: review list (-> suspicious), then overrides after looking at the pictures
    for cid, why in (Q.get("manual_review") or {}).items():
        m = df.case_id == cid
        if not m.any():
            log.warning(f"manual_review: {cid} not in dataset"); continue
        if df.loc[m, "status"].item() == "ok":
            df.loc[m, "status"] = "suspicious"
        prev = df.loc[m, "qc_reasons"].item()
        df.loc[m, "qc_reasons"] = (prev + " | " if prev else "") + why
    for cid, why in (Q.get("force_exclude") or {}).items():
        m = df.case_id == cid
        if not m.any():
            log.warning(f"force_exclude: {cid} not in dataset"); continue
        df.loc[m, "status"] = "excluded"
        df.loc[m, "qc_reasons"] = (df.loc[m, "qc_reasons"] + " | " if df.loc[m, "qc_reasons"].item() else "") + f"manual: {why}"
    for cid, why in (Q.get("force_keep") or {}).items():
        m = df.case_id == cid
        if not m.any():
            log.warning(f"force_keep: {cid} not in dataset"); continue
        df.loc[m, "status"] = "ok"
        df.loc[m, "qc_reasons"] = f"manually kept ({why}); automatic findings: {df.loc[m, 'qc_reasons'].item()}"

    fatal = []
    test_bad = df[(df.split == "test") & (df.status == "excluded")]
    for r in test_bad.itertuples():
        if "missing files" in r.qc_reasons or "shape" in r.qc_reasons:
            fatal.append(f"TEST scan {r.case_id} is unusable: {r.qc_reasons}")
        else:
            log.warning(f"TEST scan {r.case_id} has problems ({r.qc_reasons}) - test scans are never excluded")
    df.loc[(df.split == "test") & (df.status == "excluded"), "status"] = "suspicious"
    df["excluded"] = df.status == "excluded"

    df = df.sort_values(["split", "patient", "timepoint"])
    Path(P["index_csv"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(P["index_csv"], index=False)

    # QC folders (rebuilt from scratch every run so they always match the current decision)
    qc_dir = Path(P["work"]) / "qc"
    for sub in ("excluded", "suspicious"):
        shutil.rmtree(qc_dir / sub, ignore_errors=True)
        (qc_dir / sub).mkdir(parents=True, exist_ok=True)
    qc_cols = ["case_id", "split", "status", "qc_reasons"] + [c for c in df.columns if any(
        s in c for s in ("overlap", "align_gain", "_nmi", "brain_ml"))]
    df[qc_cols].to_csv(qc_dir / "qc_report.csv", index=False)
    bad = df[df.status != "ok"]
    summary = [f"QC summary: {len(df)} scans | ok {int((df.status == 'ok').sum())} | "
               f"suspicious {int((df.status == 'suspicious').sum())} | excluded {int(df.excluded.sum())}", ""]
    for status in ("excluded", "suspicious"):
        part = bad[bad.status == status]
        summary.append(f"{status.upper()} ({len(part)}):")
        summary += [f"  {r.case_id} ({r.split}): {r.qc_reasons}" for r in part.itertuples()] or ["  none"]
        summary.append("")
    (qc_dir / "summary.txt").write_text("\n".join(summary), encoding="utf-8")
    log.info("making QC folders and pictures ...")
    for _, r in bad.iterrows():
        write_case_folder(qc_dir, r, log)

    log.info("=" * 70)
    ok = df[~df.excluded & df.lesion_vol_ml.notna()]
    for split, g in df.groupby("split"):
        log.info(f"{split:5s}: {g.patient.nunique()} patients, {len(g)} scans "
                 f"({int(g.excluded.sum())} excluded), timepoints per patient "
                 f"{g.groupby('patient').size().min()}-{g.groupby('patient').size().max()}")
    log.info(f"shapes: {sorted(df['shape'].dropna().unique())}")
    log.info(f"lesion volume mL: median {ok.lesion_vol_ml.median():.2f}, range "
             f"{ok.lesion_vol_ml.min():.2f}-{ok.lesion_vol_ml.max():.2f}")
    fm = ok.flair_median_brain
    log.info(f"median brain FLAIR intensity: {fm.min():.0f} - {fm.max():.0f} ({fm.max() / fm.min():.1f}x) "
             f"-> per-volume normalisation needed")
    for line in summary:
        if line:
            log.info(line)
    log.info(f"index -> {P['index_csv']} | QC report, pictures and reasons -> {qc_dir}")
    if fatal:
        for f in fatal:
            log.error(f)
        sys.exit(1)
    log.info("Next: look at work/qc/ (excluded + suspicious), then python scripts/02_make_splits.py")


if __name__ == "__main__":
    main()
