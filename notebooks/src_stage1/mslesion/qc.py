"""Automatic scan quality checks (used by 01_verify_dataset.py) and QC pictures (01, 01b).

I give each scan a status:
  ok          nothing found
  suspicious  kept for training, but worth a look (picture + reason in work/qc/suspicious/)
  excluded    not usable -> left out of training (picture + reason in work/qc/excluded/)

Checks
  1. structure : all 4 files present, same shape/affine, mask binary and not empty       -> excluded if broken
  2. coverage  : overlap (Dice) of T1's / T2's non-zero region with FLAIR's
                 < degenerate_below  -> sequence (almost) empty                          -> excluded
                 < review_below      -> skull left in / partial / misplaced sequence     -> suspicious
  3. alignment : normalised mutual information (NMI) between FLAIR and T1 / T2 in the brain,
                 compared with the same image shifted by +-shift voxels. A well aligned pair has
                 its highest NMI at shift 0. gain = NMI(0) - best NMI(shifted).
                 gain < align_min_gain                                                    -> suspicious
                 I switched this OFF (qc.align_check: false): on MSLesSeg the blurry, upsampled T1/T2
                 give negative gains for >50% of normal scans, so it cannot separate good from bad.
                 I still store the numbers in the report.
  4. manual    : qc.manual_review (e.g. scans flagged by our team's inspection)              -> suspicious
Test scans are never excluded (I only report a problem there).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .io import MODALITIES, brain_mask


# ------------------------------------------------------------- measurements ---
def coverage(data: dict) -> dict:
    """Brain sizes in mL assume 1 mm^3 voxels (true for MSLesSeg)."""
    nz = {k: data[k] != 0 for k in MODALITIES}
    nf = int(nz["flair"].sum())
    out = {"flair_brain_ml": nf / 1000.0}
    for k in ("t1", "t2"):
        n = int(nz[k].sum())
        out[f"{k}_overlap_flair"] = 2 * int((nz[k] & nz["flair"]).sum()) / max(n + nf, 1)
        out[f"{k}_brain_ml"] = n / 1000.0
    return out


def _nmi(a: np.ndarray, b: np.ndarray, bins: int = 32) -> float:
    a = np.clip(a, *np.percentile(a, [1, 99]))
    b = np.clip(b, *np.percentile(b, [1, 99]))
    h, _, _ = np.histogram2d(a, b, bins=bins)
    p = h / h.sum()

    def ent(q):
        q = q[q > 0]
        return -np.sum(q * np.log(q))
    return float((ent(p.sum(1)) + ent(p.sum(0))) / ent(p))


def alignment_gain(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray, shift: int = 3,
                   stride: int = 2) -> tuple[float, float]:
    """Returns (NMI at the current position, gain over the best shifted position)."""
    sub = np.zeros_like(mask)
    sub[::stride, ::stride, ::stride] = True
    sel = mask & sub & (moving != 0)
    if sel.sum() < 1000:
        return np.nan, np.nan
    f = fixed[sel]
    base = _nmi(f, moving[sel])
    shifted = []
    for ax in range(3):
        for s in (-shift, shift):
            shifted.append(_nmi(f, np.roll(moving, s, axis=ax)[sel]))
    return base, base - max(shifted)


# ------------------------------------------------------------ classification ---
def assess(data: dict, structural: list[str], cfg_qc: dict) -> dict:
    """data: arrays for flair/t1/t2/mask. Returns metrics + status + reasons."""
    out = {}
    excl, susp = list(structural), []
    if not structural:
        out.update(coverage(data))
        for k in ("t1", "t2"):
            d = out[f"{k}_overlap_flair"]
            if d < cfg_qc["degenerate_below"]:
                excl.append(f"{k.upper()} (almost) empty: brain overlap with FLAIR {d:.2f}")
        low = [k for k in ("t1", "t2") if cfg_qc["degenerate_below"] <= out[f"{k}_overlap_flair"] < cfg_qc["review_below"]]
        if len(low) == 2:
            susp.append(f"FLAIR brain region differs from both T1 and T2 (overlap {out['t1_overlap_flair']:.2f}/"
                        f"{out['t2_overlap_flair']:.2f}, FLAIR {out['flair_brain_ml']:.0f} mL vs T1 "
                        f"{out['t1_brain_ml']:.0f} mL, T2 {out['t2_brain_ml']:.0f} mL): skull not removed in FLAIR?")
        else:
            for k in low:
                susp.append(f"{k.upper()} brain region differs from FLAIR (overlap {out[f'{k}_overlap_flair']:.2f}, "
                            f"{k.upper()} {out[f'{k}_brain_ml']:.0f} mL vs FLAIR {out['flair_brain_ml']:.0f} mL): "
                            f"skull not removed or partial coverage?")
        brain = brain_mask(data["flair"], data["t1"], data["t2"])
        for k in ("t1", "t2"):
            if out[f"{k}_overlap_flair"] < cfg_qc["degenerate_below"]:
                out[f"{k}_nmi"], out[f"{k}_align_gain"] = np.nan, np.nan
                continue
            nmi, gain = alignment_gain(data["flair"], data[k], brain, cfg_qc["align_shift_vox"])
            out[f"{k}_nmi"], out[f"{k}_align_gain"] = nmi, gain
            if cfg_qc.get("align_check", False) and not np.isnan(gain) and gain < cfg_qc["align_min_gain"]:
                susp.append(f"{k.upper()} may be misaligned with FLAIR (alignment gain {gain:.4f} < "
                            f"{cfg_qc['align_min_gain']})")
    status = "excluded" if excl else "suspicious" if susp else "ok"
    out["status"] = status
    out["qc_reasons"] = " | ".join(excl + susp)
    return out


# ----------------------------------------------------------------- pictures ---
def _outline(mask):
    return mask & ~ndimage.binary_erosion(mask, iterations=1)


def snapshot(paths: dict, out_png, title: str):
    """Rows FLAIR/T1/T2, 4 axial slices. Yellow = FLAIR brain outline (on every row), red = lesions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib

    def load(p):
        return np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)
    vols = {m: load(paths[m]) for m in MODALITIES}
    lesion = load(paths["mask"]) > 0.5
    fb = vols["flair"] != 0
    zs = np.nonzero(fb.any(axis=(0, 1)))[0]
    lz = np.nonzero(lesion.any(axis=(0, 1)))[0]
    picks = [int(np.percentile(zs, p)) for p in (35, 50, 65)] if len(zs) else [s // 2 for s in [fb.shape[2]] * 3]
    picks.append(int(np.median(lz)) if len(lz) else picks[-1])
    fig, axes = plt.subplots(3, len(picks), figsize=(3.2 * len(picks), 10))
    for r, m in enumerate(MODALITIES):
        v = vols[m]
        hi = np.percentile(v[v != 0], 99.5) if (v != 0).any() else 1
        for c, z in enumerate(picks):
            ax = axes[r, c]
            ax.imshow(np.rot90(v[:, :, z]), cmap="gray", vmin=0, vmax=hi)
            ol = np.rot90(_outline(fb[:, :, z]))
            ax.imshow(np.ma.masked_where(~ol, ol), cmap="autumn_r", alpha=0.9)
            if m == "flair":
                lo = np.rot90(_outline(lesion[:, :, z]))
                ax.imshow(np.ma.masked_where(~lo, lo), cmap="autumn", alpha=1.0)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(m.upper(), fontsize=12)
            if r == 0:
                ax.set_title(f"slice z={z}" + (" (lesions)" if c == len(picks) - 1 else ""))
    fig.suptitle(title, fontsize=9, wrap=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=90)
    plt.close(fig)
