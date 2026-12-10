"""01b - QC picture of ANY scan I want to look at (01 already makes pictures for all flagged scans).

I use it to compare a flagged scan with a normal one, e.g.
    python notebooks/scripts_stage1/01b_qc_snapshots.py --cases P015_T1 P016_T1
The pictures go to work/qc/manual/<case>.png.
Rows = FLAIR, T1, T2; yellow = FLAIR brain outline drawn on every row; red = lesions.
"""
import _common  # noqa: F401
from pathlib import Path

from mslesion.config import base_parser, load_config
from mslesion.io import MODALITIES, read_index
from mslesion.logging_utils import get_logger
from mslesion.qc import snapshot


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--cases", nargs="+", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("qc_snapshots", Path(cfg["paths"]["logs"]) / "01b_qc_snapshots.log")
    idx = read_index(cfg).set_index("case_id")
    out = Path(cfg["paths"]["work"]) / "qc" / "manual"
    out.mkdir(parents=True, exist_ok=True)
    for c in args.cases:
        if c not in idx.index:
            log.warning(f"{c} not in index (use ids like P015_T1)"); continue
        r = idx.loc[c]
        reason = r.qc_reasons if isinstance(r.qc_reasons, str) and r.qc_reasons else "no findings"
        snapshot({m: r[m] for m in MODALITIES + ["mask"]}, out / f"{c}.png", f"{c} - {r.status.upper()}: {reason}")
        log.info(f"{c} -> {out / (c + '.png')}")


if __name__ == "__main__":
    main()
