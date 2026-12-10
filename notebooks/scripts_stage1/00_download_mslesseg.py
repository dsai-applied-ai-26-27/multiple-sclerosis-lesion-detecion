"""00 - Download MSLesSeg from Figshare directly onto the server, check the MD5 checksums and unzip.

    python notebooks/scripts_stage1/00_download_mslesseg.py              # dataset + authors' code + README
    python notebooks/scripts_stage1/00_download_mslesseg.py --with-raw   # also the raw (unprocessed) scans, 1.3 GB

I made it safe to re-run: files that already exist with the correct MD5 are skipped, and folders that are
already unzipped are not touched. On our server the data was already in data/MSLesSeg, so for me this
only checked that the zip files were complete and undamaged.
"""
import _common  # noqa: F401
import hashlib
import time
import urllib.request
import zipfile
from pathlib import Path

from mslesion.config import base_parser, load_config
from mslesion.logging_utils import get_logger


def md5sum(path: Path, chunk=8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download(url: str, dest: Path, log):
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done, next_report, t0 = 0, 0.0, time.time()
        while chunk := r.read(4 * 1024 * 1024):
            f.write(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                speed = done / max(time.time() - t0, 1e-6) / 1e6
                log.info(f"  {dest.name}: {100 * done / total:5.1f}%  ({done / 1e9:.2f} GB, {speed:.1f} MB/s)")
                next_report += 0.05
    tmp.replace(dest)


def safe_extract(zip_path: Path, out_dir: Path, log):
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist() if not m.filename.startswith("__MACOSX") and "/._" not in m.filename]
        for m in members:
            target = (out_dir / m.filename).resolve()
            if not str(target).startswith(str(root)):
                raise RuntimeError(f"unsafe path in zip: {m.filename}")
        log.info(f"  extracting {len(members)} entries -> {out_dir}")
        for m in members:
            z.extract(m, out_dir)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--with-raw", action="store_true", help="also download MSLesSeg_RAW.zip (1.3 GB)")
    ap.add_argument("--no-extract", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = cfg["paths"]
    log = get_logger("download", Path(P["logs"]) / "00_download.log")
    dl_dir = Path(P["downloads"]); dl_dir.mkdir(parents=True, exist_ok=True)

    for f in cfg["download"]["files"]:
        if not f["required"] and not args.with_raw:
            log.info(f"skip optional {f['name']} (use --with-raw)")
            continue
        dest = dl_dir / f["name"]
        if dest.exists() and md5sum(dest) == f["md5"]:
            log.info(f"{f['name']}: already downloaded, MD5 OK")
        else:
            log.info(f"{f['name']}: downloading from {f['url']}")
            download(f["url"], dest, log)
            got = md5sum(dest)
            if got != f["md5"]:
                raise SystemExit(f"MD5 mismatch for {dest}: expected {f['md5']}, got {got}. Delete it and re-run.")
            log.info(f"{f['name']}: MD5 OK")

        if f["extract_to"] and not args.no_extract:
            out = Path(P[f["extract_to"]])
            marker = out / ".extracted_ok"
            if marker.exists() or (out.is_dir() and any(out.iterdir())):
                log.info(f"  already extracted -> {out} (not touched)")
            else:
                safe_extract(dest, out, log)
                marker.touch()
    log.info("done. Next: python scripts/01_verify_dataset.py")


if __name__ == "__main__":
    main()
