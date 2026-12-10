"""Loads notebooks/configs_stage1/config.yaml and resolves all paths in it against paths.root.
I keep every setting in that one file, so on a new machine I only have to change paths.root."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]   # repo root (notebooks/src_stage1/mslesion/config.py -> 3 levels up)
DEFAULT_CONFIG = PROJECT_ROOT / "notebooks" / "configs_stage1" / "config.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path or os.environ.get("MSL_CONFIG", DEFAULT_CONFIG))
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = Path(os.environ.get("MSL_ROOT", cfg["paths"]["root"])).expanduser()
    paths = {"root": root}
    for key, value in cfg["paths"].items():
        if key == "root":
            continue
        if value is None:
            paths[key] = None
            continue
        if str(value).startswith("{project}"):      # inside the code folder (e.g. MS_Stage1/work)
            paths[key] = PROJECT_ROOT / str(value)[len("{project}"):].lstrip("/\\")
            continue
        p = Path(value).expanduser()
        paths[key] = p if p.is_absolute() else root / p
    cfg["paths"] = paths
    cfg["_config_file"] = str(path)
    return cfg


def expand(value):
    """Replace {project} (= the code folder, e.g. MS_Stage1) in a setting such as a command or folder."""
    if value is None:
        return None
    return str(value).replace("{project}", str(PROJECT_ROOT))


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=None, help="path to config.yaml (default: notebooks/configs_stage1/config.yaml)")
    return parser
