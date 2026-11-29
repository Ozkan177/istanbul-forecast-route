"""Load the YAML config, resolve paths against the repo root and set random seeds."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def _find_config(path: str | os.PathLike | None) -> Path:
    if path is None:
        return DEFAULT_CONFIG
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p.resolve()
    return (REPO_ROOT / p).resolve()


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Read a YAML config and turn every entry of ``paths`` into an absolute Path.

    Relative paths in the file are taken relative to the repo root, so commands work
    from any working directory.
    """
    cfg_path = _find_config(path)
    with open(cfg_path, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    paths = {}
    for key, value in (cfg.get("paths") or {}).items():
        p = Path(value)
        paths[key] = p if p.is_absolute() else REPO_ROOT / p
    cfg["paths"] = paths
    cfg["config_path"] = cfg_path
    return cfg


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
