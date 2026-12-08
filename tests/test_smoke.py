"""Smoke tests: the package imports, the config loads, torch works."""
from __future__ import annotations

import importlib

import pandas as pd
import pytest

from ftr.config import REPO_ROOT, load_config, set_seed


@pytest.mark.parametrize("name", ["ftr", "ftr.data", "ftr.models", "ftr.routing", "ftr.viz"])
def test_imports(name: str) -> None:
    importlib.import_module(name)


def test_config_loads_and_paths_are_absolute() -> None:
    cfg = load_config("configs/default.yaml")
    for key in ("raw", "interim", "processed", "outputs"):
        p = cfg["paths"][key]
        assert p.is_absolute()
        assert REPO_ROOT in p.parents


def test_splits_are_ordered_and_disjoint() -> None:
    split = load_config()["split"]
    train_end = pd.Timestamp(split["train"][1])
    val_start, val_end = map(pd.Timestamp, split["val"])
    test_start = pd.Timestamp(split["test"][0])
    assert train_end < val_start <= val_end < test_start


def test_seed_makes_torch_reproducible() -> None:
    torch = pytest.importorskip("torch")
    set_seed(1)
    a = torch.randn(4)
    set_seed(1)
    b = torch.randn(4)
    assert torch.equal(a, b)


def test_gpu_matmul() -> None:
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple Silicon
    else:
        pytest.skip("no CUDA or MPS device")
    x = torch.ones(64, 64, device=device)
    assert (x @ x)[0, 0].item() == 64.0
