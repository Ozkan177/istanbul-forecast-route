"""Deep-model plumbing: GPU windows match the reference dataset, models run and start at the prior."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from ftr.data.dataset import DayAheadDataset, Tensors, issue_indices  # noqa: E402
from ftr.models.common import select_features  # noqa: E402
from ftr.models.gwnet import GraphWaveNet, dilations_for  # noqa: E402
from ftr.models.lstm import LSTMForecaster  # noqa: E402
from ftr.train import GpuWindows, masked_mae_kmh  # noqa: E402


def _toy(days: int = 20, n: int = 4) -> Tensors:
    rng = np.random.default_rng(0)
    times = pd.date_range("2024-11-01", periods=days * 24, freq="h")
    T = len(times)
    speed = rng.uniform(10, 80, (T, n)).astype(np.float32)
    speed[50:60, 1] = np.nan
    mask = rng.random((T, n)) > 0.1
    glob = rng.normal(size=(T, 3)).astype(np.float32)
    adj = np.zeros((n, n), np.float32)
    for i in range(n - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    return Tensors(times=times, speed=speed, count=np.ones_like(speed), mask=mask, glob=glob,
                   glob_names=["is_holiday", "hour_sin", "europe_t"], adj=adj,
                   cells=pd.DataFrame({"geohash": list("abcd")[:n]}))


def test_gpu_windows_match_reference_dataset() -> None:
    t = _toy()
    mean = np.nanmean(t.speed, axis=0).astype(np.float32)
    std = np.nanstd(t.speed, axis=0).astype(np.float32)
    idx = issue_indices(t.times, "2024-11-10", "2024-11-19", every_hour=True)
    ref = DayAheadDataset(t, idx, mean, std)
    W = GpuWindows(t, mean, std, prior_kmh=np.full_like(t.speed, 40.0), glob_cols=[0, 1, 2], device="cpu")
    b = W.batch(idx[[0, 5, 77]])
    for k, i in enumerate([0, 5, 77]):
        item = ref[i]
        for key in ("x", "x_mask", "x_glob", "y_glob", "y", "y_mask"):
            assert torch.allclose(b[key][k], item[key], atol=1e-6), key
        assert int(b["tau"][k]) == int(item["tau"])


def test_cell_subset_batch_is_a_slice_of_the_full_batch() -> None:
    t = _toy()
    mean = np.nanmean(t.speed, axis=0).astype(np.float32)
    std = np.nanstd(t.speed, axis=0).astype(np.float32)
    W = GpuWindows(t, mean, std, np.full_like(t.speed, 40.0), [0, 1, 2], "cpu")
    idx = issue_indices(t.times, "2024-11-10", "2024-11-19")[:2]
    full = W.batch(idx)
    cells = torch.tensor([1, 3])
    sub = W.batch(idx, cells)
    for key in ("x", "x_mask", "x_prior", "y", "y_mask", "y_prior"):
        assert torch.equal(sub[key], full[key][..., cells]), key
    m = LSTMForecaster(4, 3, hidden=8)
    m.eval()
    assert torch.allclose(m(sub), m(full)[..., cells], atol=1e-6)


def test_feature_selection_for_ablations() -> None:
    names = ["is_weekend", "is_holiday", "is_bayram", "is_arife", "hour_sin", "europe_t", "asia_rain"]
    assert select_features(names) == list(range(7))
    assert select_features(names, holiday=False) == [0, 4, 5, 6]
    assert select_features(names, weather=False) == [0, 1, 2, 3, 4]


def test_dilations_fill_the_input_week() -> None:
    d = dilations_for(168, 8)
    assert 1 + sum(d) == 168 and len(d) == 8 and all(x >= 1 for x in d)


@pytest.mark.parametrize("kind", ["lstm", "gwnet", "gwnet_nograph"])
def test_models_shapes_and_prior_start(kind: str) -> None:
    t = _toy()
    mean = np.nanmean(t.speed, axis=0).astype(np.float32)
    std = np.nanstd(t.speed, axis=0).astype(np.float32)
    prior = np.tile(mean, (len(t.times), 1)) + 5.0
    W = GpuWindows(t, mean, std, prior, [0, 1, 2], "cpu")
    idx = issue_indices(t.times, "2024-11-10", "2024-11-19")[:3]
    b = W.batch(idx)
    if kind == "lstm":
        m = LSTMForecaster(4, 3, hidden=8, layers=2)
    else:
        m = GraphWaveNet(4, 3, torch.from_numpy(t.adj), input_len=168, channels=8, skip_channels=8,
                         blocks=2, layers_per_block=2, use_graph=kind == "gwnet")
    m.eval()
    p = m(b)
    assert p.shape == (3, 24, 4)
    assert torch.allclose(p, b["y_prior"])  # zero-initialised head starts at the prior
    m.train()
    loss = masked_mae_kmh(m(b), b, W.std)
    loss.backward()
    assert torch.isfinite(loss)
