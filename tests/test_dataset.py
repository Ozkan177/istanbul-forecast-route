"""Leakage and window tests for the day-ahead dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from ftr.data.dataset import DayAheadDataset, Tensors, issue_indices, usable  # noqa: E402


def _toy(days: int = 30, n: int = 3) -> Tensors:
    times = pd.date_range("2024-11-01", periods=days * 24, freq="h")
    T = len(times)
    # speed of every cell at hour index k equals k, so values reveal their position in time
    speed = np.repeat(np.arange(T, dtype=np.float32)[:, None], n, axis=1)
    glob = np.arange(T, dtype=np.float32)[:, None]
    return Tensors(times=times, speed=speed, count=np.ones_like(speed), mask=np.ones_like(speed, bool),
                   glob=glob, glob_names=["k"], adj=np.eye(n, dtype=np.float32),
                   cells=pd.DataFrame({"geohash": list("abc")[:n]}))


def test_issue_indices_are_midnight_and_targets_inside_split() -> None:
    t = _toy()
    idx = issue_indices(t.times, "2024-11-15", "2024-11-25")
    assert len(idx) == 11
    for i in idx:
        assert t.times[i].hour == 0
        assert t.times[i + 24] >= pd.Timestamp("2024-11-15")
        assert t.times[i + 47] <= pd.Timestamp("2024-11-25 23:00")
        assert t.times[i + 24].normalize() - t.times[i].normalize() == pd.Timedelta(days=1)


def test_every_hour_gives_more_samples() -> None:
    t = _toy()
    a = issue_indices(t.times, "2024-11-15", "2024-11-25")
    b = issue_indices(t.times, "2024-11-15", "2024-11-25", every_hour=True)
    assert set(a) <= set(b) and len(b) > len(a)


def test_no_leakage_from_after_issue_time() -> None:
    t = _toy()
    idx = issue_indices(t.times, "2024-11-10", "2024-11-29", every_hour=True)
    ds = DayAheadDataset(t, idx, mean=np.zeros(3, np.float32), std=np.ones(3, np.float32))
    for k in range(len(ds)):
        item = ds[k]
        tau = int(item["tau"])
        assert item["x"].shape == (168, 3)
        assert item["y"].shape == (24, 3)
        # inputs carry only hours < tau
        assert float(item["x"].max()) == tau - 1
        assert float(item["x"].min()) == tau - 168
        assert float(item["x_glob"].max()) == tau - 1
        # targets are exactly [tau + 24, tau + 48)
        assert float(item["y"].min()) == tau + 24
        assert float(item["y"].max()) == tau + 47


def test_usable_drops_issue_times_with_missing_targets_or_inputs() -> None:
    t = _toy()
    day = 24
    t.speed[20 * day:21 * day] = np.nan  # 2024-11-21 fully missing
    idx = issue_indices(t.times, "2024-11-10", "2024-11-29")
    keep = usable(t, idx)
    dropped = sorted(set(idx) - set(keep))
    # the issue day whose target is 2024-11-21 must go; inputs are only 1/7 missing elsewhere
    assert dropped == [19 * day]
    keep_strict = usable(t, idx, min_input_obs=0.9)
    assert len(keep_strict) < len(keep)


def test_missing_values_are_zero_and_masked() -> None:
    t = _toy()
    t.speed[200:210, 1] = np.nan
    t.mask[300:305, 0] = False
    idx = issue_indices(t.times, "2024-11-10", "2024-11-29", every_hour=True)
    ds = DayAheadDataset(t, idx, mean=np.zeros(3, np.float32), std=np.ones(3, np.float32))
    k = int(np.where(idx == 210)[0][0])
    item = ds[k]
    assert torch.all(item["x"][-10:, 1] == 0) and torch.all(item["x_mask"][-10:, 1] == 0)
    k = int(np.where(idx == 300 - 24)[0][0])
    item = ds[k]
    assert torch.all(item["y_mask"][:5, 0] == 0) and torch.all(item["y"][:5, 0] == 0)
