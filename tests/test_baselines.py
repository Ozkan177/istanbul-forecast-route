"""Tests for the forecasting baselines and the evaluation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ftr.data.dataset import Tensors, issue_indices
from ftr.forecast_eval import evaluate, scores
from ftr.models.baselines import FreeFlow, HistoricalAverage, SeasonalNaive, target_index


def _toy(weeks: int = 6, n: int = 2) -> Tensors:
    times = pd.date_range("2024-01-01", periods=weeks * 168, freq="h")  # starts on a Monday
    T = len(times)
    hour = times.hour.to_numpy()
    dow = times.day_of_week.to_numpy()
    # speed depends on weekday and hour only: 50 + hour + 10 * dow
    base = (50 + hour + 10 * dow).astype(np.float32)
    speed = np.repeat(base[:, None], n, axis=1)
    glob = np.zeros((T, 1), np.float32)
    return Tensors(times=times, speed=speed, count=np.full_like(speed, 20), mask=np.ones_like(speed, bool),
                   glob=glob, glob_names=["is_holiday"], adj=np.eye(n, dtype=np.float32),
                   cells=pd.DataFrame({"geohash": ["a", "b"][:n]}))


def test_free_flow_is_85th_percentile_of_night_speeds() -> None:
    t = _toy()
    ff = FreeFlow().fit(t, "2024-02-11")
    night = t.speed[(t.times.hour >= 2) & (t.times.hour < 5) & (t.times <= "2024-02-11 23:00"), 0]
    assert np.isclose(ff.ff[0], np.percentile(night, 85))


def test_historical_average_recovers_a_weekly_pattern() -> None:
    t = _toy()
    ha = HistoricalAverage().fit(t, "2024-02-04")
    idx = issue_indices(t.times, "2024-02-05", "2024-02-11")
    pred = ha.predict(t, idx)
    y = t.speed[target_index(idx)]
    assert np.allclose(pred, y)


def test_holidays_use_the_sunday_profile() -> None:
    t = _toy()
    hol = np.asarray(t.times.normalize() == pd.Timestamp("2024-02-07"))  # a Wednesday
    t.glob[hol, 0] = 1.0
    ha = HistoricalAverage().fit(t, "2024-02-04")
    idx = issue_indices(t.times, "2024-02-07", "2024-02-07")
    pred = ha.predict(t, idx)[0, :, 0]
    assert np.allclose(pred, 50 + np.arange(24) + 60)  # Sunday: dow = 6


def test_seasonal_naive_only_reads_the_input_week() -> None:
    t = _toy()
    t.speed[:, :] = np.arange(len(t.times), dtype=np.float32)[:, None]
    ha = HistoricalAverage().fit(t, "2024-02-04")
    idx = issue_indices(t.times, "2024-02-05", "2024-02-11")
    pred = SeasonalNaive(ha).fit(t, "2024-02-04").predict(t, idx)
    assert np.all(pred[:, :, 0] < idx[:, None])  # every value comes from before the issue time
    assert np.allclose(pred[:, :, 0], target_index(idx) - 168)


def test_scores_and_slices() -> None:
    y = np.array([[[10.0, 20.0]]])
    p = np.array([[[12.0, 16.0]]])
    m = np.ones_like(y, bool)
    s = scores(p, y, m)
    assert np.isclose(s["mae"], 3.0) and np.isclose(s["rmse"], np.sqrt(10)) and np.isclose(s["mape"], 20.0)
    t = _toy()
    idx = issue_indices(t.times, "2024-02-05", "2024-02-06")
    rows = evaluate("x", "val", t.speed[target_index(idx)], t, idx)
    assert {r["slice"] for r in rows} >= {"all", "peak", "holiday"}
    assert next(r for r in rows if r["slice"] == "all")["mae"] == 0.0
