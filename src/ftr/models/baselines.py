"""Non-learned forecasting baselines.

All models share the interface ``fit(t, train_end)`` and ``predict(t, idx) -> [S, 24, N]``
(km/h), where ``idx`` are issue-time indices into ``t.times`` and the forecast covers
hours [i + 24, i + 48). Statistics come from the training period only; only speeds
before the issue time are read at prediction time.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ftr.data.dataset import Tensors

GAP, H = 24, 24


def target_index(idx: np.ndarray, gap: int = GAP, horizon: int = H) -> np.ndarray:
    """[S, H] hour indices of the forecast windows."""
    return np.asarray(idx)[:, None] + gap + np.arange(horizon)[None, :]


def calendar_keys(t: Tensors) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per hour: day of week (0 = Mon), hour of day, holiday flag (from the global features)."""
    dow = t.times.day_of_week.to_numpy()
    hour = t.times.hour.to_numpy()
    hol = t.glob[:, t.glob_names.index("is_holiday")] > 0.5
    return dow, hour, hol


def train_rows(t: Tensors, train_end: str) -> np.ndarray:
    return np.asarray(t.times <= pd.Timestamp(train_end) + pd.Timedelta(hours=23))


def clean_speed(t: Tensors) -> np.ndarray:
    """Speeds that count as ground truth (observed and not noisy), NaN elsewhere."""
    return np.where(t.mask, t.speed, np.nan)


class FreeFlow:
    """Per-cell 85th percentile of 02:00-05:00 training speeds, constant over the day."""

    name = "freeflow"

    def fit(self, t: Tensors, train_end: str) -> "FreeFlow":
        _, hour, _ = calendar_keys(t)
        rows = train_rows(t, train_end) & (hour >= 2) & (hour < 5)
        ff = np.nanpercentile(clean_speed(t)[rows], 85, axis=0)
        self.ff = np.where(np.isnan(ff), np.nanmedian(ff), ff).astype(np.float32)
        return self

    def predict(self, t: Tensors, idx: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.ff, (len(idx), H, len(self.ff))).copy()


class HistoricalAverage:
    """Mean speed per cell x weekday x hour over training non-holidays.

    Holidays (target day flagged in the calendar) use the Sunday profile.
    """

    name = "histavg"

    def fit(self, t: Tensors, train_end: str) -> "HistoricalAverage":
        dow, hour, hol = calendar_keys(t)
        rows = train_rows(t, train_end) & ~hol
        s = clean_speed(t)
        N = s.shape[1]
        prof = np.full((7, 24, N), np.nan, dtype=np.float32)
        key = dow * 24 + hour
        with warnings.catch_warnings():  # a few cells never report at some weekday-hours
            warnings.simplefilter("ignore", RuntimeWarning)
            for k in range(168):
                sel = rows & (key == k)
                prof[k // 24, k % 24] = np.nanmean(s[sel], axis=0)
        cell_mean = np.nanmean(s[rows], axis=0)
        self.profile = np.where(np.isnan(prof), cell_mean[None, None, :], prof)
        return self

    def lookup(self, t: Tensors, hours_idx: np.ndarray, holiday_sunday: bool = True) -> np.ndarray:
        """Profile values for arbitrary hour indices of shape [...] -> [..., N].

        ``holiday_sunday=False`` ignores the holiday calendar (used by the no-holiday ablation).
        """
        dow, hour, hol = calendar_keys(t)
        d = np.where(hol[hours_idx], 6, dow[hours_idx]) if holiday_sunday else dow[hours_idx]
        return self.profile[d, hour[hours_idx]]

    def predict(self, t: Tensors, idx: np.ndarray) -> np.ndarray:
        return self.lookup(t, target_index(idx))


class SeasonalNaive:
    """Same hour one week earlier (inside the input window); falls back to the profile."""

    name = "snaive"

    def __init__(self, fallback: HistoricalAverage | None = None):
        self.fallback = fallback

    def fit(self, t: Tensors, train_end: str) -> "SeasonalNaive":
        if self.fallback is None:
            self.fallback = HistoricalAverage().fit(t, train_end)
        return self

    def predict(self, t: Tensors, idx: np.ndarray) -> np.ndarray:
        j = target_index(idx)
        lag = t.speed[j - 168]  # j - 168 < i for every target hour, so no leakage
        self.fallback_share = float(np.isnan(lag).mean())
        return np.where(np.isnan(lag), self.fallback.predict(t, idx), lag)
