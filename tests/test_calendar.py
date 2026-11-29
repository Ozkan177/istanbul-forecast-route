"""Tests for Turkish holiday and calendar features."""
from __future__ import annotations

import pandas as pd

from ftr.data.calendar_tr import BAYRAM_FIRST_DAYS, calendar_features, check_bayrams


def test_bayrams_2021_2025_are_in_the_holidays_package() -> None:
    chk = check_bayrams(list(range(2021, 2026)))
    assert len(chk) == 10
    assert chk["in_package"].all(), chk[~chk["in_package"]]


def test_calendar_flags() -> None:
    idx = pd.date_range("2024-04-08", "2024-04-14 23:00", freq="h")
    cal = calendar_features(idx)
    day = cal.groupby(cal.index.date).max()
    assert day.loc[pd.Timestamp("2024-04-09").date(), "is_arife"] == 1  # Ramazan Bayramı eve
    for d in ("2024-04-10", "2024-04-11", "2024-04-12"):
        assert day.loc[pd.Timestamp(d).date(), "is_bayram"] == 1
        assert day.loc[pd.Timestamp(d).date(), "is_holiday"] == 1
    assert day.loc[pd.Timestamp("2024-04-08").date(), "is_holiday"] == 0
    assert day.loc[pd.Timestamp("2024-04-13").date(), "is_weekend"] == 1


def test_new_year_and_republic_day() -> None:
    idx = pd.DatetimeIndex(["2025-01-01 08:00", "2024-10-29 08:00", "2024-10-30 08:00"])
    cal = calendar_features(idx)
    assert cal["is_holiday"].tolist() == [1, 1, 0]
    assert cal["is_bayram"].tolist() == [0, 0, 0]


def test_cyclic_features_are_bounded() -> None:
    idx = pd.date_range("2023-01-01", periods=24 * 400, freq="h")
    cal = calendar_features(idx)
    for c in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"):
        assert cal[c].between(-1, 1).all()
    assert set(BAYRAM_FIRST_DAYS) >= {2021, 2022, 2023, 2024}
