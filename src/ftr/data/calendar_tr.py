"""Turkish public holidays and hourly calendar features.

Holidays come from the ``holidays`` package (country TR). Ramazan and Kurban Bayramı are
checked against a hand-made table (``BAYRAM_FIRST_DAYS``) and ``arife`` (the eve of a
bayram, a half day off) is a separate flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import holidays

# First day of each bayram, checked by hand against the Diyanet calendar.
BAYRAM_FIRST_DAYS: dict[int, dict[str, str]] = {
    2021: {"ramazan": "2021-05-13", "kurban": "2021-07-20"},
    2022: {"ramazan": "2022-05-02", "kurban": "2022-07-09"},
    2023: {"ramazan": "2023-04-21", "kurban": "2023-06-28"},
    2024: {"ramazan": "2024-04-10", "kurban": "2024-06-16"},
    2025: {"ramazan": "2025-03-30", "kurban": "2025-06-06"},
}
BAYRAM_LENGTH = {"ramazan": 3, "kurban": 4}


def holiday_table(years: list[int]) -> pd.DataFrame:
    """One row per holiday date: date, name, kind ('bayram' or 'national')."""
    tr = holidays.country_holidays("TR", years=years)
    rows = []
    for d, name in sorted(tr.items()):
        low = name.lower()
        kind = "bayram" if ("ramazan" in low or "kurban" in low or "eid" in low) else "national"
        rows.append({"date": pd.Timestamp(d), "name": name, "kind": kind})
    return pd.DataFrame(rows)


def arife_dates(years: list[int]) -> list[pd.Timestamp]:
    out = []
    for y in years:
        for first in BAYRAM_FIRST_DAYS.get(y, {}).values():
            out.append(pd.Timestamp(first) - pd.Timedelta(days=1))
    return sorted(out)


def check_bayrams(years: list[int]) -> pd.DataFrame:
    """Compare package holidays with the hand-made bayram table; one row per bayram."""
    hol = holiday_table(years)
    hol_dates = set(hol["date"])
    rows = []
    for y in years:
        for kind, first in BAYRAM_FIRST_DAYS.get(y, {}).items():
            days = pd.date_range(first, periods=BAYRAM_LENGTH[kind], freq="D")
            present = [d in hol_dates for d in days]
            rows.append({"year": y, "bayram": kind, "first_day": days[0].date(),
                         "last_day": days[-1].date(), "arife": (days[0] - pd.Timedelta(days=1)).date(),
                         "in_package": all(present)})
    return pd.DataFrame(rows)


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hourly calendar features for a (naive, Europe/Istanbul local) DatetimeIndex."""
    years = sorted(set(index.year) | {index.year.min() - 1, index.year.max() + 1})
    hol = holiday_table(years)
    hol_days = set(hol["date"])
    bayram_days = set(hol.loc[hol["kind"] == "bayram", "date"])
    # add hand-checked bayram days in case the package misses one
    for y in years:
        for kind, first in BAYRAM_FIRST_DAYS.get(y, {}).items():
            for d in pd.date_range(first, periods=BAYRAM_LENGTH[kind], freq="D"):
                hol_days.add(d)
                bayram_days.add(d)
    arife = set(arife_dates(years))

    day = index.normalize()
    hour = index.hour.to_numpy()
    dow = index.day_of_week.to_numpy()
    doy = index.day_of_year.to_numpy()
    df = pd.DataFrame(index=index)
    df["hour"] = hour
    df["dow"] = dow
    df["is_weekend"] = (dow >= 5).astype(np.int8)
    df["is_holiday"] = day.isin(hol_days).astype(np.int8)
    df["is_bayram"] = day.isin(bayram_days).astype(np.int8)
    df["is_arife"] = day.isin(arife).astype(np.int8)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


if __name__ == "__main__":
    yrs = list(range(2021, 2026))
    print(check_bayrams(yrs).to_string(index=False))
    print()
    print(holiday_table(yrs).to_string(index=False))
