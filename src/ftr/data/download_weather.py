"""Download hourly ERA5 weather from the Open-Meteo archive API (CC BY 4.0).

    .venv\\Scripts\\python -m ftr.data.download_weather --config configs/default.yaml

One request per point in ``weather.points`` for the whole config period; the result is
saved as ``data/raw/weather_<name>.csv`` with an Europe/Istanbul local ``time`` column.
"""
from __future__ import annotations

import argparse
import calendar
import sys

import pandas as pd
import requests

from ftr.config import load_config


def period(cfg: dict) -> tuple[str, str]:
    first = cfg["ibb"]["first_month"] + "-01"
    y, m = map(int, cfg["ibb"]["last_month"].split("-"))
    last = f"{y:04d}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"
    return first, last


def fetch_point(api: str, lat: float, lon: float, start: str, end: str,
                hourly: list[str]) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "hourly": ",".join(hourly), "timezone": "Europe/Istanbul",
    }
    r = requests.get(api, params=params, timeout=120)
    r.raise_for_status()
    data = r.json()
    if "hourly" not in data:
        raise RuntimeError(f"Open-Meteo error: {data}")
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    w = cfg["weather"]
    start, end = period(cfg)
    raw = cfg["paths"]["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    for pt in w["points"]:
        df = fetch_point(w["api"], pt["lat"], pt["lon"], start, end, w["hourly"])
        out = raw / f"weather_{pt['name']}.csv"
        df.to_csv(out, index=False)
        n_missing = int(df.drop(columns="time").isna().any(axis=1).sum())
        print(f"{pt['name']}: {len(df):,} hours {df['time'].min()} -> {df['time'].max()}, "
              f"{n_missing} hours with gaps -> {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
