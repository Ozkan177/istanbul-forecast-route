"""Build the model-ready data: CSV -> parquet, EDA, region selection, tensors.

    .venv\\Scripts\\python -m ftr.data.build parquet  --config configs/default.yaml
    .venv\\Scripts\\python -m ftr.data.build eda
    .venv\\Scripts\\python -m ftr.data.build select
    .venv\\Scripts\\python -m ftr.data.build tensors
    .venv\\Scripts\\python -m ftr.data.build all

Outputs
    data/interim/ibb/YYYYMM.parquet   one cleaned file per month
    data/processed/cells.csv          selected cells (geohash, lat, lon, coverage, ...)
    data/processed/tensors.npz        times, speed, count, mask, glob, adj
    outputs/metrics/eda_*.csv         EDA tables
    outputs/figures/*.png|pdf|html    EDA figures and the cell map
All times are Europe/Istanbul local time (naive timestamps).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from ftr.config import load_config
from ftr.data import cells as gh
from ftr.data.calendar_tr import calendar_features
from ftr.data.download_ibb import month_range

RAW_COLS = ["DATE_TIME", "LATITUDE", "LONGITUDE", "GEOHASH", "MINIMUM_SPEED", "MAXIMUM_SPEED",
            "AVERAGE_SPEED", "NUMBER_OF_VEHICLES"]
TIME_FORMATS = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d.%m.%Y %H:%M:%S", "%Y-%m-%d %H:%M"]
CAL_COLS = ["is_weekend", "is_holiday", "is_bayram", "is_arife", "hour_sin", "hour_cos",
            "dow_sin", "dow_cos", "doy_sin", "doy_cos"]


# ---------------------------------------------------------------- helpers

def _paths(cfg: dict) -> dict[str, Path]:
    p = cfg["paths"]
    out = {
        "raw": p["raw"], "ibb": p["interim"] / "ibb", "processed": p["processed"],
        "metrics": p["outputs"] / "metrics", "figures": p["outputs"] / "figures",
    }
    for k in ("ibb", "processed", "metrics", "figures"):
        out[k].mkdir(parents=True, exist_ok=True)
    return out


def _hours(cfg: dict) -> pd.DatetimeIndex:
    first = pd.Timestamp(cfg["ibb"]["first_month"] + "-01")
    last = pd.Timestamp(cfg["ibb"]["last_month"] + "-01") + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23)
    return pd.date_range(first, last, freq="h")


def _num(col: str) -> pl.Expr:
    return pl.col(col).str.strip_chars().str.replace(",", ".").cast(pl.Float64, strict=False)


def _savefig(fig, path_noext: Path) -> None:
    fig.savefig(path_noext.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path_noext.with_suffix(".pdf"), bbox_inches="tight")


# ---------------------------------------------------------------- step 1: parquet

def csv_to_parquet(csv: Path, out: Path) -> dict:
    df = pl.read_csv(csv, infer_schema=False)
    df = df.rename({c: c.lstrip("﻿").strip().strip('"').upper() for c in df.columns})
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv.name}: missing columns {missing}; got {df.columns}")
    ts = pl.col("DATE_TIME").str.strip_chars()
    t = pl.coalesce([ts.str.to_datetime(f, strict=False, time_unit="us") for f in TIME_FORMATS])
    n_in = df.height
    df = df.select(
        t.alias("time"),
        pl.col("GEOHASH").str.strip_chars().str.to_lowercase().alias("geohash"),
        _num("LATITUDE").cast(pl.Float32).alias("lat"),
        _num("LONGITUDE").cast(pl.Float32).alias("lon"),
        _num("MINIMUM_SPEED").cast(pl.Float32).alias("vmin"),
        _num("MAXIMUM_SPEED").cast(pl.Float32).alias("vmax"),
        _num("AVERAGE_SPEED").cast(pl.Float32).alias("speed"),
        _num("NUMBER_OF_VEHICLES").round(0).cast(pl.Int32).alias("vehicles"),
    )
    bad_time = df["time"].null_count()
    df = df.filter(pl.col("time").is_not_null() & (pl.col("geohash").str.len_chars() == 6)
                   & pl.col("speed").is_not_null())
    # minutes/seconds should be zero; floor defensively
    df = df.with_columns(pl.col("time").dt.truncate("1h"))
    n_before = df.height
    df = df.unique(subset=["time", "geohash"], keep="first", maintain_order=False).sort(["time", "geohash"])
    df.write_parquet(out, compression="zstd")
    return {"file": csv.name, "rows_in": n_in, "rows_out": df.height, "bad_time": bad_time,
            "dropped": n_in - n_before, "duplicates": n_before - df.height,
            "t_min": str(df["time"].min()), "t_max": str(df["time"].max()),
            "hours": df["time"].n_unique(), "cells": df["geohash"].n_unique()}


def step_parquet(cfg: dict) -> pd.DataFrame:
    P = _paths(cfg)
    rows = []
    for month in month_range(cfg["ibb"]["first_month"], cfg["ibb"]["last_month"]):
        ym = month.replace("-", "")
        csv = P["raw"] / f"traffic_density_{ym}.csv"
        out = P["ibb"] / f"{ym}.parquet"
        if not csv.exists():
            print(f"  {month}: CSV missing, skipped")
            continue
        if out.exists() and out.stat().st_mtime > csv.stat().st_mtime:
            continue
        info = csv_to_parquet(csv, out)
        info["month"] = month
        rows.append(info)
        print(f"  {month}: {info['rows_out']:,} rows, {info['cells']} cells, {info['hours']} h, "
              f"dropped {info['dropped']}, dup {info['duplicates']}")
    log = pd.DataFrame(rows)
    if len(log):
        path = P["metrics"] / "eda_parquet_log.csv"
        if path.exists():
            old = pd.read_csv(path)
            log = pd.concat([old[~old["month"].isin(log["month"])], log]).sort_values("month")
        log.to_csv(path, index=False)
    return log


def scan(cfg: dict) -> pl.LazyFrame:
    P = _paths(cfg)
    files = sorted(P["ibb"].glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files in {P['ibb']}; run the 'parquet' step first")
    return pl.scan_parquet(files)


# ---------------------------------------------------------------- step 2: EDA

def step_eda(cfg: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = _paths(cfg)
    lf = scan(cfg)
    hours = _hours(cfg)
    n_vmin = cfg["ibb"]["min_vehicles"]

    per_hour = lf.group_by("time").agg(pl.len().alias("cells")).collect().sort("time").to_pandas()
    per_hour = per_hour.set_index("time").reindex(hours, fill_value=0)
    distinct_cells = lf.select(pl.col("geohash").n_unique()).collect().item()
    median_cells = float(np.median(per_hour["cells"][per_hour["cells"] > 0]))
    outage = per_hour["cells"] < 0.5 * median_cells
    # "regular" cells report in at least half of the valid hours; a few glitch hours
    # (e.g. 2021-06-22) contain thousands of one-off geohashes that would inflate counts
    n_valid = int((~outage).sum())
    cell_hours = lf.group_by("geohash").agg(pl.len().alias("n")).collect()
    all_cells = int((cell_hours["n"] >= 0.5 * n_valid).sum())

    monthly = (lf.group_by(pl.col("time").dt.strftime("%Y-%m").alias("month"))
                 .agg(pl.len().alias("rows"), pl.col("geohash").n_unique().alias("cells"),
                      pl.col("time").n_unique().alias("hours"),
                      (pl.col("vehicles") < n_vmin).mean().alias("share_low_vehicles"),
                      pl.col("speed").mean().alias("mean_speed"))
                 .collect().sort("month").to_pandas())
    monthly["hours_expected"] = monthly["month"].map(
        lambda m: pd.Period(m).days_in_month * 24)
    monthly["cell_hour_coverage"] = monthly["rows"] / (all_cells * monthly["hours_expected"])
    monthly["outage_hours"] = monthly["month"].map(
        outage.groupby(outage.index.strftime("%Y-%m")).sum()).fillna(0).astype(int)
    monthly.to_csv(P["metrics"] / "eda_monthly.csv", index=False)

    veh = (lf.group_by(pl.col("time").dt.hour().alias("hour"))
             .agg((pl.col("vehicles") < n_vmin).mean().alias("share_low_vehicles"),
                  pl.col("vehicles").median().alias("median_vehicles"))
             .collect().sort("hour").to_pandas())
    veh_q = lf.select([pl.col("vehicles").quantile(q).alias(f"q{int(q*100)}")
                       for q in (0.05, 0.25, 0.5, 0.75, 0.95)]).collect().to_pandas()

    # time-zone check: weekday (Mon-Fri, non-holiday) hourly mean speed over all cells
    days = pd.Series(hours.normalize().unique())
    cal = calendar_features(pd.DatetimeIndex(days))
    holidays = set(pd.DatetimeIndex(days)[cal["is_holiday"].to_numpy() == 1])
    prof = (lf.filter(pl.col("time").dt.weekday() <= 5)
              .with_columns(pl.col("time").dt.date().alias("d"))
              .filter(~pl.col("d").is_in([h.date() for h in holidays]))
              .group_by(pl.col("time").dt.hour().alias("hour"))
              .agg(pl.col("speed").mean().alias("speed"), pl.col("vehicles").mean().alias("vehicles"))
              .collect().sort("hour").to_pandas())
    am = prof[(prof.hour >= 5) & (prof.hour <= 12)].sort_values("speed").iloc[0]
    pm = prof[(prof.hour >= 13) & (prof.hour <= 22)].sort_values("speed").iloc[0]
    prof.to_csv(P["metrics"] / "eda_weekday_hour_profile.csv", index=False)

    # weekday x hour heatmap of mean speed (polars weekday: 1 = Mon)
    heat = (lf.group_by(pl.col("time").dt.weekday().alias("dow"), pl.col("time").dt.hour().alias("hour"))
              .agg(pl.col("speed").mean()).collect().to_pandas()
              .pivot(index="dow", columns="hour", values="speed").sort_index())
    heat.to_csv(P["metrics"] / "eda_weekday_hour_heat.csv")
    draw_eda(P, all_cells)

    summary = {
        "cells_regular": int(all_cells),
        "cells_distinct_any": int(distinct_cells),
        "hours_expected": int(len(hours)),
        "hours_present": int((per_hour["cells"] > 0).sum()),
        "median_cells_per_hour": median_cells,
        "outage_hours_lt50pct": int(outage.sum()),
        "share_low_vehicles_all": float((lf.select((pl.col("vehicles") < n_vmin).mean()).collect().item())),
        "share_low_vehicles_03h": float(veh.loc[veh.hour == 3, "share_low_vehicles"].iloc[0]),
        "vehicles_quantiles": veh_q.iloc[0].to_dict(),
        "am_min_speed_hour": int(am.hour), "pm_min_speed_hour": int(pm.hour),
        "night_speed_max": float(prof[(prof.hour >= 1) & (prof.hour <= 5)].speed.max()),
        "am_min_speed": float(am.speed), "pm_min_speed": float(pm.speed),
    }
    (P["metrics"] / "eda_summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))
    print(monthly[["month", "cells", "hours", "cell_hour_coverage", "outage_hours",
                   "share_low_vehicles"]].to_string(index=False))
    return summary


def draw_eda(P: dict, n_cells: int | None = None) -> None:
    """EDA figures from the saved EDA tables (no twin axes: speed and vehicles get own panels)."""
    from ftr.viz import style
    import matplotlib.pyplot as plt

    style.apply()
    prof = pd.read_csv(P["metrics"] / "eda_weekday_hour_profile.csv")
    heat = pd.read_csv(P["metrics"] / "eda_weekday_hour_heat.csv", index_col=0)
    monthly = pd.read_csv(P["metrics"] / "eda_monthly.csv")
    blue = style.METHOD_COLOURS["histavg"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, col, ylab, title in [(axes[0], "speed", "Mean speed (km/h)", "Weekday mean speed"),
                                 (axes[1], "vehicles", "Vehicles per cell-hour", "Weekday mean vehicle count")]:
        ax.plot(prof.hour, prof[col], color=blue)
        ax.set(xlabel="Hour of day (Europe/Istanbul)", ylabel=ylab, title=title, xticks=range(0, 24, 3))
    lo = prof.loc[prof.speed.idxmin()]
    axes[0].plot([lo.hour], [lo.speed], "o", ms=6, color=blue, mec="white", mew=2)
    axes[0].annotate(f"{lo.speed:.1f} km/h at {int(lo.hour):02d}:00", (lo.hour, lo.speed),
                     xytext=(-10, 0), textcoords="offset points", ha="right", va="center", color=style.INK, fontsize=8)
    ax = axes[2]
    im = ax.imshow(heat.to_numpy(), aspect="auto", cmap=style.SEQ)
    ax.set(yticks=range(7), yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
           xticks=range(0, 24, 3), xlabel="Hour of day", title="Mean speed by weekday and hour")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="km/h")
    fig.tight_layout()
    _savefig(fig, P["figures"] / "eda_speed_profile")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(range(len(monthly)), monthly["cell_hour_coverage"] * 100, color=blue, marker="o", ms=4,
            mec="white", mew=1.5)
    ticks = [i for i, m in enumerate(monthly["month"]) if m.endswith(("-01", "-07"))]
    ax.set_xticks(ticks, [monthly["month"][i] for i in ticks])
    worst = monthly["cell_hour_coverage"].idxmin()
    ax.annotate(f"{monthly['month'][worst]}: {monthly['cell_hour_coverage'][worst]:.0%}",
                (worst, monthly["cell_hour_coverage"][worst] * 100), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=8, color=style.INK)
    title = "Monthly cell-hour coverage" + (f" over {n_cells:,} regular cells" if n_cells else "")
    ax.set(ylabel="Coverage (%)", title=title, ylim=(0, 100))
    fig.tight_layout()
    _savefig(fig, P["figures"] / "eda_monthly_coverage")
    plt.close(fig)


def step_figures(cfg: dict) -> None:
    """Redraw all data figures from saved tables (EDA, cell map, week heatmap)."""
    P = _paths(cfg)
    summ = json.loads((P["metrics"] / "eda_summary.json").read_text("utf-8"))
    draw_eda(P, summ.get("cells_regular"))
    stats = pd.read_csv(P["metrics"] / "eda_cell_coverage.csv")
    _plot_cells(cfg, stats, P)
    from ftr.data.dataset import load_tensors
    t = load_tensors(P["processed"])
    _plot_speed_heatmap(t.times, t.speed, t.cells, P)


# ---------------------------------------------------------------- step 3: region selection

def step_select(cfg: dict) -> pd.DataFrame:
    P = _paths(cfg)
    reg = cfg["region"]
    bb = reg["bbox"]
    hours = _hours(cfg)
    lf = scan(cfg)

    per_hour = lf.group_by("time").agg(pl.len().alias("n")).collect().to_pandas().set_index("time")
    per_hour = per_hour.reindex(hours, fill_value=0)["n"]
    med = float(np.median(per_hour[per_hour > 0]))
    valid_hours = per_hour[per_hour >= 0.5 * med].index
    n_valid = len(valid_hours)

    valid = pl.LazyFrame({"time": pl.Series(valid_hours.to_numpy()).cast(pl.Datetime("us"))})
    stats = (lf.join(valid, on="time", how="semi")
               .group_by("geohash")
               .agg(pl.len().alias("hours"), pl.col("lat").mean(), pl.col("lon").mean(),
                    pl.col("speed").mean().alias("mean_speed"),
                    pl.col("vehicles").median().alias("median_vehicles"))
               .collect().to_pandas())
    stats["coverage"] = stats["hours"] / n_valid
    centres = gh.cell_centres(stats["geohash"])
    stats["lat_c"], stats["lon_c"] = centres[:, 0], centres[:, 1]
    in_box = (stats.lat_c.between(bb["lat_min"], bb["lat_max"])
              & stats.lon_c.between(bb["lon_min"], bb["lon_max"]))
    dense = in_box & (stats.coverage >= reg["min_cell_coverage"])
    comp = gh.largest_component(stats.loc[dense, "geohash"].tolist())
    sel = stats[stats.geohash.isin(comp)].sort_values("geohash").reset_index(drop=True)
    lo, hi = reg["target_cells"]
    print(f"valid hours {n_valid}/{len(hours)}; cells in bbox {int(in_box.sum())}, "
          f"coverage >= {reg['min_cell_coverage']:.0%}: {int(dense.sum())}, "
          f"largest connected component: {len(sel)} (target {lo}-{hi})")
    if not lo <= len(sel) <= hi:
        print(f"WARNING: {len(sel)} cells is outside the target range; adjust region.bbox in the config")
    out = sel[["geohash", "lat_c", "lon_c", "lat", "lon", "coverage", "hours", "mean_speed",
               "median_vehicles"]].rename(columns={"lat": "lat_data", "lon": "lon_data",
                                                   "lat_c": "lat", "lon_c": "lon"})
    out.to_csv(P["processed"] / "cells.csv", index=False)
    stats.assign(in_box=in_box, dense=dense, selected=stats.geohash.isin(comp)).to_csv(
        P["metrics"] / "eda_cell_coverage.csv", index=False)
    _plot_cells(cfg, stats.assign(in_box=in_box, selected=stats.geohash.isin(comp)), P)
    return out


def _plot_cells(cfg: dict, stats: pd.DataFrame, P: dict) -> None:
    import folium
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from ftr.viz import style

    style.apply()
    bb = cfg["region"]["bbox"]
    regular = stats[(stats.coverage >= 0.5) | stats.selected]  # drop one-off glitch geohashes
    sel = regular[regular.selected]
    norm = plt.Normalize(sel.mean_speed.quantile(0.02), sel.mean_speed.quantile(0.98))
    cmap = style.SEQ
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    for k, ax in enumerate(axes):
        for _, r in regular.iterrows():
            a, b, c, d = gh.decode_bbox(r.geohash)
            fc = cmap(norm(r.mean_speed)) if r.selected else "#e7e7e7"
            ax.add_patch(Rectangle((c, a), d - c, b - a, fc=fc, ec="white", lw=0.3 if k else 0.1))
        ax.add_patch(Rectangle((bb["lon_min"], bb["lat_min"]), bb["lon_max"] - bb["lon_min"],
                               bb["lat_max"] - bb["lat_min"], fill=False, ec=style.INK_2, lw=1))
        ax.set_aspect(1 / np.cos(np.deg2rad(41.0)))
        ax.grid(False)
        ax.set(xlabel="Longitude", ylabel="Latitude" if k == 0 else None)
    axes[0].set(xlim=(regular.lon_c.min() - 0.02, regular.lon_c.max() + 0.02),
                ylim=(regular.lat_c.min() - 0.02, regular.lat_c.max() + 0.02),
                title=f"{len(regular):,} regularly reporting cells (grey), study region boxed")
    axes[1].set(xlim=(bb["lon_min"] - 0.005, bb["lon_max"] + 0.005),
                ylim=(bb["lat_min"] - 0.005, bb["lat_max"] + 0.005),
                title=f"Selected core region: {len(sel)} geohash-6 cells")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=axes[1], label="Mean speed (km/h)", shrink=0.85)
    fig.tight_layout()
    _savefig(fig, P["figures"] / "cells_map")
    plt.close(fig)

    m = folium.Map(location=[(bb["lat_min"] + bb["lat_max"]) / 2, (bb["lon_min"] + bb["lon_max"]) / 2],
                   zoom_start=12, tiles="CartoDB positron")
    for _, r in sel.iterrows():
        a, b, c, d = gh.decode_bbox(r.geohash)
        col = matplotlib.colors.to_hex(cmap(norm(r.mean_speed)))
        folium.Rectangle([[a, c], [b, d]], color=col, weight=0.5, fill=True, fill_opacity=0.5,
                         tooltip=f"{r.geohash}: {r.mean_speed:.1f} km/h, coverage {r.coverage:.1%}").add_to(m)
    m.save(str(P["figures"] / "cells_map.html"))


# ---------------------------------------------------------------- step 4: tensors

def weather_features(cfg: dict, hours: pd.DatetimeIndex, train_end: str) -> pd.DataFrame:
    raw = cfg["paths"]["raw"]
    parts = []
    for pt in cfg["weather"]["points"]:
        w = pd.read_csv(raw / f"weather_{pt['name']}.csv", parse_dates=["time"]).set_index("time")
        w = w.reindex(hours).interpolate(limit=6).ffill().bfill()
        for col in ("precipitation", "rain", "snowfall"):
            if col in w:
                w[col] = np.log1p(w[col].clip(lower=0))
        parts.append(w.add_prefix(f"{pt['name']}_"))
    W = pd.concat(parts, axis=1)
    tr = W.index <= pd.Timestamp(train_end) + pd.Timedelta(hours=23)
    mu, sd = W[tr].mean(), W[tr].std().replace(0, 1)
    return (W - mu) / sd


def step_tensors(cfg: dict) -> dict:
    P = _paths(cfg)
    cells = pd.read_csv(P["processed"] / "cells.csv")
    idx = {g: i for i, g in enumerate(cells.geohash)}
    hours = _hours(cfg)
    T, N = len(hours), len(cells)
    t_index = pd.Series(np.arange(T), index=hours)

    df = (scan(cfg).filter(pl.col("geohash").is_in(list(idx)))
            .select("time", "geohash", "speed", "vehicles").collect().to_pandas())
    ti = t_index.reindex(df["time"]).to_numpy()
    ci = df["geohash"].map(idx).to_numpy()
    ok = ~np.isnan(ti)
    ti, ci = ti[ok].astype(np.int64), ci[ok].astype(np.int64)

    speed = np.full((T, N), np.nan, dtype=np.float32)
    count = np.full((T, N), np.nan, dtype=np.float32)
    speed[ti, ci] = df["speed"].to_numpy(np.float32)[ok]
    count[ti, ci] = df["vehicles"].to_numpy(np.float32)[ok]

    vmax = cfg["ibb"].get("max_speed_kmh", 150)
    implausible = speed > vmax
    speed[implausible] = np.nan
    count[implausible] = np.nan

    observed = ~np.isnan(speed)
    hour_cov = observed.mean(axis=1)
    bad_hours = hour_cov < cfg["ibb"]["min_hour_coverage"]
    speed[bad_hours] = np.nan
    count[bad_hours] = np.nan
    observed = ~np.isnan(speed)
    mask = observed & (count >= cfg["ibb"]["min_vehicles"])

    train_end = cfg["split"]["train"][1]
    cal = calendar_features(hours)[CAL_COLS]
    W = weather_features(cfg, hours, train_end)
    glob = pd.concat([cal, W], axis=1)
    adj = gh.adjacency(cells.geohash.tolist())

    np.savez_compressed(
        P["processed"] / "tensors.npz",
        times=hours.to_numpy().astype("datetime64[s]"), speed=speed, count=count, mask=mask,
        glob=glob.to_numpy(np.float32), glob_names=np.array(glob.columns, dtype=str), adj=adj,
    )
    info = {
        "T": T, "N": N, "F": glob.shape[1],
        "observed_share": float(observed.mean()),
        "loss_mask_share": float(mask.mean()),
        "bad_hours": int(bad_hours.sum()),
        "implausible_speeds": int(implausible.sum()),
        "adj_edges": int(adj.sum() // 2),
        "mean_degree": float(adj.sum(axis=1).mean()),
        "glob_features": list(glob.columns),
    }
    (P["metrics"] / "eda_tensors.json").write_text(json.dumps(info, indent=2), "utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "glob_features"}, indent=2))
    _plot_speed_heatmap(hours, speed, cells, P)
    return info


def _plot_speed_heatmap(hours: pd.DatetimeIndex, speed: np.ndarray, cells: pd.DataFrame, P: dict) -> None:
    import matplotlib.pyplot as plt

    from ftr.viz import style

    style.apply()
    sel = (hours >= "2025-01-06") & (hours < "2025-01-13")  # one test week, Mon-Sun
    if sel.sum() == 0:
        sel = slice(-168, None)
    order = np.argsort(cells["lon"].to_numpy())
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.grid(False)
    im = ax.imshow(speed[sel][:, order].T, aspect="auto", cmap=style.SEQ, vmin=10, vmax=90,
                   interpolation="nearest")
    hs = hours[sel]
    ticks = np.arange(0, len(hs), 24)
    ax.set_xticks(ticks, [hs[i].strftime("%a %d %b") for i in ticks], fontsize=8)
    ax.set(ylabel="Cell (sorted west to east)", title="Hourly mean speed, 6-12 Jan 2025 (white = missing)")
    fig.colorbar(im, ax=ax, label="km/h")
    fig.tight_layout()
    _savefig(fig, P["figures"] / "speed_heatmap_week")
    plt.close(fig)


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["parquet", "eda", "select", "tensors", "figures", "all"])
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    steps = ["parquet", "eda", "select", "tensors"] if args.step == "all" else [args.step]
    for s in steps:
        print(f"== {s}")
        {"parquet": step_parquet, "eda": step_eda, "select": step_select, "tensors": step_tensors,
         "figures": step_figures}[s](cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
