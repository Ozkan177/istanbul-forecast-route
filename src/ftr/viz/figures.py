"""Result figures for the paper, drawn only from saved predictions and metric tables.

    .venv\\Scripts\\python -m ftr.viz.figures --models histavg lgbm lstm gwnet

Writes PNG (300 dpi) and PDF to outputs/figures/:
  mae_by_hour        test MAE per hour of day, one line per model
  speed_profiles     region-mean observed vs predicted speed for a test weekday and 1 Jan
  regret_cdf         distribution of routing regret per method (regret_queries.csv)
  forecast_vs_regret test MAE against mean routing regret, one dot per method
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ftr.config import load_config
from ftr.data.dataset import load_tensors
from ftr.models.baselines import target_index
from ftr.viz import style


def load_pred(out: Path, model: str, split: str = "test") -> tuple[np.ndarray, np.ndarray]:
    z = np.load(out / "preds" / f"{model}_{split}.npz")
    return z["pred"], z["idx"]


def mae_by_hour(t, out: Path, models: list[str]) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    last = {}
    for m in models:
        pred, idx = load_pred(out, m)
        j = target_index(idx)
        y = t.speed[j]
        mask = t.mask[j] & ~np.isnan(y)
        err = np.where(mask, np.abs(pred - y), np.nan)
        hour = t.times.hour.to_numpy()[j]
        mae = [np.nanmean(err[hour == h]) for h in range(24)]
        ax.plot(range(24), mae, color=style.colour(m), label=style.label(m))
        last[m] = mae[-1]
    ax.set(xlabel="Hour of target day", ylabel="MAE (km/h)", title="Test MAE by hour of day (January 2025)",
           xticks=range(0, 24, 3), xlim=(0, 23))
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower center", ncols=min(len(models), 4))  # the band below the curves is empty
    style.save(fig, out / "figures" / "mae_by_hour")


def speed_profiles(t, out: Path, models: list[str], weekday: str = "2025-01-09") -> None:
    import matplotlib.pyplot as plt

    days = [(pd.Timestamp(weekday), f"{pd.Timestamp(weekday):%a %d %b %Y}"),
            (pd.Timestamp("2025-01-01"), "Wed 01 Jan 2025 (New Year, holiday)")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, (day, title) in zip(axes, days):
        i0 = t.times.get_loc(day)
        y = np.where(t.mask[i0:i0 + 24], t.speed[i0:i0 + 24], np.nan)
        keep = ~np.isnan(y)
        ax.plot(range(24), np.nanmean(y, axis=1), color=style.INK, label="Observed")
        for m in models:
            pred, idx = load_pred(out, m)
            k = np.flatnonzero(t.times[idx + 24] == day)
            if len(k) == 0:
                continue
            p = np.where(keep, pred[k[0]], np.nan)
            ax.plot(range(24), np.nanmean(p, axis=1), color=style.colour(m), label=style.label(m))
        ax.set(title=title, xlabel="Hour of day", xticks=range(0, 24, 3), xlim=(0, 23))
    axes[0].set_ylabel("Mean speed over cells (km/h)")
    axes[1].legend(loc="lower right")  # holiday panel: evening speeds stay high, corner is free
    style.save(fig, out / "figures" / "speed_profiles")


def regret_cdf(out: Path, methods: list[str], name: str = "regret") -> None:
    import matplotlib.pyplot as plt

    res = pd.read_csv(out / "metrics" / f"{name}_queries.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    order = [m for m in methods if m in set(res.method)]
    xmax = float(res[res.method.isin(order)].regret_s.quantile(0.99) / 60)
    for m in order:
        r = np.sort(res.loc[res.method == m, "regret_s"].to_numpy() / 60)
        ax.step(np.concatenate([[0], r]), np.linspace(0, 1, len(r) + 1), where="post",
                color=style.colour(m), label=f"{style.label(m)} (mean {r.mean() * 60:.0f} s)")
    ax.set(xlabel="Regret (minutes lost vs oracle route)", ylabel="Share of trips",
           title=f"Routing regret on {res['query'].nunique():,} test trips", xlim=(0, max(xmax, 0.5)), ylim=(0, 1.01))
    ax.legend(loc="lower right")
    style.save(fig, out / "figures" / f"{name}_cdf")


def forecast_vs_regret(out: Path, methods: list[str]) -> None:
    """Dot plot, one row per method and one panel per metric (each with its own log axis)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    fc = pd.read_csv(out / "metrics" / "forecast_all.csv")
    fc = fc[(fc.split == "test") & (fc.slice == "all")].set_index("model")["mae"]
    rg = pd.read_csv(out / "metrics" / "regret.csv").set_index("method")
    ms = [m for m in methods if m in fc.index and m in rg.index]
    ms = sorted(ms, key=lambda m: -fc[m])  # worst at the top
    panels = [("Test forecast MAE (km/h)", fc, [2.5, 3, 4, 6, 10, 15]),
              ("Mean ETA error (s)", rg["mean_eta_err_s"], [50, 100, 200, 500]),
              ("Mean routing regret (s)", rg["mean_regret_s"], [5, 10, 20, 40])]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
    for ax, (title, ser, ticks) in zip(axes, panels):
        for k, m in enumerate(ms):
            ax.plot([ser[m]], [k], "o", ms=8, color=style.colour(m), mec="white", mew=2)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticklabels([f"{x:g}" for x in ticks])
        lo, hi = min(ser[m] for m in ms), max(ser[m] for m in ms)
        ax.set_xlim(lo / 1.25, hi * 1.25)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(ms)), [style.label(m) for m in ms])
    axes[0].set_ylim(-0.6, len(ms) - 0.4)
    fig.suptitle("Better forecasts cut ETA error; route choice changes only for large errors",
                 fontsize=10, color=style.INK, y=1.02)
    fig.tight_layout()
    style.save(fig, out / "figures" / "forecast_vs_regret")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="+", default=["histavg", "lgbm", "lstm", "gwnet"])
    ap.add_argument("--routing", nargs="+", default=["freeflow", "snaive", "histavg", "lgbm", "lstm", "gwnet"])
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["outputs"])
    style.apply()
    t = load_tensors(cfg["paths"]["processed"])
    models = [m for m in args.models if (out / "preds" / f"{m}_test.npz").exists()]
    mae_by_hour(t, out, models)
    speed_profiles(t, out, models)
    if (out / "metrics" / "regret_queries.csv").exists():
        regret_cdf(out, args.routing)
    if (out / "metrics" / "forecast_all.csv").exists() and (out / "metrics" / "regret.csv").exists():
        forecast_vs_regret(out, args.routing)
    print("figures written to", out / "figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
