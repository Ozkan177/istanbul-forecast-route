"""Result figures for the paper, drawn only from saved predictions and metric tables.

    .venv\\Scripts\\python -m ftr.viz.figures --models histavg lgbm lstm gwnet

Writes PNG (300 dpi) and PDF to outputs/figures/:
  mae_by_hour        test MAE per hour of day, one line per model
  speed_profiles     region-mean observed vs predicted speed for a test weekday and 1 Jan
  regret_cdf         distribution of routing regret per method (regret_queries.csv)
  forecast_vs_regret test MAE against mean routing regret, one dot per method
  eta_regret_ci      change in ETA error and regret against the historical average, with 95% CIs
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

    fig, ax = plt.subplots(figsize=(3.5, 2.15))  # one IEEE column, so font sizes are true
    for m in models:
        pred, idx = load_pred(out, m)
        j = target_index(idx)
        y = t.speed[j]
        mask = t.mask[j] & ~np.isnan(y)
        err = np.where(mask, np.abs(pred - y), np.nan)
        hour = t.times.hour.to_numpy()[j]
        mae = [np.nanmean(err[hour == h]) for h in range(24)]
        ax.plot(range(24), mae, color=style.colour(m), label=style.label(m), lw=1.4)
    ax.set(xlabel="Hour of the target day", ylabel="Test MAE (km/h)", xticks=range(0, 24, 3), xlim=(0, 23),
           ylim=(1.8, 3.6), yticks=[2.0, 2.5, 3.0, 3.5])
    ax.legend(loc="upper center", bbox_to_anchor=(0.46, -0.24), ncols=4, handlelength=1.2,
              columnspacing=1.0, handletextpad=0.4)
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
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.75), sharey=True)  # both IEEE columns
    for ax, (title, ser, ticks) in zip(axes, panels):
        for k, m in enumerate(ms):
            ax.plot([ser[m]], [k], "o", ms=7, color=style.colour(m), mec="white", mew=1)
            ax.annotate(f"{ser[m]:.2f}" if title.endswith("(km/h)") else f"{ser[m]:.1f}" if ser[m] < 50 else f"{ser[m]:.0f}",
                        (ser[m], k), xytext=(-6, 0) if k == 0 else (6, 0), textcoords="offset points", va="center",
                        ha="right" if k == 0 else "left", fontsize=7.5, color=style.INK_2)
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
    fig.tight_layout()  # no suptitle: the paper caption and the slide title carry the message
    style.save(fig, out / "figures" / "forecast_vs_regret")


def eta_regret_ci(out: Path, methods: tuple[str, ...] = ("gwnet", "lstm", "lgbm")) -> None:
    """Change in ETA error and regret against the historical average, with 95% intervals.

    Both panels share one scale in seconds: the point is how much smaller the regret change is.
    """
    import matplotlib.pyplot as plt

    ci = pd.read_csv(out / "metrics" / "paired_ci.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.25), sharex=True, sharey=True)
    for ax, key, title in zip(axes, ("ETA error", "regret"), ("ETA error", "Routing regret")):
        d = ci[ci.metric.str.startswith(key)].set_index("model")
        ax.axvline(0, color=style.INK_2, lw=0.8, zorder=1)
        for k, m in enumerate(methods):
            r = d.loc[m]
            ax.plot([r.ci_low, r.ci_high], [k, k], color=style.colour(m), lw=1.8, zorder=2)
            ax.plot([r.mean_diff], [k], "o", ms=5, color=style.colour(m), mec="white", mew=0.8, zorder=3)
            ax.annotate(f"{r.mean_diff:.1f}".replace("-", "\u2212"), (r.ci_low, k), xytext=(-3, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=7.5, color=style.INK)
        ax.set_title(title, fontsize=8.5, pad=3)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("change (s per trip)", fontsize=8, labelpad=2)
    axes[0].set(xlim=(-34, 5), xticks=[-20, -10, 0], ylim=(-0.5, len(methods) - 0.5))
    axes[0].set_yticks(range(len(methods)), [style.label(m) for m in methods])
    fig.tight_layout(pad=0.2, w_pad=0.8)
    style.save(fig, out / "figures" / "eta_regret_ci")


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
    if (out / "metrics" / "paired_ci.csv").exists():
        eta_regret_ci(out)
    if (out / "metrics" / "regret_queries.csv").exists():
        regret_cdf(out, args.routing)
    if (out / "metrics" / "forecast_all.csv").exists() and (out / "metrics" / "regret.csv").exists():
        forecast_vs_regret(out, args.routing)
    print("figures written to", out / "figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
