"""Forecast evaluation: MAE / RMSE / MAPE overall, at peak hours and on holidays.

    .venv\\Scripts\\python -m ftr.forecast_eval --models freeflow histavg snaive lgbm

Ground truth is the observed, non-noisy cell-hour speed (``mask``). Writes
``outputs/metrics/forecast_baselines.csv`` (one row per model x split x slice),
``forecast_baselines_by_hour.csv`` (MAE per hour of day) and the predictions to
``outputs/preds/<model>_<split>.npz`` for the routing pipeline.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ftr.config import load_config, set_seed
from ftr.data.dataset import Tensors, load_tensors, split_indices
from ftr.models.baselines import FreeFlow, HistoricalAverage, SeasonalNaive, target_index

PEAK_HOURS = (7, 8, 9, 17, 18, 19)  # 07-10 and 17-20
MAPE_MIN_SPEED = 5.0  # km/h; avoids dividing by near-zero speeds


def truth(t: Tensors, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    j = target_index(idx)
    y = t.speed[j]
    m = t.mask[j] & ~np.isnan(y)
    return y, m, j


def scores(pred: np.ndarray, y: np.ndarray, m: np.ndarray) -> dict[str, float]:
    m = m & ~np.isnan(pred)
    e = (pred - y)[m]
    if e.size == 0:
        return {"mae": np.nan, "rmse": np.nan, "mape": np.nan, "n": 0}
    mm = m & (y >= MAPE_MIN_SPEED)
    mape = float(np.mean(np.abs((pred - y)[mm]) / y[mm]) * 100)
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mape": mape, "n": int(e.size)}


def evaluate(model: str, split: str, pred: np.ndarray, t: Tensors, idx: np.ndarray) -> list[dict]:
    y, m, j = truth(t, idx)
    hour = t.times.hour.to_numpy()[j][:, :, None]
    hol = (t.glob[j, t.glob_names.index("is_holiday")] > 0.5)[:, :, None]
    slices = {"all": m, "peak": m & np.isin(hour, PEAK_HOURS), "offpeak": m & ~np.isin(hour, PEAK_HOURS),
              "holiday": m & hol, "non_holiday": m & ~hol}
    rows = []
    for name, sm in slices.items():
        r = {"model": model, "split": split, "slice": name, "days": int(np.any(sm, axis=(1, 2)).sum())}
        r.update(scores(pred, y, sm))
        rows.append(r)
    return rows


def by_hour(model: str, split: str, pred: np.ndarray, t: Tensors, idx: np.ndarray) -> list[dict]:
    y, m, j = truth(t, idx)
    hour = t.times.hour.to_numpy()[j]
    rows = []
    for h in range(24):
        sm = m & (hour == h)[:, :, None]
        rows.append({"model": model, "split": split, "hour": h, **scores(pred, y, sm)})
    return rows


def save_preds(out: Path, model: str, split: str, pred: np.ndarray, t: Tensors, idx: np.ndarray) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{model}_{split}.npz", pred=pred.astype(np.float32), idx=np.asarray(idx),
                        tau=t.times[idx].to_numpy().astype("datetime64[s]"))


def combine(metrics_dir: Path, dl_models: list[str]) -> pd.DataFrame:
    """forecast_all.csv = baseline rows + the chosen deep-model rows of forecast_dl.csv."""
    base = pd.read_csv(metrics_dir / "forecast_baselines.csv")
    dl = pd.read_csv(metrics_dir / "forecast_dl.csv")
    dl = dl[dl["model"].isin(dl_models)][base.columns]
    allm = pd.concat([base, dl], ignore_index=True)
    allm.to_csv(metrics_dir / "forecast_all.csv", index=False, float_format="%.4f")
    return allm


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="+", default=["freeflow", "histavg", "snaive", "lgbm"])
    ap.add_argument("--combine", nargs="*", default=None, metavar="DL_MODEL",
                    help="only write forecast_all.csv from existing tables (e.g. --combine lstm gwnet)")
    ap.add_argument("--lgbm-subsample", type=float, default=0.5, help="share of training rows")
    ap.add_argument("--lgbm-rounds", type=int, default=None, help="cap boosting rounds (timing runs)")
    ap.add_argument("--out", default="forecast_baselines")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.combine is not None:
        allm = combine(cfg["paths"]["outputs"] / "metrics", args.combine)
        view = allm[allm["slice"].isin(["all", "peak", "holiday"])].pivot_table(
            index=["split", "model"], columns="slice", values="mae").round(3)
        print(view.to_string())
        return 0
    set_seed(cfg["seed"])
    t = load_tensors(cfg["paths"]["processed"])
    splits = split_indices(t, cfg)
    train_end = cfg["split"]["train"][1]
    metrics_dir = cfg["paths"]["outputs"] / "metrics"
    preds_dir = cfg["paths"]["outputs"] / "preds"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    ff = FreeFlow().fit(t, train_end)
    ha = HistoricalAverage().fit(t, train_end)
    models = {"freeflow": ff, "histavg": ha, "snaive": SeasonalNaive(ha).fit(t, train_end)}
    if "lgbm" in args.models:
        from ftr.models.lgbm import LightGBMForecaster

        tr = splits["train"][t.times[splits["train"]].hour == 0]  # one issue time per day
        lg = LightGBMForecaster(cfg["models"]["lgbm"], seed=cfg["seed"], row_subsample=args.lgbm_subsample)
        t0 = time.perf_counter()
        lg.fit(t, tr, splits["val"], ha, ff, max_rounds=args.lgbm_rounds)
        print(f"lgbm: {lg.n_train_rows:,} rows, {lg.booster.current_iteration()} rounds "
              f"(best {lg.booster.best_iteration}), fit {lg.fit_seconds:.0f}s, total {time.perf_counter() - t0:.0f}s")
        imp = pd.Series(lg.booster.feature_importance("gain"), index=lg.names).sort_values(ascending=False)
        imp.to_csv(metrics_dir / "lgbm_feature_importance.csv", header=["gain"])
        print("top features:", ", ".join(imp.index[:8]))
        models["lgbm"] = lg

    rows, hourly = [], []
    for name in args.models:
        mdl = models[name]
        for split in ("val", "test"):
            idx = splits[split]
            pred = mdl.predict(t, idx)
            rows += evaluate(name, split, pred, t, idx)
            hourly += by_hour(name, split, pred, t, idx)
            save_preds(preds_dir, name, split, pred, t, idx)
        if name == "snaive":
            print(f"snaive: {mdl.fallback_share:.1%} of test target hours fell back to histavg")

    res = pd.DataFrame(rows)
    res.to_csv(metrics_dir / f"{args.out}.csv", index=False, float_format="%.4f")
    pd.DataFrame(hourly).to_csv(metrics_dir / f"{args.out}_by_hour.csv", index=False, float_format="%.4f")
    view = res[res["slice"].isin(["all", "peak", "holiday"])].pivot_table(
        index=["split", "model"], columns="slice", values="mae").round(2)
    print(view.to_string())
    print(res[res["slice"] == "all"][["split", "model", "mae", "rmse", "mape", "n", "days"]]
          .round(2).to_string(index=False))

    if {"freeflow", "histavg"} <= set(args.models):
        a = res.query("slice == 'all' and model == 'histavg'").set_index("split")["mae"]
        b = res.query("slice == 'all' and model == 'freeflow'").set_index("split")["mae"]
        ok = bool((a < b).all())
        print(f"CHECK histavg < freeflow on val and test: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
