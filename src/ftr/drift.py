"""Does forecast error grow with the time since the end of training?

    .venv\\Scripts\\python -m ftr.drift --models histavg lgbm lstm gwnet

Splits the test days into weekly bins by days since the last training day and reports the
MAE per bin and model, plus the Pearson correlation between days-since-training and daily
MAE. Results: outputs/metrics/forecast_drift.csv (bins) and forecast_drift_corr.csv.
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

BIN_DAYS = 8  # four bins over the 31 test days


def daily_mae(t, out: Path, model: str) -> pd.Series:
    z = np.load(out / "preds" / f"{model}_test.npz")
    pred, idx = z["pred"], z["idx"]
    j = target_index(idx)
    y = t.speed[j]
    m = t.mask[j] & ~np.isnan(y)
    err = np.where(m, np.abs(pred - y), 0.0).sum(axis=(1, 2)) / np.maximum(m.sum(axis=(1, 2)), 1)
    return pd.Series(err, index=pd.DatetimeIndex(t.times[idx + 24]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="+", default=["histavg", "lgbm", "lstm", "gwnet"])
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["outputs"])
    t = load_tensors(cfg["paths"]["processed"])
    train_end = pd.Timestamp(cfg["split"]["train"][1])
    rows, corr = [], []
    for m in args.models:
        s = daily_mae(t, out, m)
        days = (s.index - train_end).days.to_numpy()
        first = days.min()
        b = (days - first) // BIN_DAYS
        b = np.minimum(b, b.max())
        for k in np.unique(b):
            sel = b == k
            rows.append({"model": m, "bin": int(k), "days_from": int(days[sel].min()), "days_to": int(days[sel].max()),
                         "first_day": str(s.index[sel].min().date()), "last_day": str(s.index[sel].max().date()),
                         "n_days": int(sel.sum()), "mae": float(s.to_numpy()[sel].mean())})
        corr.append({"model": m, "n_days": len(s), "pearson_r_days_vs_mae": float(np.corrcoef(days, s.to_numpy())[0, 1]),
                     "slope_kmh_per_week": float(np.polyfit(days, s.to_numpy(), 1)[0] * 7)})
    res, cr = pd.DataFrame(rows), pd.DataFrame(corr)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "metrics" / "forecast_drift.csv", index=False, float_format="%.4f")
    cr.to_csv(out / "metrics" / "forecast_drift_corr.csv", index=False, float_format="%.4f")
    print(res.pivot_table(index=["days_from", "days_to"], columns="model", values="mae").round(2).to_string())
    print(cr.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
