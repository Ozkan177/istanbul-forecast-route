"""Paired bootstrap confidence intervals of each method against a reference method.

    .venv\\Scripts\\python -m ftr.stats --reference histavg

Forecast MAE: per-test-day MAE differences, resampling days (the unit that shares
weather and calendar). Regret and ETA error: per-query differences on the same OD pairs,
also resampling whole days with all their queries, because trips on one day share the same
forecast and traffic and are not independent. 95% percentile intervals from 10,000 resamples.
Negative = better than the reference. Results: outputs/metrics/paired_ci.csv.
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


def day_mae(t, out: Path, model: str) -> pd.Series:
    z = np.load(out / "preds" / f"{model}_test.npz")
    pred, idx = z["pred"], z["idx"]
    j = target_index(idx)
    y = t.speed[j]
    m = t.mask[j] & ~np.isnan(y)
    err = np.where(m, np.abs(pred - y), 0.0).sum(axis=(1, 2))
    n = m.sum(axis=(1, 2))
    return pd.Series(err / np.maximum(n, 1), index=t.times[idx + 24])


def boot(diff: np.ndarray, rng: np.random.Generator, n: int = 10_000) -> tuple[float, float, float]:
    k = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[k].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_days(diff: np.ndarray, day: np.ndarray, rng: np.random.Generator,
              n: int = 10_000) -> tuple[float, float, float]:
    """Mean of diff with a cluster bootstrap: draw days with replacement, keep all their trips."""
    g = pd.DataFrame({"d": diff, "day": day}).groupby("day")["d"].agg(["sum", "count"])
    total, count = g["sum"].to_numpy(), g["count"].to_numpy()
    k = rng.integers(0, len(g), size=(n, len(g)))
    means = total[k].sum(axis=1) / count[k].sum(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--reference", default="histavg")
    ap.add_argument("--models", nargs="+", default=["lgbm", "lstm", "gwnet", "snaive", "freeflow"])
    ap.add_argument("--regret", default="regret", help="name of the regret run")
    ap.add_argument("--out", default="paired_ci", help="output table name in outputs/metrics")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["outputs"])
    rng = np.random.default_rng(cfg["seed"])
    t = load_tensors(cfg["paths"]["processed"])
    rows = []
    ref = day_mae(t, out, args.reference)
    for m in args.models:
        if not (out / "preds" / f"{m}_test.npz").exists():
            continue
        d = (day_mae(t, out, m) - ref).to_numpy()
        est, lo, hi = boot(d, rng)
        rows.append({"metric": "test MAE per day (km/h)", "model": m, "reference": args.reference,
                     "units": len(d), "days": len(d), "mean_diff": est, "ci_low": lo, "ci_high": hi,
                     "better_share": float((d < 0).mean())})
    res = pd.read_csv(out / "metrics" / f"{args.regret}_queries.csv")
    day = res.drop_duplicates("query").set_index("query")["day"]
    for col, label in [("regret_s", "regret"), ("eta_err_s", "ETA error")]:
        piv = res.pivot_table(index="query", columns="method", values=col)
        for m in args.models:
            if m not in piv.columns or args.reference not in piv.columns:
                continue
            d = (piv[m] - piv[args.reference]).to_numpy()
            est, lo, hi = boot_days(d, day.loc[piv.index].to_numpy(), rng)
            rows.append({"metric": f"{label} per query (s), {args.regret}", "model": m,
                         "reference": args.reference, "units": len(d), "days": day.nunique(),
                         "mean_diff": est, "ci_low": lo,
                         "ci_high": hi, "better_share": float((d < 0).mean())})
    out_df = pd.DataFrame(rows)
    out_df["significant"] = (out_df.ci_high < 0) | (out_df.ci_low > 0)
    path = out / "metrics" / f"{args.out}.csv"
    out_df.to_csv(path, index=False, float_format="%.4f")
    print(out_df.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
