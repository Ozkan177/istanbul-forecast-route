"""Graph-free LightGBM baseline: one row per (issue day, target hour, cell).

Features use only speeds before the issue time (same-hour lags 2-7 days back, the last
24 h level and its deviation from the historical profile) plus target-day calendar and
weather, the cell's profile value and free-flow speed, and the cell id.
"""
from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np

from ftr.data.dataset import Tensors
from ftr.models.baselines import H, FreeFlow, HistoricalAverage, calendar_keys, target_index

CAL = ["is_weekend", "is_holiday", "is_bayram", "is_arife"]


def features(t: Tensors, idx: np.ndarray, ha: HistoricalAverage, ff: FreeFlow) -> tuple[np.ndarray, list[str]]:
    """Feature matrix [S * H * N, F] in (sample, hour, cell) order."""
    idx = np.asarray(idx)
    S, N = len(idx), t.speed.shape[1]
    j = target_index(idx)  # [S, H]
    dow, hour, _ = calendar_keys(t)
    cols: dict[str, np.ndarray] = {}

    def per_cell(a: np.ndarray) -> np.ndarray:  # [S, H] -> [S, H, N]
        return np.broadcast_to(a[:, :, None], (S, H, N))

    cols["cell"] = np.broadcast_to(np.arange(N)[None, None, :], (S, H, N))
    cols["hour"] = per_cell(hour[j])
    cols["dow"] = per_cell(dow[j])
    for name in CAL:
        cols[name] = per_cell(t.glob[j, t.glob_names.index(name)])
    for k, name in enumerate(t.glob_names):
        if name.startswith(("europe_", "asia_")):
            cols[name] = per_cell(t.glob[j, k])
    prof = ha.lookup(t, j)
    cols["histavg"] = prof
    cols["freeflow"] = np.broadcast_to(ff.ff[None, None, :], (S, H, N))
    for days in (2, 3, 4, 5, 6, 7):
        cols[f"lag_{days}d"] = t.speed[j - 24 * days]
    last = idx[:, None] - 24 + np.arange(24)[None, :]  # [S, 24] hours [i - 24, i)
    s_last = t.speed[last]  # [S, 24, N]
    with warnings.catch_warnings():  # all-NaN slices (outages) give NaN, which LightGBM handles
        warnings.simplefilter("ignore", RuntimeWarning)
        lvl = np.nanmean(s_last, axis=1)
        dev = np.nanmean(s_last - ha.lookup(t, last), axis=1)
    cols["last24_mean"] = np.broadcast_to(lvl[:, None, :], (S, H, N))
    cols["last24_dev"] = np.broadcast_to(dev[:, None, :], (S, H, N))
    cols["last_obs"] = np.broadcast_to(t.speed[idx - 1][:, None, :], (S, H, N))
    names = list(cols)
    X = np.empty((S * H * N, len(names)), dtype=np.float32)
    for c, name in enumerate(names):
        X[:, c] = np.asarray(cols[name], dtype=np.float32).reshape(-1)
    return X, names


def targets(t: Tensors, idx: np.ndarray) -> np.ndarray:
    j = target_index(idx)
    return np.where(t.mask[j], t.speed[j], np.nan).reshape(-1)


class LightGBMForecaster:
    name = "lgbm"

    def __init__(self, params: dict, seed: int = 42, row_subsample: float = 1.0):
        self.params = params
        self.seed = seed
        self.row_subsample = row_subsample

    def fit(self, t: Tensors, train_idx: np.ndarray, val_idx: np.ndarray,
            ha: HistoricalAverage, ff: FreeFlow, max_rounds: int | None = None) -> "LightGBMForecaster":
        self.ha, self.ff = ha, ff
        X, self.names = features(t, train_idx, ha, ff)
        y = targets(t, train_idx)
        keep = ~np.isnan(y)
        if self.row_subsample < 1.0:
            rng = np.random.default_rng(self.seed)
            keep &= rng.random(len(y)) < self.row_subsample
        X, y = X[keep], y[keep]
        Xv, _ = features(t, val_idx, ha, ff)
        yv = targets(t, val_idx)
        kv = ~np.isnan(yv)
        dtr = lgb.Dataset(X, y, feature_name=self.names, categorical_feature=["cell"], free_raw_data=True)
        dva = lgb.Dataset(Xv[kv], yv[kv], reference=dtr)
        p = {
            "objective": "regression_l1", "metric": "l1", "learning_rate": self.params["learning_rate"],
            "num_leaves": self.params["num_leaves"], "min_data_in_leaf": 200,
            "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1,
            "seed": self.seed, "verbose": -1, "num_threads": 0,
            "deterministic": True, "force_row_wise": True,  # same model on every rerun
        }
        rounds = max_rounds or self.params["n_estimators"]
        t0 = time.perf_counter()
        self.booster = lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva], valid_names=["val"],
                                 callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])
        self.fit_seconds = time.perf_counter() - t0
        self.n_train_rows = int(len(y))
        return self

    def predict(self, t: Tensors, idx: np.ndarray) -> np.ndarray:
        X, _ = features(t, idx, self.ha, self.ff)
        p = self.booster.predict(X, num_iteration=self.booster.best_iteration)
        return p.reshape(len(idx), H, -1).astype(np.float32)
