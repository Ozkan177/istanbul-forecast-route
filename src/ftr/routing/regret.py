"""Routing regret of forecasters on the test days.

    .venv\\Scripts\\python -m ftr.routing.regret --methods freeflow histavg snaive lgbm

For every random OD pair (straight line >= ``min_od_km``, both ends inside the selected
cells), test day and departure time (06:00-22:00):
  1. each method plans a TD-A* route with its own edge speeds for that day,
  2. the route is re-timed with the real speeds of the day,
  3. oracle = TD-A* route planned with the real speeds,
  regret = real time(method route) - real time(oracle route) >= 0,
  ETA error = |planned arrival - real arrival| of the method's route.
``freeflow`` routes on OSM edge speeds; the other methods turn their cell forecasts into
edge speeds with ``routing.speed_method`` (ratio by default). Real speeds use the observed
cell speeds of the day through the same mapping.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ftr.config import load_config
from ftr.data.cells import encode_many
from ftr.data.dataset import Tensors, load_tensors
from ftr.models.baselines import FreeFlow
from ftr.routing.graph import RoadNet, load_roadnet
from ftr.routing.mapping import edge_cell_shares
from ftr.routing.speeds import edge_speeds
from ftr.routing.tdastar import EARTH_R, Graph, SpeedTable, retime, td_astar


@dataclass
class Context:
    cfg: dict
    t: Tensors
    net: RoadNet
    g: Graph
    shares: object  # csr [E, N + 1]
    cell_ff: np.ndarray  # [N]
    node_in_region: np.ndarray  # [V] bool


def build_context(cfg: dict) -> Context:
    t = load_tensors(cfg["paths"]["processed"])
    net = load_roadnet(cfg)
    cells = t.cells["geohash"].tolist()
    cache = cfg["paths"]["interim"] / "edge_cell_shares.npz"
    if cache.exists():
        from scipy.sparse import load_npz
        shares = load_npz(cache)
        if shares.shape != (net.n_edges, len(cells) + 1):
            shares = None
    else:
        shares = None
    if shares is None:
        from scipy.sparse import save_npz
        shares = edge_cell_shares(net.geoms, cells, cfg["routing"]["sample_step_m"])
        save_npz(cache, shares)
    cell_ff = FreeFlow().fit(t, cfg["split"]["train"][1]).ff
    g = Graph(net.indptr, net.dst, net.length_m, net.lat, net.lon)
    in_region = np.isin(encode_many(net.lat, net.lon, 6), np.array(cells, dtype=object))
    return Context(cfg, t, net, g, shares, cell_ff, in_region)


def sample_queries(ctx: Context, n: int, min_km: float, hours: tuple[int, int], days: list[pd.Timestamp],
                   seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(ctx.node_in_region)
    lat, lon = np.radians(ctx.net.lat), np.radians(ctx.net.lon)
    rows = []
    while len(rows) < n:
        s, d = rng.choice(cand, 2, replace=False)
        a = (np.sin((lat[d] - lat[s]) / 2) ** 2
             + np.cos(lat[s]) * np.cos(lat[d]) * np.sin((lon[d] - lon[s]) / 2) ** 2)
        km = 2 * EARTH_R * np.arcsin(np.sqrt(a)) / 1000
        if km < min_km:
            continue
        day = days[rng.integers(len(days))]
        dep = rng.uniform(hours[0], hours[1]) * 3600
        rows.append({"src": int(s), "dst": int(d), "km": float(km), "day": day, "t0": float(dep)})
    q = pd.DataFrame(rows)
    q.index.name = "query"
    return q


def real_cell_speeds(t: Tensors, day: pd.Timestamp) -> np.ndarray:
    i = t.times.get_loc(day)
    return t.speed[i:i + 24]


def load_forecasts(cfg: dict, method: str, split: str = "test") -> dict[pd.Timestamp, np.ndarray]:
    """{target day: [24, N] predicted cell speeds} from ``outputs/preds/<method>_<split>.npz``."""
    z = np.load(Path(cfg["paths"]["outputs"]) / "preds" / f"{method}_{split}.npz")
    taus = pd.DatetimeIndex(z["tau"])
    gap_h = int(z["gap"]) if "gap" in z.files else cfg["task"]["gap_hours"]  # horizon ablations differ
    gap = pd.Timedelta(hours=gap_h)
    return {tau + gap: z["pred"][k] for k, tau in enumerate(taus)}


def run(ctx: Context, methods: list[str], queries: pd.DataFrame, method_kw: str) -> pd.DataFrame:
    cfg = ctx.cfg
    clip = tuple(cfg["routing"]["ratio_clip"])
    forecasts = {m: load_forecasts(cfg, m) for m in methods if m != "freeflow"}
    edge_ff = ctx.net.ff_kph
    out = []
    for day, qd in queries.groupby("day"):
        real = SpeedTable(edge_speeds(ctx.shares, real_cell_speeds(ctx.t, day), ctx.cell_ff, edge_ff,
                                      method_kw, clip))
        tables = {}
        for m in methods:
            if m == "freeflow":
                tables[m] = SpeedTable(np.repeat(edge_ff[:, None], 24, axis=1))
            else:
                tables[m] = SpeedTable(edge_speeds(ctx.shares, forecasts[m][day], ctx.cell_ff, edge_ff,
                                                   method_kw, clip))
        for qid, q in qd.iterrows():
            oracle, opath = td_astar(ctx.g, real, q.src, q.dst, q.t0)
            for m, sp in tables.items():
                tic = time.perf_counter()
                planned, path = td_astar(ctx.g, sp, q.src, q.dst, q.t0)
                secs = time.perf_counter() - tic
                real_arr = retime(ctx.g, real, path, q.t0)
                out.append({
                    "query": qid, "method": m, "day": day, "t0": q.t0, "km": q.km,
                    "oracle_s": oracle - q.t0, "real_s": real_arr - q.t0, "planned_s": planned - q.t0,
                    "regret_s": max(real_arr - oracle, 0.0), "raw_regret_s": real_arr - oracle,
                    "eta_err_s": abs(planned - real_arr), "same_as_oracle": path == opath,
                    "plan_ms": secs * 1000,
                })
    return pd.DataFrame(out)


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    g = res.assign(regret_pct=100 * res.regret_s / res.oracle_s,
                   eta_err_pct=100 * res.eta_err_s / res.real_s).groupby("method")
    return pd.DataFrame({
        "queries": g.size(),
        "mean_regret_s": g.regret_s.mean(), "p90_regret_s": g.regret_s.quantile(0.9),
        "mean_regret_pct": g.regret_pct.mean(),
        "zero_regret_share": g.regret_s.apply(lambda s: float((s < 1.0).mean())),
        "same_route_share": g.same_as_oracle.mean(),
        "mean_eta_err_s": g.eta_err_s.mean(), "mean_eta_err_pct": g.eta_err_pct.mean(),
        "mean_oracle_min": g.oracle_s.mean() / 60, "mean_plan_ms": g.plan_ms.mean(),
    }).reset_index()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--methods", nargs="+", default=["freeflow", "histavg"])
    ap.add_argument("--n", type=int, default=None, help="number of OD queries (default from config)")
    ap.add_argument("--speed-method", default=None, choices=["ratio", "raw"])
    ap.add_argument("--days", nargs="*", default=None, help="restrict to these test days (YYYY-MM-DD)")
    ap.add_argument("--out", default="regret")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    r = cfg["routing"]
    speed_method = args.speed_method or r["speed_method"]

    t0 = time.perf_counter()
    ctx = build_context(cfg)
    print(f"graph {ctx.net.n_nodes:,} nodes / {ctx.net.n_edges:,} edges, "
          f"{int(ctx.node_in_region.sum()):,} nodes inside the cells, setup {time.perf_counter() - t0:.0f}s")
    days = pd.date_range(*cfg["split"]["test"], freq="D")
    if args.days:
        days = pd.DatetimeIndex(args.days)
    q = sample_queries(ctx, args.n or r["n_od_pairs"], r["min_od_km"], tuple(r["departure_hours"]),
                       list(days), cfg["seed"])
    t1 = time.perf_counter()
    res = run(ctx, args.methods, q, speed_method)
    elapsed = time.perf_counter() - t1
    metrics = cfg["paths"]["outputs"] / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    res.to_csv(metrics / f"{args.out}_queries.csv", index=False, float_format="%.3f")
    summ = summarise(res)
    summ.insert(1, "speed_method", speed_method)
    summ.to_csv(metrics / f"{args.out}.csv", index=False, float_format="%.4f")
    print(summ.round(3).to_string(index=False))
    print(f"{len(q)} queries x {len(args.methods)} methods (+ oracle) in {elapsed / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
