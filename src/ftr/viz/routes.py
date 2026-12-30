"""Folium map of one OD query: the routes planned by several methods and by the oracle.

    .venv\\Scripts\\python -m ftr.viz.routes --methods freeflow histavg lgbm
    .venv\\Scripts\\python -m ftr.viz.routes --query 123

Without ``--query`` the query where free-flow routing loses the most time is drawn.
Popups give the planned and the real (re-timed) travel time of every route.
"""
from __future__ import annotations

import argparse
import sys

import folium
import numpy as np
import pandas as pd

from ftr.config import load_config
from ftr.routing.regret import build_context, load_forecasts, real_cell_speeds, sample_queries
from ftr.routing.speeds import edge_speeds
from ftr.routing.tdastar import SpeedTable, retime, td_astar
from ftr.viz.basemap import road_map

COLOURS = {"oracle": "#111111", "freeflow": "#d62728", "histavg": "#1f77b4", "snaive": "#9467bd",
           "lgbm": "#2ca02c", "lstm": "#ff7f0e", "gwnet": "#17becf"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--methods", nargs="+", default=["freeflow", "histavg", "lgbm"])
    ap.add_argument("--query", type=int, default=None, help="query id from regret_queries.csv")
    ap.add_argument("--out", default="route_example.html")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    r = cfg["routing"]
    ctx = build_context(cfg)
    days = list(pd.date_range(*cfg["split"]["test"], freq="D"))
    queries = sample_queries(ctx, r["n_od_pairs"], r["min_od_km"], tuple(r["departure_hours"]), days, cfg["seed"])
    if args.query is None:
        res = pd.read_csv(cfg["paths"]["outputs"] / "metrics" / "regret_queries.csv")
        ff = res[res.method == "freeflow"].sort_values("regret_s", ascending=False)
        qid = int(ff["query"].iloc[0])
    else:
        qid = args.query
    q = queries.loc[qid]
    clip = tuple(r["ratio_clip"])
    edge_ff = ctx.net.ff_kph
    real = SpeedTable(edge_speeds(ctx.shares, real_cell_speeds(ctx.t, q.day), ctx.cell_ff, edge_ff,
                                  r["speed_method"], clip))
    routes = {}
    arr, path = td_astar(ctx.g, real, q.src, q.dst, q.t0)
    routes["oracle"] = (path, arr - q.t0, arr - q.t0)
    for m in args.methods:
        if m == "freeflow":
            sp = SpeedTable(np.repeat(edge_ff[:, None], 24, axis=1))
        else:
            sp = SpeedTable(edge_speeds(ctx.shares, load_forecasts(cfg, m)[q.day], ctx.cell_ff, edge_ff,
                                        r["speed_method"], clip))
        planned, path = td_astar(ctx.g, sp, q.src, q.dst, q.t0)
        routes[m] = (path, planned - q.t0, retime(ctx.g, real, path, q.t0) - q.t0)

    net = ctx.net
    centre = [(net.lat[q.src] + net.lat[q.dst]) / 2, (net.lon[q.src] + net.lon[q.dst]) / 2]
    fmap = road_map(cfg, net, centre, 13)
    dep = q.day + pd.Timedelta(seconds=q.t0)
    for name, (path, planned, real_s) in routes.items():
        pts = [tuple(p[::-1]) for e in path for p in net.geoms[e]]
        label = (f"{name}: planned {planned / 60:.1f} min, real {real_s / 60:.1f} min, "
                 f"regret {(real_s - routes['oracle'][2]) / 60:+.1f} min")
        folium.PolyLine(pts, color=COLOURS.get(name, "#777777"), weight=6 if name == "oracle" else 4,
                        opacity=0.8, tooltip=label, popup=label).add_to(fmap)
        print(label)
    folium.Marker([net.lat[q.src], net.lon[q.src]], tooltip=f"Start, depart {dep:%a %d %b %H:%M}",
                  icon=folium.Icon(color="green")).add_to(fmap)
    folium.Marker([net.lat[q.dst], net.lon[q.dst]], tooltip="Destination",
                  icon=folium.Icon(color="red")).add_to(fmap)
    legend = "".join(f"<div><span style='color:{COLOURS.get(n, '#777')}'>&#9644;</span> {n}</div>" for n in routes)
    fmap.get_root().html.add_child(folium.Element(
        f"<div style='position:fixed;bottom:20px;left:20px;z-index:999;background:white;padding:8px;"
        f"border:1px solid #999;font:13px sans-serif'><b>Query {qid}</b>, {q.km:.1f} km, "
        f"depart {dep:%d %b %Y %H:%M}{legend}</div>"))
    out = cfg["paths"]["outputs"] / "figures" / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(out))
    static_map(net, routes, q, dep, out.with_suffix(""))
    print(f"query {qid} on {q.day:%Y-%m-%d}, depart {dep:%H:%M}, {q.km:.1f} km -> {out} (+ .png/.pdf)")
    return 0


METHOD_ROUTE = "#257de0"  # colour of the best route on the printed map


def static_map(net, routes: dict, q, dep, path_noext) -> None:
    """PNG/PDF version for slides and the paper: grey road network, one line per route."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    from ftr.viz import style

    style.apply()
    pts = np.concatenate([np.concatenate([net.geoms[e] for e in p]) for p, _, _ in routes.values() if p])
    lon0, lat0 = pts.min(axis=0)
    lon1, lat1 = pts.max(axis=0)
    pad_lon, pad_lat = (lon1 - lon0) * 0.12 + 0.004, (lat1 - lat0) * 0.12 + 0.004
    box = (lon0 - pad_lon, lon1 + pad_lon, lat0 - pad_lat, lat1 + pad_lat)
    inside = ((net.lon[net.src] >= box[0]) & (net.lon[net.src] <= box[1])
              & (net.lat[net.src] >= box[2]) & (net.lat[net.src] <= box[3]))
    fig, ax = plt.subplots(figsize=(3.5, 2.6))  # one IEEE column
    ax.add_collection(LineCollection([net.geoms[e] for e in np.flatnonzero(inside)], colors="#d3d3d3",
                                     linewidths=0.3, zorder=1, rasterized=True))  # keeps the PDF small
    best, _, oracle_real = routes["oracle"]
    same = [n for n, (p, _, _) in routes.items() if n != "oracle" and p == best]
    for name, (path, planned, real_s) in routes.items():
        if not path or name in same:  # identical lines would hide each other: named in the oracle label
            continue
        line = np.concatenate([net.geoms[e] for e in path])
        if name == "oracle":
            names = ", ".join([style.label("oracle")] + [style.label(n) for n in same])
            text = f"{names}: {real_s / 60:.1f} min"
            colour = METHOD_ROUTE
        else:
            text = f"{style.label(name)}: planned {planned / 60:.1f} min, real {real_s / 60:.1f} min"
            colour = style.colour(name)
        ax.plot(line[:, 0], line[:, 1], color=colour, lw=2.0, zorder=3, solid_capstyle="round", label=text)
    for node, mk, off in ((q.src, "Start", (7, 5)), (q.dst, "Destination", (-5, 8))):
        ax.plot(net.lon[node], net.lat[node], "o", ms=6, color=style.INK, mec="white", mew=1.2, zorder=5)
        ax.annotate(mk, (net.lon[node], net.lat[node]), xytext=off, textcoords="offset points",
                    ha="left" if off[0] > 0 else "right", fontsize=8, color=style.INK, zorder=6)
    ax.set(xlim=box[:2], ylim=box[2:], xticks=[], yticks=[])
    ax.set_aspect(1 / np.cos(np.radians((box[2] + box[3]) / 2)))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(1.0, 0.0, "\u00a9 OpenStreetMap contributors", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6, color=style.INK_2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=1, fontsize=7.5, handlelength=1.4)
    style.save(fig, path_noext)


if __name__ == "__main__":
    sys.exit(main())
