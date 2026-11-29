"""OSM drive network for the selected region, cached, as flat NumPy arrays.

    .venv\\Scripts\\python -m ftr.routing.graph --config configs/default.yaml

The region polygon is the union of the selected geohash cells plus ``osm_buffer_m``.
The graph is reduced to its largest strongly connected component, edge free-flow speeds
come from OSM ``maxspeed`` (imputed per highway type by OSMnx where missing), and the
result is cached as GraphML in ``data/interim/``.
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
from ftr.data import cells as gh

FALLBACK_KPH = 30.0  # highway types without any maxspeed tag in the region
# OSMnx's "drive" filter keeps highway=busway; in Istanbul that is the Metrobüs BRT lane,
# closed to private cars, so it is removed before taking the strongly connected component.
EXCLUDED_HIGHWAYS = {"busway", "bus_guideway"}


def _highways(d: dict) -> set[str]:
    hw = d.get("highway", "")
    return set(hw) if isinstance(hw, list) else {hw}


@dataclass
class RoadNet:
    """Directed road graph as arrays. Edges are sorted by source node (CSR order)."""

    node_id: np.ndarray  # [V] OSM ids
    lat: np.ndarray  # [V]
    lon: np.ndarray  # [V]
    src: np.ndarray  # [E] node index
    dst: np.ndarray  # [E]
    length_m: np.ndarray  # [E]
    ff_kph: np.ndarray  # [E] OSM free-flow speed
    highway: np.ndarray  # [E] str
    indptr: np.ndarray  # [V + 1] CSR offsets into the edge arrays
    geoms: list[np.ndarray]  # [E] arrays of (lon, lat) points from src to dst

    @property
    def n_nodes(self) -> int:
        return len(self.node_id)

    @property
    def n_edges(self) -> int:
        return len(self.src)


def region_polygon(cells: pd.DataFrame, buffer_m: float):
    """Union of the cell rectangles buffered by ``buffer_m`` metres, in WGS84."""
    import geopandas as gpd
    from shapely.geometry import box
    from shapely.ops import unary_union

    boxes = []
    for g in cells["geohash"]:
        a, b, c, d = gh.decode_bbox(g)
        boxes.append(box(c, a, d, b))
    poly = unary_union(boxes)
    s = gpd.GeoSeries([poly], crs="EPSG:4326").to_crs("EPSG:32635")  # UTM 35N
    return s.buffer(buffer_m).to_crs("EPSG:4326").iloc[0]


def graph_path(cfg: dict) -> Path:
    return cfg["paths"]["interim"] / "osm_drive.graphml"


def load_graph(cfg: dict, refresh: bool = False):
    """Download (or load from cache) the strongly connected drive network with speeds."""
    import osmnx as ox

    path = graph_path(cfg)
    if path.exists() and not refresh:
        return ox.load_graphml(path)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cfg["paths"]["interim"] / "osmnx_cache")
    ox.settings.requests_timeout = 300
    cells = pd.read_csv(cfg["paths"]["processed"] / "cells.csv")
    poly = region_polygon(cells, cfg["region"]["osm_buffer_m"])
    G = ox.graph_from_polygon(poly, network_type=cfg["routing"]["network_type"], simplify=True,
                              retain_all=False, truncate_by_edge=True)
    drop = [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True) if _highways(d) & EXCLUDED_HIGHWAYS]
    G.remove_edges_from(drop)
    G = ox.truncate.largest_component(G, strongly=True)
    G = ox.routing.add_edge_speeds(G, fallback=FALLBACK_KPH)
    G = ox.routing.add_edge_travel_times(G)
    path.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, path)
    return G


def to_arrays(G) -> RoadNet:
    nodes = list(G.nodes)
    pos = {n: i for i, n in enumerate(nodes)}
    lat = np.array([G.nodes[n]["y"] for n in nodes], dtype=np.float64)
    lon = np.array([G.nodes[n]["x"] for n in nodes], dtype=np.float64)
    rows = []
    for u, v, k, d in G.edges(keys=True, data=True):
        hw = d.get("highway", "")
        if isinstance(hw, list):
            hw = hw[0]
        geom = d.get("geometry")
        if geom is not None:
            pts = np.asarray(geom.coords, dtype=np.float64)
        else:
            pts = np.array([[lon[pos[u]], lat[pos[u]]], [lon[pos[v]], lat[pos[v]]]])
        rows.append((pos[u], pos[v], float(d["length"]), float(d["speed_kph"]), str(hw), pts))
    rows.sort(key=lambda r: r[0])
    src = np.array([r[0] for r in rows], dtype=np.int64)
    indptr = np.zeros(len(nodes) + 1, dtype=np.int64)
    np.add.at(indptr, src + 1, 1)
    indptr = np.cumsum(indptr)
    return RoadNet(
        node_id=np.array(nodes), lat=lat, lon=lon, src=src,
        dst=np.array([r[1] for r in rows], dtype=np.int64),
        length_m=np.array([r[2] for r in rows]), ff_kph=np.array([r[3] for r in rows]),
        highway=np.array([r[4] for r in rows]), indptr=indptr, geoms=[r[5] for r in rows],
    )


def load_roadnet(cfg: dict) -> RoadNet:
    return to_arrays(load_graph(cfg))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--refresh", action="store_true", help="ignore the cached GraphML")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    t0 = time.perf_counter()
    G = load_graph(cfg, refresh=args.refresh)
    net = to_arrays(G)
    print(f"{net.n_nodes:,} nodes, {net.n_edges:,} edges, {net.length_m.sum() / 1000:,.0f} km of road, "
          f"{time.perf_counter() - t0:.0f}s")
    hw = pd.DataFrame({"highway": net.highway, "ff": net.ff_kph, "km": net.length_m / 1000})
    print(hw.groupby("highway").agg(edges=("ff", "size"), km=("km", "sum"), ff_kph=("ff", "mean"))
          .sort_values("km", ascending=False).round(1).head(12).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
