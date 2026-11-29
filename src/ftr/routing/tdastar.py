"""Time-dependent A* on a CSR road graph with FIFO step-speed travel times.

Speeds are piecewise constant per hour of the day (Ichoua et al. 2003): a vehicle that
enters an edge at time t drives at the speed of the current hour until the hour ends, then
at the next hour's speed, and so on. This model is FIFO (leaving later never arrives
earlier), so a label-setting search on arrival times is exact. Times are seconds after
00:00 of the day; after 24:00 the last hour's speed is kept.

The heuristic is great-circle distance / the highest speed anywhere in the network at
any hour, which never overestimates the remaining time (admissible).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

EARTH_R = 6_371_000.0


def traverse(length_m: float, mps: list[float] | np.ndarray, t0: float) -> float:
    """Arrival time after driving ``length_m`` metres from time ``t0`` with hourly speeds ``mps``."""
    t = t0
    rem = length_m
    last = len(mps) - 1
    while True:
        h = int(t // 3600.0)
        if h >= last:
            return t + rem / mps[last]
        v = mps[h]
        boundary = (h + 1) * 3600.0
        reach = v * (boundary - t)
        if reach >= rem:
            return t + rem / v
        rem -= reach
        t = boundary


@dataclass
class Graph:
    indptr: np.ndarray
    dst: np.ndarray
    length_m: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    def __post_init__(self) -> None:
        self._indptr = self.indptr.tolist()
        self._dst = self.dst.tolist()
        self._len = self.length_m.tolist()
        self._lat = np.radians(self.lat)
        self._lon = np.radians(self.lon)


class SpeedTable:
    """Per-edge hourly speeds in m/s, stored as Python lists for a fast inner loop."""

    def __init__(self, kph: np.ndarray):
        self.kph = kph
        self.mps = (kph / 3.6).tolist()
        self.vmax = float(kph.max() / 3.6)


def _dist_to(g: Graph, target: int) -> np.ndarray:
    lat, lon = g._lat, g._lon
    dlat = lat - lat[target]
    dlon = lon - lon[target]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * math.cos(lat[target]) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.minimum(a, 1.0)))


def td_astar(g: Graph, sp: SpeedTable, source: int, target: int, t0: float,
             vmax: float | None = None, use_heuristic: bool = True) -> tuple[float, list[int]]:
    """Earliest arrival at ``target`` leaving ``source`` at ``t0``; returns (arrival, edge path).

    ``use_heuristic=False`` gives time-dependent Dijkstra. ``vmax`` (m/s) should be the
    maximum speed over the network and all hours; it defaults to that of ``sp``.
    """
    indptr, dst, length, mps = g._indptr, g._dst, g._len, sp.mps
    if use_heuristic:
        hv = _dist_to(g, target) / (vmax or sp.vmax)
        hl = hv.tolist()
    else:
        hl = None
    best = {source: t0}
    pred: dict[int, int] = {}
    heap = [(t0 + (hl[source] if hl else 0.0), t0, source)]
    done = set()
    while heap:
        _, t, u = heapq.heappop(heap)
        if u in done:
            continue
        if u == target:
            break
        done.add(u)
        for e in range(indptr[u], indptr[u + 1]):
            v = dst[e]
            if v in done:
                continue
            ta = traverse(length[e], mps[e], t)
            if ta < best.get(v, math.inf):
                best[v] = ta
                pred[v] = e
                heapq.heappush(heap, (ta + (hl[v] if hl else 0.0), ta, v))
    if target not in best:
        return math.inf, []
    path = []
    n = target
    while n != source:
        e = pred[n]
        path.append(e)
        n = _src_of_edge(g, e)
    path.reverse()
    return best[target], path


def _src_of_edge(g: Graph, e: int) -> int:
    # edges are sorted by source, so the source is the CSR row containing e
    return int(np.searchsorted(g.indptr, e, side="right") - 1)


def retime(g: Graph, sp: SpeedTable, path: list[int], t0: float) -> float:
    """Arrival time when driving ``path`` from ``t0`` under the speeds ``sp``."""
    t = t0
    for e in path:
        t = traverse(g._len[e], sp.mps[e], t)
    return t
