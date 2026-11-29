"""Tests for edge->cell shares, edge speeds, FIFO travel times, TD-A* and regret."""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ftr.data.cells import decode_bbox, encode
from ftr.routing.mapping import edge_cell_shares, sample_points
from ftr.routing.speeds import edge_speeds
from ftr.routing.tdastar import EARTH_R, Graph, SpeedTable, retime, td_astar, traverse


# ---------------------------------------------------------------- FIFO travel time

def test_constant_speed_travel_time() -> None:
    assert math.isclose(traverse(1000.0, [10.0] * 24, 0.0), 100.0)


def test_travel_time_across_an_hour_boundary() -> None:
    mps = [10.0] * 24
    mps[1] = 5.0
    # 1,000 m in the last 100 s of hour 0, then 500 m at 5 m/s in hour 1
    assert math.isclose(traverse(1500.0, mps, 3500.0), 3700.0)
    # several boundaries: 3 hours at 1 m/s cover 10,800 m
    assert math.isclose(traverse(10_800.0, [1.0] * 24, 0.0), 10_800.0)


def test_after_midnight_keeps_the_last_hour_speed() -> None:
    mps = [10.0] * 23 + [2.0]
    assert math.isclose(traverse(100.0, mps, 24 * 3600 + 10), 24 * 3600 + 60)


def test_fifo_property() -> None:
    rng = np.random.default_rng(0)
    mps = rng.uniform(1, 20, 24).tolist()
    starts = np.sort(rng.uniform(0, 23 * 3600, 500))
    arr = [traverse(5_000.0, mps, s) for s in starts]
    assert np.all(np.diff(arr) >= -1e-9)


# ---------------------------------------------------------------- TD-A*

def _grid(n: int = 12, seed: int = 0) -> tuple[Graph, np.ndarray, np.ndarray]:
    """Directed grid around Istanbul; edge length >= straight-line distance."""
    rng = np.random.default_rng(seed)
    lat0, lon0, step = 41.0, 28.95, 0.004
    lat = np.array([lat0 + (k // n) * step for k in range(n * n)])
    lon = np.array([lon0 + (k % n) * step for k in range(n * n)])
    edges = []
    for k in range(n * n):
        r, c = divmod(k, n)
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < n:
                edges.append((k, rr * n + cc))
    edges.sort()
    src = np.array([e[0] for e in edges])
    dst = np.array([e[1] for e in edges])
    p1, p2 = np.radians(lat[src]), np.radians(lat[dst])
    dl = np.radians(lon[dst] - lon[src])
    straight = 2 * EARTH_R * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))
    length = straight * rng.uniform(1.0, 1.6, len(edges))
    indptr = np.zeros(n * n + 1, dtype=np.int64)
    np.add.at(indptr, src + 1, 1)
    return Graph(np.cumsum(indptr), dst, length, lat, lon), src, dst


def test_tdastar_equals_dijkstra_with_constant_speeds() -> None:
    g, src, dst = _grid()
    rng = np.random.default_rng(1)
    kph = rng.uniform(20, 90, len(src))
    sp = SpeedTable(np.repeat(kph[:, None], 24, axis=1))
    tt = g.length_m / (kph / 3.6)
    D = dijkstra(csr_matrix((tt, (src, dst)), shape=(len(g.lat),) * 2), indices=[0, 17, 60])
    for i, s in enumerate([0, 17, 60]):
        for target in (143, 5, 100):
            if target == s:
                continue
            arr, path = td_astar(g, sp, s, target, t0=8 * 3600)
            assert math.isclose(arr - 8 * 3600, D[i, target], rel_tol=1e-9)
            assert math.isclose(retime(g, sp, path, 8 * 3600) - 8 * 3600, D[i, target], rel_tol=1e-9)


def test_tdastar_equals_td_dijkstra_with_time_varying_speeds() -> None:
    g, src, _ = _grid(seed=3)
    rng = np.random.default_rng(4)
    sp = SpeedTable(rng.uniform(5, 80, (len(src), 24)))
    for s, target, t0 in [(0, 143, 7.5 * 3600), (11, 132, 17.9 * 3600), (70, 3, 23.7 * 3600)]:
        a, pa = td_astar(g, sp, s, target, t0)
        d, pd_ = td_astar(g, sp, s, target, t0, use_heuristic=False)
        assert math.isclose(a, d, rel_tol=1e-12)
        assert math.isclose(retime(g, sp, pa, t0), a, rel_tol=1e-12)
        assert g.dst[pa[-1]] == target


def test_regret_is_never_negative() -> None:
    g, src, _ = _grid(seed=5)
    rng = np.random.default_rng(6)
    real = SpeedTable(rng.uniform(5, 80, (len(src), 24)))
    noisy = SpeedTable(real.kph * rng.uniform(0.5, 1.5, real.kph.shape))
    for _ in range(30):
        s, target = rng.choice(len(g.lat), 2, replace=False)
        t0 = rng.uniform(6, 22) * 3600
        oracle, _ = td_astar(g, real, int(s), int(target), t0)
        _, path = td_astar(g, noisy, int(s), int(target), t0)
        assert retime(g, real, path, t0) - oracle >= -1e-6


# ---------------------------------------------------------------- shares and speeds

def test_sample_points_cover_the_length() -> None:
    pts = np.array([[28.95, 41.0], [28.96, 41.0]])  # ~840 m east-west
    mids, piece = sample_points(pts, 25.0)
    assert len(mids) == math.ceil(piece.sum() / 25.0)
    assert np.all(piece <= 25.0 + 1e-9) and piece.sum() > 800


def test_shares_sum_to_one_and_split_by_length() -> None:
    gh = encode(41.0082, 28.9784, 6)
    a, b, c, d = decode_bbox(gh)
    mid_lat = (a + b) / 2
    inside = np.array([[c + 0.2 * (d - c), mid_lat], [c + 0.8 * (d - c), mid_lat]])
    # from the middle of the cell to beyond its east edge: half inside, half in the next cell
    w = d - c
    crossing = np.array([[c + 0.5 * w, mid_lat], [d + 0.5 * w, mid_lat]])
    M = edge_cell_shares([inside, crossing], [gh], step_m=25.0)
    sums = np.asarray(M.sum(axis=1)).ravel()
    assert np.allclose(sums, 1.0)
    assert math.isclose(M[0, 0], 1.0)
    assert abs(M[1, 0] - 0.5) < 0.05 and abs(M[1, 1] - 0.5) < 0.05  # column 1 = outside


def test_edge_speeds_ratio_and_raw() -> None:
    shares = csr_matrix(np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))
    cell_ff = np.array([60.0, 40.0])
    edge_ff = np.array([50.0, 70.0, 30.0])
    cell = np.tile(np.array([[30.0, np.nan]]), (24, 1))  # cell 0 at half free flow, cell 1 no data
    v = edge_speeds(shares, cell, cell_ff, edge_ff, "ratio")
    assert v.shape == (3, 24)
    assert np.allclose(v[0], 50 * (0.5 * 0.5 + 0.5 * 1.0))
    assert np.allclose(v[1], 70.0)  # fully outside -> free flow
    assert np.allclose(v[2], 15.0)
    free = edge_speeds(shares, np.tile(cell_ff, (24, 1)), cell_ff, edge_ff, "ratio")
    assert np.allclose(free, edge_ff[:, None])
    raw = edge_speeds(shares, cell, cell_ff, edge_ff, "raw")
    assert np.allclose(raw[0], 0.5 * 30 + 0.5 * 50)
    assert np.allclose(raw[2], 30.0)
