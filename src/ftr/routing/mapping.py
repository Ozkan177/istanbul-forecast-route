"""Edge -> geohash-cell length shares.

Each edge geometry is cut into pieces of ``step_m`` metres (the last piece is shorter);
the midpoint of every piece is geohash-encoded and the piece length is credited to that
cell. Shares are normalised per edge, so every row sums to 1. Length that falls outside
the selected cells goes to an extra "outside" column (index N), which the speed model
treats as free flow.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from ftr.data.cells import encode_many

EARTH_R = 6_371_000.0


def _seg_lengths(pts: np.ndarray) -> np.ndarray:
    """Metres between consecutive (lon, lat) points (equirectangular, fine at city scale)."""
    lon, lat = np.radians(pts[:, 0]), np.radians(pts[:, 1])
    dx = np.diff(lon) * np.cos((lat[1:] + lat[:-1]) / 2)
    dy = np.diff(lat)
    return EARTH_R * np.hypot(dx, dy)


def sample_points(pts: np.ndarray, step_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Midpoints (lon, lat) of consecutive ``step_m`` pieces along a polyline, and piece lengths."""
    seg = _seg_lengths(pts)
    total = float(seg.sum())
    if total <= 0:
        return pts[:1].copy(), np.array([1.0])
    n = max(1, int(np.ceil(total / step_m)))
    edges = np.minimum(np.arange(n + 1) * step_m, total)
    piece = np.diff(edges)
    mids = (edges[:-1] + edges[1:]) / 2
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    k = np.clip(np.searchsorted(cum, mids, side="right") - 1, 0, len(seg) - 1)
    frac = np.where(seg[k] > 0, (mids - cum[k]) / np.where(seg[k] > 0, seg[k], 1), 0.0)
    out = pts[k] + (pts[k + 1] - pts[k]) * frac[:, None]
    return out, piece


def edge_cell_shares(geoms: list[np.ndarray], cells: list[str], step_m: float = 25.0) -> csr_matrix:
    """Sparse [E, N + 1] matrix of length shares; column N collects length outside ``cells``."""
    col_of = {g: i for i, g in enumerate(cells)}
    N = len(cells)
    all_pts, all_len, all_edge = [], [], []
    for e, pts in enumerate(geoms):
        p, w = sample_points(pts, step_m)
        all_pts.append(p)
        all_len.append(w)
        all_edge.append(np.full(len(w), e))
    pts = np.concatenate(all_pts)
    w = np.concatenate(all_len)
    rows = np.concatenate(all_edge)
    codes = encode_many(pts[:, 1], pts[:, 0], 6)
    cols = np.array([col_of.get(c, N) for c in codes], dtype=np.int64)
    M = csr_matrix((w, (rows, cols)), shape=(len(geoms), N + 1))  # duplicates are summed
    tot = np.asarray(M.sum(axis=1)).ravel()
    M = csr_matrix(M.multiply(1.0 / tot[:, None]))
    return M
