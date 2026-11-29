"""Geohash helpers: encode/decode, 8-neighbours, adjacency matrix, connected components.

A small self-contained implementation so that neighbours and vectorised encoding of many
points (used by the edge -> cell mapping) do not depend on a particular pygeohash version.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
_DECODE = {c: i for i, c in enumerate(BASE32)}


def decode_bbox(gh: str) -> tuple[float, float, float, float]:
    """Return (lat_min, lat_max, lon_min, lon_max) of a geohash cell."""
    lat = [-90.0, 90.0]
    lon = [-180.0, 180.0]
    even = True  # first bit is longitude
    for ch in gh:
        bits = _DECODE[ch]
        for shift in range(4, -1, -1):
            bit = (bits >> shift) & 1
            rng = lon if even else lat
            mid = (rng[0] + rng[1]) / 2
            if bit:
                rng[0] = mid
            else:
                rng[1] = mid
            even = not even
    return lat[0], lat[1], lon[0], lon[1]


def decode(gh: str) -> tuple[float, float]:
    """Cell centre (lat, lon)."""
    a, b, c, d = decode_bbox(gh)
    return (a + b) / 2, (c + d) / 2


def encode(lat: float, lon: float, precision: int = 6) -> str:
    return str(encode_many(np.array([lat]), np.array([lon]), precision)[0])


def encode_many(lat: np.ndarray, lon: np.ndarray, precision: int = 6) -> np.ndarray:
    """Vectorised geohash encoding; returns an array of strings."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    lat_lo, lat_hi = np.full_like(lat, -90.0), np.full_like(lat, 90.0)
    lon_lo, lon_hi = np.full_like(lon, -180.0), np.full_like(lon, 180.0)
    codes = np.zeros((lat.size, precision), dtype=np.int64)
    even = True
    for i in range(precision):
        ch = np.zeros(lat.size, dtype=np.int64)
        for _ in range(5):
            if even:
                mid = (lon_lo + lon_hi) / 2
                bit = lon >= mid
                lon_lo = np.where(bit, mid, lon_lo)
                lon_hi = np.where(bit, lon_hi, mid)
            else:
                mid = (lat_lo + lat_hi) / 2
                bit = lat >= mid
                lat_lo = np.where(bit, mid, lat_lo)
                lat_hi = np.where(bit, lat_hi, mid)
            ch = (ch << 1) | bit.astype(np.int64)
            even = not even
        codes[:, i] = ch
    alphabet = np.array(list(BASE32))
    chars = alphabet[codes]
    return np.array(["".join(row) for row in chars], dtype=object)


def neighbours(gh: str) -> list[str]:
    """The 8 surrounding cells (N, NE, E, SE, S, SW, W, NW) at the same precision."""
    a, b, c, d = decode_bbox(gh)
    dlat, dlon = b - a, d - c
    clat, clon = (a + b) / 2, (c + d) / 2
    out = []
    for di, dj in [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]:
        nlat = clat + di * dlat
        nlon = ((clon + dj * dlon + 180) % 360) - 180
        out.append(encode(nlat, nlon, len(gh)))
    return out


def adjacency(cells: Sequence[str]) -> np.ndarray:
    """Symmetric 0/1 8-neighbour adjacency matrix [N, N] with a zero diagonal."""
    idx = {g: i for i, g in enumerate(cells)}
    n = len(cells)
    adj = np.zeros((n, n), dtype=np.float32)
    for i, g in enumerate(cells):
        for nb in neighbours(g):
            j = idx.get(nb)
            if j is not None:
                adj[i, j] = adj[j, i] = 1.0
    return adj


def largest_component(cells: Sequence[str]) -> list[str]:
    """Cells of the largest 8-connected component."""
    cells = list(cells)
    if not cells:
        return []
    adj = csr_matrix(adjacency(cells))
    _, labels = connected_components(adj, directed=False)
    best = np.bincount(labels).argmax()
    return [g for g, lab in zip(cells, labels) if lab == best]


def cell_centres(cells: Iterable[str]) -> np.ndarray:
    """[N, 2] array of (lat, lon) centres."""
    return np.array([decode(g) for g in cells])
