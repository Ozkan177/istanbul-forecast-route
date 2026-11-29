"""Tests for the geohash helpers."""
from __future__ import annotations

import numpy as np
import pygeohash as pgh

from ftr.data.cells import adjacency, decode, decode_bbox, encode, encode_many, largest_component, neighbours


def test_encode_known_value() -> None:
    # Example from the geohash Wikipedia article
    assert encode(57.64911, 10.40744, 11) == "u4pruydqqvj"


def test_encode_matches_pygeohash_on_istanbul_points() -> None:
    rng = np.random.default_rng(0)
    lat = rng.uniform(40.8, 41.3, 500)
    lon = rng.uniform(28.5, 29.5, 500)
    ours = encode_many(lat, lon, 6)
    ref = [pgh.encode(a, b, precision=6) for a, b in zip(lat, lon)]
    assert list(ours) == ref


def test_decode_is_inside_bbox_and_roundtrips() -> None:
    gh = encode(41.0082, 28.9784, 6)
    lat, lon = decode(gh)
    a, b, c, d = decode_bbox(gh)
    assert a < lat < b and c < lon < d
    assert encode(lat, lon, 6) == gh


def test_neighbours_are_distinct_symmetric_and_adjacent() -> None:
    gh = encode(41.0082, 28.9784, 6)
    nbs = neighbours(gh)
    assert len(set(nbs)) == 8 and gh not in nbs
    a, b, c, d = decode_bbox(gh)
    dlat, dlon = b - a, d - c
    clat, clon = decode(gh)
    for nb in nbs:
        assert gh in neighbours(nb)
        nlat, nlon = decode(nb)
        assert abs(nlat - clat) <= dlat * 1.001
        assert abs(nlon - clon) <= dlon * 1.001


def test_adjacency_and_largest_component() -> None:
    gh = encode(41.0082, 28.9784, 6)
    far = encode(41.2, 29.3, 6)
    cells = [gh, *neighbours(gh)[:3], far]
    adj = adjacency(cells)
    assert adj.shape == (5, 5)
    assert np.allclose(adj, adj.T) and np.all(np.diag(adj) == 0)
    assert adj[:, 4].sum() == 0  # isolated cell
    comp = largest_component(cells)
    assert set(comp) == set(cells[:4])
