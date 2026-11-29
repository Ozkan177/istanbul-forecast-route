"""Per-edge hourly speed tables [E, 24] from per-cell hourly speeds [24, N].

ratio (default):  v_e(h) = v_e_osm * sum_c share_c * clip(v_c(h) / v_c_ff, lo, hi)
raw (ablation):   v_e(h) = sum_c share_c * v_c(h)
Cells without data at an hour (NaN) and length outside the selected cells use ratio 1.0
(ratio method) or the OSM free-flow speed (raw method).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

MIN_KPH = 3.0  # floor so that travel times stay finite


def edge_speeds(shares: csr_matrix, cell_speed: np.ndarray, cell_ff: np.ndarray, edge_ff: np.ndarray,
                method: str = "ratio", clip: tuple[float, float] = (0.1, 1.2)) -> np.ndarray:
    """shares [E, N + 1], cell_speed [24, N] km/h (NaN = no data), cell_ff [N], edge_ff [E] -> [E, 24]."""
    H, N = cell_speed.shape
    assert shares.shape[1] == N + 1, "shares need an 'outside' column"
    if method == "ratio":
        r = cell_speed / cell_ff[None, :]
        r = np.where(np.isnan(r), 1.0, np.clip(r, *clip))  # [24, N]
        r = np.concatenate([r, np.ones((H, 1))], axis=1)  # outside -> 1.0
        v = edge_ff[:, None] * (shares @ r.T)
    elif method == "raw":
        has = ~np.isnan(cell_speed)
        vs = np.concatenate([np.where(has, cell_speed, 0.0), np.zeros((H, 1))], axis=1)
        known = np.concatenate([has.astype(float), np.zeros((H, 1))], axis=1)
        part = shares @ vs.T  # km/h weighted by known shares
        w = shares @ known.T  # share of the edge with data at each hour
        v = part + (1.0 - w) * edge_ff[:, None]
    else:
        raise ValueError(f"unknown speed method {method!r}")
    return np.maximum(np.asarray(v, dtype=np.float64), MIN_KPH)
