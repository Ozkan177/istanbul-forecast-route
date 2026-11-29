"""Torch dataset for day-ahead forecasting.

Issue time tau = 00:00 of day t (hour index ``i`` with ``times[i] == tau``).
Input: the ``input_hours`` hours before tau, i.e. indices [i - 168, i).
Target: the 24 hours of day t + 1, i.e. indices [i + 24, i + 48).
Calendar/weather features of the target hours are allowed (known or assumed in advance).
Nothing at or after index ``i`` enters the speed inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class Tensors:
    """Arrays produced by ``ftr.data.build`` (see ``load_tensors``)."""

    times: pd.DatetimeIndex  # [T] hourly, Europe/Istanbul local, naive
    speed: np.ndarray  # [T, N] float32, NaN where missing
    count: np.ndarray  # [T, N] float32 vehicles, NaN where missing
    mask: np.ndarray  # [T, N] bool, observed and not noisy
    glob: np.ndarray  # [T, F] float32 global (calendar + weather) features
    glob_names: list[str]
    adj: np.ndarray  # [N, N] float32
    cells: pd.DataFrame  # N rows: geohash, lat, lon, ...


def load_tensors(processed_dir: Path) -> Tensors:
    z = np.load(processed_dir / "tensors.npz", allow_pickle=False)
    cells = pd.read_csv(processed_dir / "cells.csv")
    return Tensors(
        times=pd.DatetimeIndex(pd.to_datetime(z["times"])),
        speed=z["speed"], count=z["count"], mask=z["mask"],
        glob=z["glob"], glob_names=[str(s) for s in z["glob_names"]],
        adj=z["adj"], cells=cells,
    )


def issue_indices(times: pd.DatetimeIndex, start: str, end: str, input_hours: int = 168,
                  gap_hours: int = 24, output_hours: int = 24, every_hour: bool = False) -> np.ndarray:
    """Indices i whose whole target window [i+gap, i+gap+out) lies in [start 00:00, end 23:00].

    ``times`` must be a complete hourly range (no gaps), which ``build`` guarantees.
    """
    t0 = pd.Timestamp(start)
    t1 = pd.Timestamp(end) + pd.Timedelta(hours=23)
    i = np.arange(len(times))
    ok = (i >= input_hours) & (i + gap_hours + output_hours <= len(times))
    tgt_first = times[np.clip(i + gap_hours, 0, len(times) - 1)]
    tgt_last = times[np.clip(i + gap_hours + output_hours - 1, 0, len(times) - 1)]
    ok &= (tgt_first >= t0) & (tgt_last <= t1)
    if not every_hour:
        ok &= times.hour == 0
    return i[ok]


def usable(t: Tensors, idx: np.ndarray, min_input_obs: float = 0.5, min_target_obs: float = 0.5,
           input_hours: int = 168, gap_hours: int = 24, output_hours: int = 24) -> np.ndarray:
    """Drop issue times whose input or target window is mostly missing (portal outages)."""
    obs = (~np.isnan(t.speed)).mean(axis=1)
    c = np.concatenate([[0.0], np.cumsum(obs)])
    idx = np.asarray(idx, dtype=np.int64)
    inp = (c[idx] - c[idx - input_hours]) / input_hours
    tgt = (c[idx + gap_hours + output_hours] - c[idx + gap_hours]) / output_hours
    return idx[(inp >= min_input_obs) & (tgt >= min_target_obs)]


def split_indices(t: Tensors, cfg: dict) -> dict[str, np.ndarray]:
    """Usable issue indices per split: every hour for train, 00:00 only for val/test.

    All splits need a mostly observed target day. Only training also drops issue times
    with a mostly missing input week; evaluation keeps them (e.g. 1 Jan 2025, whose input
    week lost 28-30 Dec to a portal outage), because a deployed model would face them too.
    """
    task = cfg["task"]
    kw = dict(input_hours=task["input_hours"], gap_hours=task["gap_hours"],
              output_hours=task["output_hours"])
    out = {}
    for name in ("train", "val", "test"):
        a, b = cfg["split"][name]
        every = name == "train" and task.get("train_issue_every_hours", 1) == 1
        idx = issue_indices(t.times, a, b, every_hour=every, **kw)
        out[name] = usable(t, idx, min_input_obs=0.5 if name == "train" else 0.0, **kw)
    return out


class DayAheadDataset(Dataset):
    """Items are dicts of tensors:

    x      [L, N]  normalised input speeds (0 where missing)
    x_mask [L, N]  1 where the input speed is observed
    x_glob [L, F]  global features of the input hours
    y_glob [H, F]  global features of the target hours
    y      [H, N]  normalised target speeds (0 where masked)
    y_mask [H, N]  1 where the target counts in the loss
    tau    ()      issue index into ``times``
    """

    def __init__(self, t: Tensors, idx: np.ndarray, mean: np.ndarray, std: np.ndarray,
                 input_hours: int = 168, gap_hours: int = 24, output_hours: int = 24):
        self.idx = np.asarray(idx, dtype=np.int64)
        self.L, self.G, self.H = input_hours, gap_hours, output_hours
        observed = ~np.isnan(t.speed)
        z = (np.nan_to_num(t.speed, nan=0.0) - mean) / std
        self.z = torch.from_numpy(np.where(observed, z, 0.0).astype(np.float32))
        self.obs = torch.from_numpy(observed.astype(np.float32))
        self.loss_mask = torch.from_numpy((t.mask & observed).astype(np.float32))
        self.glob = torch.from_numpy(t.glob.astype(np.float32))

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int) -> dict[str, torch.Tensor]:
        i = int(self.idx[k])
        a, b = i - self.L, i
        c, d = i + self.G, i + self.G + self.H
        return {
            "x": self.z[a:b], "x_mask": self.obs[a:b], "x_glob": self.glob[a:b],
            "y_glob": self.glob[c:d],
            "y": self.z[c:d] * self.loss_mask[c:d], "y_mask": self.loss_mask[c:d],
            "tau": torch.tensor(i),
        }


def train_stats(t: Tensors, train_end: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell mean/std of observed speeds up to the end of the training period."""
    sel = t.times <= pd.Timestamp(train_end) + pd.Timedelta(hours=23)
    s = t.speed[sel]
    mean = np.nanmean(s, axis=0)
    std = np.nanstd(s, axis=0)
    std = np.where(std < 1e-3, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def build_datasets(cfg: dict, t: Tensors | None = None) -> tuple[Tensors, dict[str, DayAheadDataset]]:
    """Load tensors and return (tensors, {split: dataset}) with train-only normalisation."""
    t = t or load_tensors(cfg["paths"]["processed"])
    mean, std = train_stats(t, cfg["split"]["train"][1])
    task = cfg["task"]
    kw = dict(input_hours=task["input_hours"], gap_hours=task["gap_hours"],
              output_hours=task["output_hours"])
    return t, {k: DayAheadDataset(t, v, mean, std, **kw) for k, v in split_indices(t, cfg).items()}


if __name__ == "__main__":
    import argparse
    import time

    from torch.utils.data import DataLoader

    from ftr.config import load_config

    ap = argparse.ArgumentParser(description="Print split sizes and one batch")
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)
    t, ds = build_datasets(cfg)
    print(f"T={len(t.times)} N={t.speed.shape[1]} F={t.glob.shape[1]}")
    for k, d in ds.items():
        days = pd.DatetimeIndex(t.times[d.idx]).normalize().nunique()
        print(f"{k:5s}: {len(d):6d} samples, {days} issue days, "
              f"first target {t.times[d.idx[0] + d.G]}, last target {t.times[d.idx[-1] + d.G + d.H - 1]}")
    t0 = time.perf_counter()
    batch = next(iter(DataLoader(ds["train"], batch_size=cfg["train"]["batch_size"], shuffle=True)))
    print({k: tuple(v.shape) for k, v in batch.items()}, f"{time.perf_counter() - t0:.2f}s")
    print("target mask share in batch:", float(batch["y_mask"].mean()))
