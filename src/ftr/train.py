"""Generic trainer for the deep forecasters (masked MAE, AdamW, bf16 AMP, early stopping).

    .venv\\Scripts\\python -m ftr.train --model lstm
    .venv\\Scripts\\python -m ftr.train --model gwnet --mem-test
    .venv\\Scripts\\python -m ftr.train --model gwnet --max-epochs 2 --tag gwnet_trial
    .venv\\Scripts\\python -m ftr.train --model gwnet --no-graph --tag gwnet_nograph   # ablation

All tensors live on the GPU and batches are cut by index arithmetic that mirrors
``ftr.data.dataset.DayAheadDataset`` (tested to give identical windows). The loss is the
masked MAE in km/h over observed, non-noisy target cell-hours. Each "epoch" is
``steps_per_epoch`` random training issue times; validation MAE drives early stopping
and the best checkpoint is used for the final val/test predictions.

Outputs: outputs/checkpoints/<tag>.pt, outputs/logs/<tag>.csv, outputs/preds/<tag>_<split>.npz
and one row per split/slice in outputs/metrics/forecast_dl.csv.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ftr.config import load_config, set_seed
from ftr.data.dataset import Tensors, load_tensors, split_indices, train_stats
from ftr.forecast_eval import evaluate
from ftr.models.baselines import HistoricalAverage
from ftr.models.common import select_features


class GpuWindows:
    """Normalised tensors on a device; ``batch(idx)`` returns the same dict as DayAheadDataset
    plus the historical-average prior for input and target hours."""

    def __init__(self, t: Tensors, mean: np.ndarray, std: np.ndarray, prior_kmh: np.ndarray,
                 glob_cols: list[int], device: str, input_hours: int = 168, gap_hours: int = 24,
                 output_hours: int = 24):
        self.L, self.G, self.H = input_hours, gap_hours, output_hours
        observed = ~np.isnan(t.speed)
        z = np.where(observed, (np.nan_to_num(t.speed) - mean) / std, 0.0)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)  # noqa: E731
        self.z = to(z)
        self.obs = to(observed)
        self.loss_mask = to(t.mask & observed)
        self.prior = to((prior_kmh - mean) / std)
        self.glob = to(t.glob[:, glob_cols])
        self.mean = to(mean)
        self.std = to(std)
        self.device = device
        self._in = torch.arange(-self.L, 0, device=device)
        self._out = torch.arange(self.G, self.G + self.H, device=device)

    def batch(self, idx: np.ndarray | torch.Tensor, cells: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Windows for issue indices ``idx``; ``cells`` optionally restricts to a subset of cells
        (graph-free models only), whose ids are returned under "cells"."""
        i = torch.as_tensor(idx, device=self.device, dtype=torch.long)[:, None]
        a = i + self._in  # [B, L]
        c = i + self._out  # [B, H]
        z, obs, lmask, prior = self.z, self.obs, self.loss_mask, self.prior
        if cells is not None:
            z, obs, lmask, prior = z[:, cells], obs[:, cells], lmask[:, cells], prior[:, cells]
        lm = lmask[c]
        b = {
            "x": z[a], "x_mask": obs[a], "x_glob": self.glob[a], "x_prior": prior[a],
            "y_glob": self.glob[c], "y_prior": prior[c],
            "y": z[c] * lm, "y_mask": lm, "tau": i[:, 0],
        }
        if cells is not None:
            b["cells"] = cells
        return b

    def to_kmh(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std + self.mean


def masked_mae_kmh(pred_z: torch.Tensor, b: dict[str, torch.Tensor], std: torch.Tensor) -> torch.Tensor:
    err = (pred_z.float() - b["y"]).abs() * std
    m = b["y_mask"]
    return (err * m).sum() / m.sum().clamp(min=1.0)


def build_model(name: str, cfg: dict, n_cells: int, glob_dim: int, adj: np.ndarray, use_graph: bool,
                input_hours: int) -> torch.nn.Module:
    mc = cfg["models"][name]
    if name == "lstm":
        from ftr.models.lstm import LSTMForecaster
        return LSTMForecaster(n_cells, glob_dim, hidden=mc["hidden"], layers=mc["layers"], dropout=mc["dropout"])
    if name == "gwnet":
        from ftr.models.gwnet import GraphWaveNet
        return GraphWaveNet(n_cells, glob_dim, torch.from_numpy(adj), input_len=input_hours,
                            channels=mc["channels"], skip_channels=mc.get("skip_channels", 64),
                            blocks=mc["blocks"], layers_per_block=mc["layers_per_block"],
                            adaptive_adj=mc["adaptive_adj"], use_graph=use_graph, dropout=mc["dropout"])
    raise ValueError(name)


@torch.no_grad()
def predict(model: torch.nn.Module, W: GpuWindows, idx: np.ndarray, bs: int = 8) -> np.ndarray:
    model.eval()
    out = []
    for k in range(0, len(idx), bs):
        b = W.batch(idx[k:k + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=W.device == "cuda"):
            p = model(b)
        out.append(W.to_kmh(p.float()).clamp(min=1.0).cpu().numpy())
    return np.concatenate(out)


def val_mae(model: torch.nn.Module, W: GpuWindows, idx: np.ndarray, bs: int = 8) -> float:
    model.eval()
    tot, n = 0.0, 0.0
    with torch.no_grad():
        for k in range(0, len(idx), bs):
            b = W.batch(idx[k:k + bs])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=W.device == "cuda"):
                p = model(b)
            err = (p.float() - b["y"]).abs() * W.std * b["y_mask"]
            tot += float(err.sum())
            n += float(b["y_mask"].sum())
    return tot / max(n, 1.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", choices=["lstm", "gwnet"], required=True)
    ap.add_argument("--tag", default=None, help="name for outputs (default: model name)")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--hidden", type=int, default=None, help="LSTM hidden size / GWNet channels")
    ap.add_argument("--no-holiday", action="store_true", help="ablation: drop holiday features and prior")
    ap.add_argument("--no-weather", action="store_true", help="ablation: drop weather features")
    ap.add_argument("--no-graph", action="store_true", help="ablation: GWNet with identity support")
    ap.add_argument("--gap-hours", type=int, default=None, help="ablation: forecast horizon offset")
    ap.add_argument("--mem-test", action="store_true", help="one forward/backward, report peak memory")
    ap.add_argument("--time-steps", type=int, default=0, help="time this many training steps and exit")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    tc = cfg["train"]
    if args.gap_hours is not None:
        cfg["task"]["gap_hours"] = args.gap_hours
    if args.hidden:
        key = "hidden" if args.model == "lstm" else "channels"
        cfg["models"][args.model][key] = args.hidden
    tag = args.tag or args.model
    bs = args.batch_size or tc["batch_size"]
    max_epochs = args.max_epochs or tc["max_epochs"]
    steps = args.steps_per_epoch or tc.get("steps_per_epoch", 500)
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg["paths"]["outputs"])
    for sub in ("checkpoints", "logs", "preds", "metrics"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    t = load_tensors(cfg["paths"]["processed"])
    task = cfg["task"]
    splits = split_indices(t, cfg)
    train_end = cfg["split"]["train"][1]
    mean, std = train_stats(t, train_end)
    ha = HistoricalAverage().fit(t, train_end)
    prior = ha.lookup(t, np.arange(len(t.times)), holiday_sunday=not args.no_holiday)
    cols = select_features(t.glob_names, holiday=not args.no_holiday, weather=not args.no_weather)
    W = GpuWindows(t, mean, std, prior, cols, device, task["input_hours"], task["gap_hours"], task["output_hours"])
    model = build_model(args.model, cfg, t.speed.shape[1], len(cols), t.adj, not args.no_graph,
                        task["input_hours"]).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{tag}: {args.model}, {n_par:,} parameters, features {len(cols)}, "
          f"train {len(splits['train'])} / val {len(splits['val'])} / test {len(splits['test'])} issue times")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr or tc["lr"], weight_decay=tc["weight_decay"])
    rng = np.random.default_rng(cfg["seed"])
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=bool(tc["amp"]) and device == "cuda")
    torch.backends.cudnn.benchmark = True
    n_cells = t.speed.shape[1]
    # graph-free models see cells independently, so a random subset of cells per step is an
    # unbiased, cheaper estimate of the full loss; graph models always use all cells
    cps = cfg["models"][args.model].get("cells_per_step") if args.model == "lstm" else None
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])

    def step() -> float:
        model.train()
        cells = None
        if cps and cps < n_cells:
            cells = torch.randperm(n_cells, generator=gen)[:cps].sort().values.to(device)
        b = W.batch(rng.choice(splits["train"], bs, replace=False), cells)
        with torch.autocast(**amp):
            p = model(b)
        loss = masked_mae_kmh(p, b, W.std if cells is None else W.std[cells])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        return loss.detach().item()

    if args.mem_test:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"MEMTEST {tag}: batch {bs}, N {t.speed.shape[1]}, peak {peak:.2f} GB of {total:.1f} GB, "
              f"{(time.perf_counter() - t0) / 3:.2f}s/step (incl. warm-up)")
        _exit_now(0)
    if args.time_steps:
        step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.time_steps):
            step()
        torch.cuda.synchronize()
        per = (time.perf_counter() - t0) / args.time_steps
        t1 = time.perf_counter()
        val_mae(model, W, splits["val"])
        v = time.perf_counter() - t1
        ep = per * steps + v
        print(f"TIMING {tag}: {per * 1000:.0f} ms/step, val pass {v:.1f}s, epoch of {steps} steps ~{ep / 60:.1f} min, "
              f"{max_epochs} epochs max ~{ep * max_epochs / 60:.0f} min")
        _exit_now(0)

    best, best_state, bad, log = float("inf"), None, 0, []
    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        losses = [step() for _ in range(steps)]
        v = val_mae(model, W, splits["val"])
        log.append({"epoch": epoch, "train_mae": float(np.mean(losses)), "val_mae": v,
                    "seconds": time.perf_counter() - t0})
        mark = ""
        if v < best - 1e-4:
            best, best_state, bad, mark = v, copy.deepcopy(model.state_dict()), 0, " *"
            torch.save({"state": best_state, "args": vars(args), "cols": cols, "epoch": epoch, "val_mae": v},
                       out / "checkpoints" / f"{tag}.pt")
        else:
            bad += 1
        print(f"epoch {epoch:3d}  train {log[-1]['train_mae']:.3f}  val {v:.3f}  "
              f"{log[-1]['seconds']:.0f}s{mark}", flush=True)
        pd.DataFrame(log).to_csv(out / "logs" / f"{tag}.csv", index=False)
        if bad >= tc["patience"]:
            break
    total_min = (time.perf_counter() - t_start) / 60
    model.load_state_dict(best_state)

    rows = []
    for split in ("val", "test"):
        idx = splits[split]
        pred = predict(model, W, idx)
        np.savez_compressed(out / "preds" / f"{tag}_{split}.npz", pred=pred, idx=idx,
                            tau=t.times[idx].to_numpy().astype("datetime64[s]"), gap=task["gap_hours"])
        if task["gap_hours"] == 24:
            rows += evaluate(tag, split, pred, t, idx)
        else:  # horizon ablation: evaluate on its own target window
            from ftr.forecast_eval import scores
            j = idx[:, None] + task["gap_hours"] + np.arange(24)[None, :]
            y = t.speed[j]
            rows.append({"model": tag, "split": split, "slice": "all", "days": len(idx),
                         **scores(pred, y, t.mask[j] & ~np.isnan(y))})
    res = pd.DataFrame(rows)
    res["epochs"] = len(log)
    res["best_epoch"] = int(np.argmin([r["val_mae"] for r in log]) + 1)
    res["train_minutes"] = round(total_min, 1)
    res["params"] = n_par
    path = out / "metrics" / "forecast_dl.csv"
    if path.exists():
        old = pd.read_csv(path)
        res = pd.concat([old[old["model"] != tag], res], ignore_index=True)
    res.to_csv(path, index=False, float_format="%.4f")
    view = res[(res.model == tag) & res["slice"].isin(["all", "peak", "holiday"])]
    print(view[["split", "slice", "mae", "rmse", "mape", "days"]].round(3).to_string(index=False))
    print(f"{tag}: best val MAE {best:.3f} at epoch {res['best_epoch'].iloc[-1]}, {len(log)} epochs, {total_min:.1f} min")
    (out / "logs" / f"{tag}_args.json").write_text(json.dumps(vars(args), indent=2), "utf-8")
    _exit_now(0)  # before the cuDNN RNN objects of this frame are freed, see _exit_now
    return 0


def _exit_now(code: int) -> None:
    """Exit without interpreter or DLL teardown.

    On Windows, cuDNN's RNN state crashes the process with 0xC0000409 during DLL unload,
    after every file is written, which scripts would read as a failure. ``os._exit`` still
    runs DLL detach (ExitProcess), so on Windows the process is ended with TerminateProcess.
    All outputs are closed by now.
    """
    import os

    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p  # pseudo-handle; needs 64-bit types
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.TerminateProcess(k32.GetCurrentProcess(), code)
    os._exit(code)


if __name__ == "__main__":
    _exit_now(main())
