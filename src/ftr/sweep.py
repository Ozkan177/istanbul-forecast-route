"""Small validation sweep for the LSTM (learning rate x hidden size, at most 6 runs).

    .venv\\Scripts\\python -m ftr.sweep

Each setting is trained with ftr.train under the tag lstm_lr<lr>_h<hidden>; the default
setting reuses the main "lstm" run. Selection is by validation MAE only; test MAE is
reported for completeness. Results: outputs/metrics/sweep_lstm.csv.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from ftr.config import load_config

LRS = [5e-4, 1e-3, 2e-3]
HIDDEN = [64, 128]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["outputs"])
    d_lr, d_h = cfg["train"]["lr"], cfg["models"]["lstm"]["hidden"]
    rows = []
    for lr in LRS:
        for h in HIDDEN:
            default = abs(lr - d_lr) < 1e-12 and h == d_h
            tag = "lstm" if default else f"lstm_lr{lr:g}_h{h}"
            if not (out / "preds" / f"{tag}_test.npz").exists():
                cmd = [sys.executable, "-m", "ftr.train", "--model", "lstm", "--tag", tag,
                       "--lr", str(lr), "--hidden", str(h)]
                print(">>", " ".join(cmd[1:]), flush=True)
                subprocess.run(cmd, check=True)
            rows.append({"tag": tag, "lr": lr, "hidden": h, "default": default})
    dl = pd.read_csv(out / "metrics" / "forecast_dl.csv")
    a = dl[dl["slice"] == "all"].pivot_table(index="model", columns="split", values="mae")
    meta = dl.drop_duplicates("model").set_index("model")[["best_epoch", "epochs", "train_minutes", "params"]]
    res = pd.DataFrame(rows).set_index("tag")
    res = res.join(a.rename(columns={"val": "val_mae", "test": "test_mae"})).join(meta)
    res = res.sort_values("val_mae")
    res.to_csv(out / "metrics" / "sweep_lstm.csv", float_format="%.4f")
    print(res.round(3).to_string())
    best = res.index[0]
    print(f"best by validation: {best} (lr {res.loc[best, 'lr']:g}, hidden {res.loc[best, 'hidden']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
