"""Ablation runs: retrain the deep model without one ingredient and compare forecast error and regret.

    .venv\\Scripts\\python -m ftr.ablations --model gwnet
    .venv\\Scripts\\python -m ftr.ablations --model lstm --only noholiday noweather

Training ablations (tag = <model>_<name>):
  noholiday  holiday flags dropped and the historical-average prior ignores holidays
  noweather  weather features dropped
  nograph    Graph WaveNet with identity supports (gwnet only)
  h1day      horizon: forecast the 24 h right after the issue time (gap 0 h)
  h7day      horizon: forecast the day one week ahead (gap 144 h)
Routing ablation:
  rawspeed   edge speeds from raw cell speeds instead of the ratio method
Every ablation of a model goes through one regret run with the same OD queries, so the
regret numbers are comparable. Results: outputs/metrics/ablations.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from ftr.config import load_config

TRAIN_ABLATIONS = {
    "noholiday": ["--no-holiday"],
    "noweather": ["--no-weather"],
    "nograph": ["--no-graph"],
    "h1day": ["--gap-hours", "0"],
    "h7day": ["--gap-hours", "144"],
}


def run_train(model: str, name: str, extra: list[str], train_args: list[str]) -> None:
    import subprocess

    cmd = [sys.executable, "-m", "ftr.train", "--model", model, "--tag", f"{model}_{name}", *extra, *train_args]
    print(">>", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


def run_regret(methods: list[str], out: str, speed_method: str = "ratio") -> None:
    import subprocess

    cmd = [sys.executable, "-m", "ftr.routing.regret", "--methods", *methods, "--out", out,
           "--speed-method", speed_method]
    print(">>", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="gwnet", choices=["lstm", "gwnet"])
    ap.add_argument("--only", nargs="*", default=None, help="subset of ablation names")
    ap.add_argument("--skip-training", action="store_true", help="reuse existing ablation predictions")
    ap.add_argument("--retrain", action="store_true", help="train even if predictions already exist")
    ap.add_argument("--train-args", default="", help='extra ftr.train arguments, e.g. "--lr 0.002 --hidden 128"')
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["outputs"])
    names = args.only or [*TRAIN_ABLATIONS, "rawspeed"]
    if args.model != "gwnet":
        names = [n for n in names if n != "nograph"]
    train_names = [n for n in names if n in TRAIN_ABLATIONS]

    if not args.skip_training:
        import shlex

        for n in train_names:
            done = (out / "preds" / f"{args.model}_{n}_test.npz").exists()
            if done and not args.retrain:
                print(f"{args.model}_{n}: predictions exist, not retrained (use --retrain)")
                continue
            run_train(args.model, n, TRAIN_ABLATIONS[n], shlex.split(args.train_args))

    tags = [f"{args.model}_{n}" for n in train_names]
    run_regret(["histavg", args.model, *tags], out=f"regret_ablation_{args.model}")
    if "rawspeed" in names:
        run_regret(["histavg", args.model], out=f"regret_rawspeed_{args.model}", speed_method="raw")

    dl = pd.read_csv(out / "metrics" / "forecast_dl.csv")
    rg = pd.read_csv(out / "metrics" / f"regret_ablation_{args.model}.csv").set_index("method")
    rows = []
    for tag, name in [(args.model, "full model"), *zip(tags, train_names)]:
        d = dl[(dl.model == tag) & (dl.split == "test")].set_index("slice")
        rows.append({
            "ablation": name, "model": tag,
            "test_mae": d.loc["all", "mae"] if "all" in d.index else None,
            "test_mae_peak": d.loc["peak", "mae"] if "peak" in d.index else None,
            "test_mae_jan1": d.loc["holiday", "mae"] if "holiday" in d.index else None,
            "mean_regret_s": rg.loc[tag, "mean_regret_s"] if tag in rg.index else None,
            "p90_regret_s": rg.loc[tag, "p90_regret_s"] if tag in rg.index else None,
            "mean_eta_err_pct": rg.loc[tag, "mean_eta_err_pct"] if tag in rg.index else None,
        })
    if "rawspeed" in names:
        raw = pd.read_csv(out / "metrics" / f"regret_rawspeed_{args.model}.csv").set_index("method")
        full = next(r for r in rows if r["ablation"] == "full model")
        rows.append({"ablation": "rawspeed", "model": args.model, "test_mae": full["test_mae"],
                     "test_mae_peak": full["test_mae_peak"], "test_mae_jan1": full["test_mae_jan1"],
                     "mean_regret_s": raw.loc[args.model, "mean_regret_s"],
                     "p90_regret_s": raw.loc[args.model, "p90_regret_s"],
                     "mean_eta_err_pct": raw.loc[args.model, "mean_eta_err_pct"]})
    res = pd.DataFrame(rows)
    path = out / "metrics" / "ablations.csv"
    if path.exists():
        old = pd.read_csv(path)
        res = pd.concat([old[~old["model"].str.startswith(args.model)], res], ignore_index=True)
    res.to_csv(path, index=False, float_format="%.4f")
    print(res.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
