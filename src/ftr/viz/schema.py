"""Method overview figure: data -> day-ahead forecast -> edge speeds -> TD-A* -> regret.

    .venv\\Scripts\\python -m ftr.viz.schema

Drawn at the width of both IEEE columns (7.16 in), so the font sizes are the printed ones.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ftr.config import load_config
from ftr.viz import style

W, H = 7.16, 1.80          # figure size in inches; box coordinates below are inches too
BW, BH, GAP = 1.24, 0.68, 0.22
ACCENT, ACCENT_EDGE = "#eaf3fd", "#84b9f3"


def box(ax, col: int, y: float, title: str, body: str, accent: bool = False) -> None:
    x = 0.04 + col * (BW + GAP)
    ax.add_patch(FancyBboxPatch((x, y), BW, BH, boxstyle="round,pad=0,rounding_size=0.05", lw=0.8,
                                fc=ACCENT if accent else "white", ec=ACCENT_EDGE if accent else style.AXIS))
    ax.text(x + BW / 2, y + BH - 0.07, title, ha="center", va="top", fontsize=8.5, fontweight="bold",
            color=style.INK)
    ax.text(x + BW / 2, y + BH - 0.25, body, ha="center", va="top", fontsize=7.5, color=style.INK,
            linespacing=1.2)


def arrow(ax, p0, p1) -> None:
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=style.INK_2,
                                 shrinkA=1, shrinkB=1))


def main() -> int:
    cfg = load_config()
    r = cfg["routing"]
    style.apply()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    top, bot = 1.08, 0.04
    left = lambda c: 0.04 + c * (BW + GAP)  # noqa: E731
    mid = lambda c: left(c) + BW / 2  # noqa: E731

    box(ax, 0, top, "Data", "IBB hourly cell speeds\nERA5 weather\npublic holidays, bayram")
    box(ax, 1, top, "Forecast", "at 00:00 of day $t$, from\nthe last 168 hours:\n24 speeds of day $t+1$", accent=True)
    box(ax, 2, top, "Cell to edge", "length share of each cell\n" r"OSM speed $\times$ cell ratio" "\n(Eq. 1)")
    box(ax, 3, top, "Routing", "time-dependent A*\nspeeds change\nevery hour")
    box(ax, 4, top, "Re-timing", "same route, driven\nthrough the measured\nspeeds of that day")
    box(ax, 1, bot, "Forecast error", "MAE, RMSE, MAPE\nagainst the measured\ncell speeds")
    box(ax, 3, bot, "Oracle route", "same A*, planned on\nthe measured speeds\nof that day")
    box(ax, 4, bot, "Routing regret", "real time of the route\nminus real time of the\noracle route (Eq. 2)", accent=True)
    for c in range(4):
        arrow(ax, (left(c) + BW, top + BH / 2), (left(c + 1), top + BH / 2))
    arrow(ax, (mid(1), top), (mid(1), bot + BH))
    arrow(ax, (mid(4), top), (mid(4), bot + BH))
    arrow(ax, (left(3) + BW, bot + BH / 2), (left(4), bot + BH / 2))
    ax.text(mid(1) + 0.07, (top + bot + BH) / 2, "cell speeds", ha="left", va="center", fontsize=7.5, color=style.INK_2)
    ax.text(mid(4) - 0.07, (top + bot + BH) / 2, f"{r['n_od_pairs']:,} test trips", ha="right", va="center",
            fontsize=7.5, color=style.INK_2)
    style.save(fig, cfg["paths"]["outputs"] / "figures" / "method_schema")
    print("written outputs/figures/method_schema.png/.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
