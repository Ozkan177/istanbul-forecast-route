"""Method overview figure: data -> day-ahead forecast -> edge speeds -> TD-A* -> regret.

    .venv\\Scripts\\python -m ftr.viz.schema
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ftr.config import load_config
from ftr.viz import style

BOX = dict(boxstyle="round,pad=0.02,rounding_size=0.015", lw=1.0)


def box(ax, x, y, w, h, title, body, fc="#ffffff", ec=style.AXIS):
    ax.add_patch(FancyBboxPatch((x, y), w, h, fc=fc, ec=ec, **BOX))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=9, fontweight="bold",
            color=style.INK)
    ax.text(x + w / 2, y + h - 0.085, body, ha="center", va="top", fontsize=7.5, color=style.INK_2,
            linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, text=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.2,
                                 color=style.INK_2, shrinkA=2, shrinkB=2))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.02, text, ha="center", va="bottom", fontsize=7,
                color=style.INK_2)


def main() -> int:
    cfg = load_config()
    style.apply()
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set(xlim=(-0.03, 1.65), ylim=(0.04, 0.96))
    ax.axis("off")
    accent = "#eaf3fd"
    w, h = 0.25, 0.30
    top, bot = 0.62, 0.10
    box(ax, 0.00, top, w, h, "Data", "IBB hourly speeds\n516 geohash-6 cells\n2021-06 to 2025-01\n"
        "Open-Meteo weather\nTR holidays, bayram, arife")
    box(ax, 0.34, top, w, h, "Day-ahead forecast", "issue 00:00 of day t\ninput: 168 h before\n"
        "target: 24 h of day t+1\n+ target-day calendar, weather")
    box(ax, 0.68, top, w, h, "Forecasters", "free flow, hist. average,\nseasonal naive, LightGBM\n"
        "LSTM, Graph WaveNet\n(prior + learned correction)", fc=accent, ec="#84b9f3")
    box(ax, 1.02, top, w, h, "Cell -> edge speeds", "OSM drive network\n60.5k nodes, 152k edges\n"
        "25 m samples -> cell shares\nOSM speed x cell speed ratio")
    box(ax, 1.36, top, w, h, "Time-dependent A*", "FIFO step speeds per hour\nCSR arrays + heapq\n"
        "admissible heuristic\n(distance / max speed)")
    # bottom row, right to left: re-time (under TD-A*) -> regret <- oracle; forecast error under col 2
    box(ax, 1.36, bot, w, h, "Re-time", "drive the planned route\nthrough the speeds that\n"
        "actually happened that day")
    box(ax, 1.02, bot, w, h, "Routing regret", "real time(method route)\n- real time(oracle route)\n"
        f"{cfg['routing']['n_od_pairs']:,} trips >= {cfg['routing']['min_od_km']:.0f} km, 06-22 h",
        fc=accent, ec="#84b9f3")
    box(ax, 0.68, bot, w, h, "Oracle", "TD-A* on the real\nspeeds of the day\n= best possible route")
    box(ax, 0.34, bot, w, h, "Forecast error", "masked MAE / RMSE / MAPE\noverall, peak hours,\nholidays",
        fc=accent, ec="#84b9f3")
    mid, bmid = top + h / 2, bot + h / 2
    for x in (0.23, 0.59, 0.93, 1.27):
        arrow(ax, x + (0.02 if x == 0.23 else 0), mid, x + 0.09, mid)
    gap_mid = (top + bot + h) / 2
    arrow(ax, 1.36 + w / 2, top, 1.36 + w / 2, bot + h)
    ax.text(1.36 + w / 2 - 0.012, gap_mid, "planned route", ha="right", va="center", fontsize=7, color=style.INK_2)
    arrow(ax, 1.36, bmid, 1.27, bmid)
    arrow(ax, 0.93, bmid, 1.02, bmid)
    arrow(ax, 0.68 + w / 2 - 0.04, top, 0.34 + w / 2 + 0.04, bot + h)
    ax.text(0.57, gap_mid, "cell speeds [24, N]", ha="right", va="center", fontsize=7, color=style.INK_2)
    fig.tight_layout()
    style.save(fig, cfg["paths"]["outputs"] / "figures" / "method_schema")
    print("written outputs/figures/method_schema.png/.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
