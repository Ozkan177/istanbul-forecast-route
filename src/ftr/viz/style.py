"""Shared figure style: one fixed colour per method, a one-hue sequential ramp, quiet axes.

Colours are the first six slots of the dataviz reference categorical palette, in its
validated order (adjacent pairs clear the colour-vision-deficiency gates). Every method
keeps its colour in every figure. Slots 2-5 are below 3:1 contrast on white, so figures
always carry a legend and, where it fits, direct labels. Ground truth uses the primary ink.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

METHOD_COLOURS = {
    "histavg": "#257de0",   # 1 blue
    "lgbm": "#f47230",      # 2 orange
    "gwnet": "#00b894",     # 3 aqua
    "lstm": "#f2a600",      # 4 yellow
    "snaive": "#ee7fac",    # 5 magenta
    "freeflow": "#008a17",  # 6 green
    "real": INK, "oracle": INK,
}
METHOD_LABELS = {
    "histavg": "Historical average", "lgbm": "LightGBM", "gwnet": "Graph WaveNet", "lstm": "LSTM",
    "snaive": "Seasonal naive", "freeflow": "Free flow", "real": "Observed", "oracle": "Oracle",
}
# sequential blue ramp, light (slow / low) -> dark (fast / high)
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def apply() -> None:
    plt.rcParams.update({
        # STIX ships with matplotlib and matches the Times text of the IEEE paper
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
        "pdf.fonttype": 42,  # TrueType; IEEE does not accept Type 3 fonts
        "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_2,
        "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def colour(method: str) -> str:
    return METHOD_COLOURS.get(method.split("_")[0], INK_2)


def label(method: str) -> str:
    base = method.split("_")[0]
    name = METHOD_LABELS.get(base, method)
    return name if base == method else f"{name} ({method[len(base) + 1:].replace('_', ' ')})"


def save(fig, path_noext: Path) -> None:
    path_noext.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_noext.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path_noext.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
