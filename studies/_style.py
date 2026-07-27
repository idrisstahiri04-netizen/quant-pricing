"""Shared plotting style.

Categorical hues are assigned in fixed order and never cycled, so a method
keeps its colour across every figure in the repo. The palette was checked for
colour-vision-deficiency separation (worst adjacent pair dE 9.1 under protanopia)
and each series is additionally distinguished by marker shape and a direct
label -- identity is never carried by colour alone.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GUIDE = "#b8b7b2"

# Fixed categorical order: blue, orange, aqua, yellow.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GUIDE,
            "axes.labelcolor": INK_MUTED,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GUIDE,
            "grid.alpha": 0.35,
            "grid.linewidth": 0.6,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "text.color": INK,
            "font.size": 10,
            "lines.linewidth": 2.0,
            "lines.markersize": 6.5,
            "legend.frameon": False,
            "figure.dpi": 140,
        }
    )


def reference_slope(ax, x0, y0, order, x1, label):
    """Draw a dashed guide of the given theoretical order for visual comparison."""
    y1 = y0 * (x1 / x0) ** (-order)
    ax.plot([x0, x1], [y0, y1], ls="--", lw=1.2, color=GUIDE, zorder=1)
    ax.annotate(
        label,
        xy=(x1, y1),
        xytext=(4, -2),
        textcoords="offset points",
        color=INK_MUTED,
        fontsize=9,
        va="top",
    )


def direct_label(ax, x, y, text, color, dy=0.0):
    """Label a series at its right-hand end, so the legend is not load-bearing.

    ``dy`` nudges the label vertically (in points) to separate series whose
    endpoints land close together on a log axis.
    """
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(6, dy),
        textcoords="offset points",
        color=color,
        fontsize=9,
        fontweight="semibold",
        va="center",
    )


__all__ = [
    "apply_style",
    "direct_label",
    "reference_slope",
    "SERIES",
    "MARKERS",
    "INK_MUTED",
    "plt",
]
