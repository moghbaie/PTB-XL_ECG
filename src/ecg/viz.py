"""Shared figure style. Class colours are fixed per entity, never by rank.

Palette: categorical slots 1-3 of the dataviz reference palette, validated
(light surface): CVD ΔE >= 12.6, normal-vision ΔE >= 28. Orange and aqua are
below 3:1 contrast on white, so every figure carries direct labels or a legend
plus a table in the notebook.
"""
import matplotlib as mpl

CLASS_COLORS = {"SR": "#257de0", "AF": "#f47230", "OTHER": "#00b894"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })
