"""Plot style shared by the notebooks: one look, and the same colour always means the same thing.

    MAJ  blue    the majority answer (what most other agents hold)
    MIN  orange  a minority answer
    CHK  aqua    agents that say they checked the source themselves
    GREY         everything else (reference lines, "no basis given", ...)
"""
from __future__ import annotations

import matplotlib.pyplot as plt

MAJ, MIN, CHK = "#2a78d6", "#eb6834", "#1baf7a"
GREY, INK, MUTED = "#9a9893", "#0b0b0b", "#52514e"


def setup() -> None:
    """Thin marks, light grid, no top/right frame."""
    plt.rcParams.update({
        "figure.figsize": (8, 3.6), "figure.dpi": 110, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GREY, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2, "legend.frameon": False,
    })


def time_axis(ax) -> None:
    """Readable UTC time ticks: '20 Jun / 04:00'."""
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M", tz="UTC"))
