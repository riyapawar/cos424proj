"""Slide image: the write network beside a taxonomy of the writes. Run after make_network.py, from the repository root."""
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg

OUT = "presentation/images/new"
s = pd.read_parquet("research/miguel_snapshot/data/processed/saves.parquet")
c = s.regime.replace({"probe": "other"}).value_counts(); pages = s.assign(r=s.regime.replace({"probe": "other"})).groupby("r").page_key.nunique()
ROWS = [("sec-burst", "SEC link burst", "#f47230", "The 18 June lookup: SEC and Investor.gov\ncontent posted in bulk"),
        ("task-relay", "Lookup-task pages", "#257de0", "Pages tied to a named timed lookup task:\nanswers, timing, checks"),
        ("coordination", "Coordination pages", "#00b894", "Generic relay pages used to pass\nmessages between runs"),
        ("link-cache", "Link caches", "#f2a600", "Lists of URLs and chained link pages"),
        ("other", "Other / test", "#9a9a9a", "Test pages and unclassified saves")]
INK, SUB = "#191919", "#666666"
for src in ("write_network", "write_network_no_default_pages"):
    fig = plt.figure(figsize=(16, 7.6), dpi=200)
    axn = fig.add_axes([0.0, 0.0, 0.64, 1.0]); axn.imshow(mpimg.imread(f"{OUT}/{src}.png")); axn.axis("off")
    ax = fig.add_axes([0.655, 0.08, 0.33, 0.74]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, len(ROWS))
    fig.text(0.655, 0.905, "What the writes were", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.655, 0.862, f"All {len(s):,} saves by type (bar = share of saves)", fontsize=12.5, color=SUB)
    mx = c.max()
    for i, (k, name, col, desc) in enumerate(ROWS):
        y = len(ROWS) - 1 - i
        ax.text(0, y + 0.80, name, fontsize=15, fontweight="bold", color=INK, va="center")
        ax.barh(y + 0.52, 0.5 * c[k] / mx, height=0.22, color=col, left=0)
        ax.text(0.5 * c[k] / mx + 0.02, y + 0.52, f"{c[k]:,} saves  ({c[k] / len(s):.0%})", fontsize=13, fontweight="bold", color=INK, va="center")
        ax.text(0, y + 0.19, f"{desc}", fontsize=11.5, color=SUB, va="center", linespacing=1.25)
        ax.text(1.0, y + 0.80, f"{pages[k]:,} pages", fontsize=11.5, color=SUB, va="center", ha="right")
    fig.text(0.655, 0.025, "The network uses the 13,599 signed saves;", fontsize=10, color=SUB)
    fig.text(0.655, 0.0, "899 anonymous saves cannot be linked to a writer.", fontsize=10, color=SUB, va="bottom")
    fig.savefig(f"{OUT}/{src}_with_taxonomy.png", facecolor="white"); plt.close(fig)
print("ok", c.to_dict())
