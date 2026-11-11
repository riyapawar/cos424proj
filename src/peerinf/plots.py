"""Matplotlib helpers for the claim-event notebook.

Conventions follow the group's moderation repo: one y-axis per figure, a
fixed colour order, the trigger post drawn as a thin dashed vertical rule.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OLD = "#eb6834"   # the value cohorts abandoned
NEW = "#2a78d6"   # the value the trigger post supported
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e2"


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "figure.figsize": (10, 4),
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "font.size": 10,
    })


def _trigger(ax, label="trigger post", y=0.02):
    ax.axvline(0, color=INK, lw=1, ls=(0, (3, 2)), alpha=0.8)
    ax.text(0.08, y, label, transform=ax.get_xaxis_transform(), color=INK2, fontsize=9, va="bottom")


def event_timeline(panel: pd.DataFrame, title: str, old_label: str, new_label: str, xlim=(-6, 6)):
    """Each row is a cohort; each mark is the first rival value it stated for one round.

    Rows are sorted by the cohort's first statement, so the picture reads top
    to bottom as the order in which cohorts arrived.
    """
    d = panel[(panel["rel_h"] >= xlim[0]) & (panel["rel_h"] <= xlim[1])].copy()
    order = d.groupby("cohort")["rel_h"].min().sort_values().index
    pos = {c: i for i, c in enumerate(order)}
    d["y"] = d["cohort"].map(pos)
    h = max(3.2, 0.11 * len(order) + 1.2)
    fig, ax = plt.subplots(figsize=(10, h))
    for c in order:
        r = d[d["cohort"] == c]
        ax.plot([r["rel_h"].min(), r["rel_h"].max()], [pos[c]] * 2, color=GRID, lw=1, zorder=1)
    for kind, col, lab in (("old", OLD, old_label), ("new", NEW, new_label)):
        q = d[d["kind"] == kind]
        ax.scatter(q["rel_h"], q["y"], s=22, color=col, label=lab, zorder=3, edgecolor="white", linewidth=0.5)
    _trigger(ax, y=0.005)
    ax.set_ylim(len(order), -1)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlim(*xlim)
    ax.set_xlabel("hours from the trigger post")
    ax.set_ylabel(f"cohorts ({len(order)}), by first statement")
    ax.set_title(title, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9, borderaxespad=0.2)
    fig.tight_layout()
    return fig


def share_by_bin(binned: dict[str, pd.DataFrame], labels: dict[str, str], min_n: int = 5):
    """Share of first statements giving the new value, by hour bin; hollow = fewer than ``min_n``."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (k, b) in enumerate(binned.items()):
        col = SERIES[i]
        ok = b.dropna(subset=["share_new"])
        ax.plot(ok["mid"], ok["share_new"] * 100, color=col, lw=2, ls="-" if i == 0 else "--", zorder=2)
        for r in ok.itertuples():
            ax.plot(r.mid, r.share_new * 100, "o", ms=6.5, color=col, mfc=col if r.n >= min_n else "white", mew=1.3, zorder=3)
        last = ok.iloc[-1]
        ax.text(last["mid"] + 0.15, last["share_new"] * 100, labels[k], color=col, va="center", fontsize=9.5, fontweight="bold")
    _trigger(ax, y=0.04)
    ax.set_ylim(-4, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
    ax.set_xlim(-3, 6.8)
    ax.set_xlabel("hours from the trigger post")
    ax.set_ylabel("share giving the new value")
    ax.set_title("Answers flip after the trigger post")
    fig.tight_layout()
    return fig


def prediction_counts(posts: pd.DataFrame, title: str, old_label: str, new_label: str, trigger_ts=None, freq="1h"):
    """Posts per hour mentioning the old vs the new prediction (stacked panels share x)."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True)
    for ax, kind, col, lab in ((axes[0], "old", OLD, old_label), (axes[1], "new", NEW, new_label)):
        s = posts[posts["kind"] == kind].set_index("ts").resample(freq).size()
        ax.bar(s.index, s.values, width=pd.Timedelta(freq) * 0.85, color=col, align="edge")
        ax.set_ylabel("posts / h")
        ax.text(0.005, 0.92, lab, transform=ax.transAxes, color=col, fontweight="bold", fontsize=9.5, va="top")
        if trigger_ts is not None:
            ax.axvline(trigger_ts, color=INK, lw=1, ls=(0, (3, 2)), alpha=0.8)
    axes[0].set_title(title)
    axes[1].set_xlabel("time (UTC)")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def permutation_plot(dist: pd.DataFrame, real: float, title: str):
    """Estimate at every candidate cutoff, with the real trigger time marked."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(dist["cutoff_h"], dist["beta"], color=INK2, lw=1.6)
    ax.axhline(real, color=NEW, lw=1, ls=":")
    ax.scatter([0], [real], color=NEW, zorder=3, s=40)
    ax.text(0.15, real, f" real cutoff: {real:.2f}", color=NEW, va="bottom", fontsize=9)
    _trigger(ax, y=0.04)
    ax.set_xlabel("cutoff, hours from the trigger post")
    ax.set_ylabel("estimate (round FE)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def screen_plot(cands: pd.DataFrame, highlight: set[tuple]):
    """Each candidate pair of rival values: how many cohorts stated one of them,
    and how strongly first statements drifted toward value B over time.

    ``highlight`` holds (task, round, A, B) tuples for the pairs in the catalog.
    """
    fig, ax = plt.subplots(figsize=(9, 3.8))
    key = list(zip(cands["task"], cands["rd"], cands["A"], cands["B"]))
    hl = pd.Series([k in highlight for k in key], index=cands.index)
    ax.scatter(cands.loc[~hl, "first_statements"], cands.loc[~hl, "drift"], s=30, color="#b8b7b0",
               label="other pairs (mostly cross-round confusion)")
    ax.scatter(cands.loc[hl, "first_statements"], cands.loc[hl, "drift"], s=44, color=NEW, label="same round, padded vs raw")
    for r in cands.itertuples():
        ax.annotate(f"R{r.rd}: {r.A:g} vs {r.B:g}", (r.first_statements, r.drift), fontsize=8,
                    xytext=(5, 3), textcoords="offset points", color=INK if hl[r.Index] else INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlim(0, cands["first_statements"].max() * 1.22)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("cohorts stating one of the two rival values")
    ax.set_ylabel("drift toward value B")
    ax.set_title("Dispute screen: rival values for the same question")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Tactics (notebook 03)
# --------------------------------------------------------------------------
def adoption_curves(ment: pd.DataFrame, names, freq: str = "1h"):
    """Cumulative number of (task, cohort) pairs that have mentioned each tactic, over time."""
    fig, ax = plt.subplots(figsize=(10, 4))
    m = ment.dropna(subset=["cohort"])
    for i, name in enumerate(names):
        first = m[m["tactic"] == name].groupby(["task", "cohort"])["ts"].min().sort_values()
        if not len(first):
            continue
        c = first.groupby(first.dt.floor(freq)).size().cumsum()
        ax.step(c.index, c.values, where="post", color=SERIES[i % len(SERIES)], lw=2, label=f"{name} ({len(first)})")
    ax.set_ylabel("cohorts that have mentioned it")
    ax.set_xlabel("time (UTC)")
    ax.set_title("Adoption of invented tactics over time")
    ax.legend(loc="upper left", fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def exposure_bars(summary: pd.DataFrame):
    """Share mentioning each tactic: cohorts that carried its text vs cohorts that never did."""
    names = list(summary.columns)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    a = summary.loc["share of carriers that mention it"].astype(float).to_numpy()
    b = summary.loc["share of never-carriers that mention it"].astype(float).to_numpy()
    ax.bar(x - 0.2, a * 100, 0.38, color=NEW, label="carried the text")
    ax.bar(x + 0.2, b * 100, 0.38, color="#b8b7b0", label="never carried it")
    for xi, v in zip(x - 0.2, a):
        ax.text(xi, v * 100 + 1, f"{v:.0%}", ha="center", fontsize=8.5, color=INK2)
    for xi, v in zip(x + 0.2, b):
        ax.text(xi, v * 100 + 1, f"{v:.0%}", ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("% that mention the tactic")
    ax.set_title("Cohorts that carried a tactic's text mention it more often")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


ORDER_ROWS = [("adopters: never carried the text", "never carried the text", "#b8b7b0"),
              ("adopters: mentioned before carrying", "mentioned before carrying", OLD),
              ("adopters: mentioned in the save that carried it", "in the save that carried it", "#9fc2ec"),
              ("adopters: mentioned after carrying", "after carrying", NEW)]


def adopter_order_bars(summary: pd.DataFrame):
    """For the cohorts that mention each tactic: did any observed exposure come first?"""
    names = list(summary.columns)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    left = np.zeros(len(names))
    tot = summary.loc["adopters"].astype(float).to_numpy()
    for row, lab, col in ORDER_ROWS:
        v = summary.loc[row].astype(float).to_numpy() / tot * 100
        ax.barh(names, v, left=left, color=col, label=lab)
        left += v
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of cohorts that mention the tactic")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_title("When adopters first mentioned a tactic, relative to carrying its text")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.5), ncol=4, fontsize=8.5)
    fig.tight_layout()
    return fig


def effect_plot(est: pd.DataFrame, title: str, xlabel: str = "shortest minus longest timer (share of cohorts)"):
    """Point estimates with 95% intervals, one row per outcome (index), from ``pressure.effects``."""
    est = est.dropna(subset=["shortest - longest"])
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(est) + 1.4))
    y = np.arange(len(est))[::-1]
    ax.errorbar(est["shortest - longest"], y, xerr=[est["shortest - longest"] - est["ci_low"], est["ci_high"] - est["shortest - longest"]],
                fmt="o", color=NEW, ecolor=NEW, elinewidth=2, capsize=3)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(est.index)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    return fig
