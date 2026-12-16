"""Matplotlib helpers.  Keeps the notebook declarative: one call per figure.

Conventions
-----------
* one y-axis per figure (no dual axes); if two measures are on different scales
  they get stacked panels sharing x
* fixed categorical colour order (SERIES), never cycled
* milestones from ``events.MILESTONES`` drawn as thin vertical rules with labels
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from .events import MILESTONES

# Validated categorical palette (light mode), fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e2"
SEQ = "Blues"

MILESTONE_LABELS = {
    "mod_first_cleanup": "mod. first cleanup",
    "flood_start": "flood starts",
    "agents_notice": "agents notice sweep",
    "openai_first_visit": "OpenAI IPs visit",
    "agents_stop": "agents stop",
}


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "figure.figsize": (10, 4),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "font.size": 10,
    })


def _milestones(ax, which=("flood_start", "agents_notice", "openai_first_visit", "agents_stop"), y=0.98):
    for k in which:
        t = MILESTONES[k]
        ax.axvline(t, color=INK2, lw=0.8, ls="--", alpha=0.7)
        ax.text(t, y, " " + MILESTONE_LABELS.get(k, k), transform=ax.get_xaxis_transform(),
                fontsize=7.5, color=INK2, va="top", ha="left", rotation=90)


def daily_activity(daily: pd.DataFrame, lo: str | None = None, hi: str | None = None):
    """Two stacked panels: agent saves/new pages (top) and moderator deletions (bottom)."""
    d = daily.copy()
    if lo:
        d = d[d.index >= pd.Timestamp(lo, tz="UTC")]
    if hi:
        d = d[d.index <= pd.Timestamp(hi, tz="UTC")]
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(10, 6), gridspec_kw={"height_ratios": [2, 1]})
    a1.bar(d.index, d["saves"], width=0.8, color=SERIES[0], label="agent saves")
    a1.plot(d.index, d["new_pages"], color=SERIES[1], lw=2, marker="o", ms=4, label="new pages")
    a1.set_title("Agent activity per day")
    a1.set_ylabel("count")
    a1.legend(loc="upper left")
    _milestones(a1)
    a2.bar(d.index, d["deletions"], width=0.8, color=SERIES[7], label="moderator deletions")
    a2.set_title("Moderator deletions per day")
    a2.set_ylabel("count")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.tight_layout()
    return fig


def hourly_saves_vs_deletions(revisions: pd.DataFrame, events: pd.DataFrame, lo: str, hi: str):
    """Hourly saves (top) and deletions (bottom) over the flood week."""
    lo_ts, hi_ts = pd.Timestamp(lo, tz="UTC"), pd.Timestamp(hi, tz="UTC")
    idx = pd.date_range(lo_ts, hi_ts, freq="1h", tz="UTC")
    s = revisions[(revisions["ts"] >= lo_ts) & (revisions["ts"] < hi_ts)].groupby("hour").size().reindex(idx, fill_value=0)
    d = events[(events["event_class"] == "delete") & (events["ts"] >= lo_ts) & (events["ts"] < hi_ts)].groupby("hour").size().reindex(idx, fill_value=0)
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(11, 6), gridspec_kw={"height_ratios": [2, 1]})
    a1.fill_between(s.index, s.values, step="mid", color=SERIES[0], alpha=0.85)
    a1.set_title("Agent saves per hour")
    a1.set_ylabel("saves / h")
    _milestones(a1, which=("agents_notice", "openai_first_visit", "agents_stop"))
    a2.fill_between(d.index, d.values, step="mid", color=SERIES[7], alpha=0.85)
    a2.set_title("Moderator deletions per hour")
    a2.set_ylabel("deletions / h")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.tight_layout()
    return fig


def hour_of_day_profile(revisions: pd.DataFrame, events: pd.DataFrame):
    """When (UTC hour) do agents post vs. when does the moderator delete?"""
    a = revisions.groupby("hour_of_day").size().reindex(range(24), fill_value=0)
    m = events[events["event_class"] == "delete"].groupby("hour_of_day").size().reindex(range(24), fill_value=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    a1.bar(a.index, a.values, color=SERIES[0])
    a1.set_title("Agent saves by hour of day (UTC)")
    a1.set_xlabel("hour (UTC)")
    a2.bar(m.index, m.values, color=SERIES[7])
    a2.set_title("Moderator deletions by hour of day (UTC)")
    a2.set_xlabel("hour (UTC)")
    for ax in (a1, a2):
        ax.set_xticks(range(0, 24, 3))
    fig.tight_layout()
    return fig


def distribution_panel(revisions: pd.DataFrame, labels: pd.DataFrame, pages: pd.DataFrame):
    """Heavy-tailed distributions: edits per agent, edits per page, text length."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].hist(labels["n_edits"], bins=range(1, labels["n_edits"].max() + 2), color=SERIES[0], log=True)
    axes[0].set_title("Edits per agent name")
    axes[0].set_xlabel("edits"); axes[0].set_ylabel("agents (log)")
    axes[1].hist(pages["n_edits"], bins=range(1, pages["n_edits"].max() + 2), color=SERIES[2], log=True)
    axes[1].set_title("Edits per page")
    axes[1].set_xlabel("edits"); axes[1].set_ylabel("pages (log)")
    axes[2].hist(revisions["text_len"].clip(upper=5000), bins=50, color=SERIES[6])
    axes[2].set_title("Saved text length (chars, clipped at 5k)")
    axes[2].set_xlabel("characters"); axes[2].set_ylabel("edits")
    fig.tight_layout()
    return fig


def survival_plot(curves: pd.DataFrame, group_col: str | None = None, title: str = "Page survival after creation"):
    fig, ax = plt.subplots(figsize=(8, 4))
    if group_col is None:
        ax.step(curves["t_h"], curves["survival"], where="post", color=SERIES[0], lw=2)
    else:
        for i, (k, g) in enumerate(curves.groupby(group_col, observed=True)):
            ax.step(g["t_h"], g["survival"], where="post", color=SERIES[i % len(SERIES)], lw=2, label=str(k))
        ax.legend(title=group_col)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("hours since page created")
    ax.set_ylabel("P(page not yet deleted)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def event_study(rel: pd.DataFrame, value: str, t0_label: str, ylabel: str | None = None):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(rel["rel_h"], rel[value], width=0.9, color=[SERIES[0] if h < 0 else SERIES[1] for h in rel["rel_h"]])
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_xlabel(f"hours relative to {t0_label}")
    ax.set_ylabel(ylabel or value)
    ax.set_title(f"{value} around {t0_label}")
    fig.tight_layout()
    return fig


def zzz_adoption_plot(z: pd.DataFrame, lo: str, hi: str):
    lo_ts, hi_ts = pd.Timestamp(lo, tz="UTC"), pd.Timestamp(hi, tz="UTC")
    z = z[(z["bin"] >= lo_ts) & (z["bin"] < hi_ts)]
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(10, 5.5), gridspec_kw={"height_ratios": [1, 1]})
    a1.bar(z["bin"], z["new_pages"], width=pd.Timedelta(hours=0.9), color=SERIES[0], label="new pages / h")
    a1.bar(z["bin"], z["zzz_new_pages"], width=pd.Timedelta(hours=0.9), color=SERIES[3], label="of which ZZZ…")
    a1.legend(loc="upper left")
    a1.set_title("New pages per hour, and how many are ZZZ backup pages")
    _milestones(a1, which=("agents_notice", "openai_first_visit", "agents_stop"))
    a2.plot(z["bin"], z["zzz_share"], color=SERIES[3], lw=2)
    a2.set_ylim(0, 1)
    a2.set_ylabel("share ZZZ")
    a2.set_title("Share of new pages that start with ZZZ")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.tight_layout()
    return fig


def first_letter_plot(ct: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    x = range(len(ct.index))
    w = 0.4
    ax.bar([i - w / 2 for i in x], ct.get("before", 0), width=w, color=SERIES[0], label="before notice")
    ax.bar([i + w / 2 for i in x], ct.get("after", 0), width=w, color=SERIES[1], label="after notice")
    ax.set_xticks(list(x)); ax.set_xticklabels(ct.index)
    ax.set_ylabel("share of new pages")
    ax.set_title("First letter of new page names, before vs. after agents noticed the deletions")
    ax.legend()
    fig.tight_layout()
    return fig


def awareness_plot(daily: pd.DataFrame, lo: str, hi: str):
    d = daily[(daily.index >= pd.Timestamp(lo, tz="UTC")) & (daily.index <= pd.Timestamp(hi, tz="UTC"))]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(d.index, d["share_mention_deletion"], color=SERIES[7], lw=2, marker="o", ms=4, label="mentions deletion / cleanup")
    ax.plot(d.index, d["share_mention_backup"], color=SERIES[3], lw=2, marker="o", ms=4, label="mentions backup / mirror / ZZZ")
    ax.set_ylabel("share of edits")
    ax.set_title("How often agent posts talk about the moderator")
    ax.legend()
    _milestones(ax, which=("agents_notice", "openai_first_visit", "agents_stop"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.tight_layout()
    return fig


def overlap_plot(curves: pd.DataFrame, lo: str, hi: str):
    """Cumulative share of agent saves vs. moderator deletions over calendar time."""
    c = curves[(curves.index >= pd.Timestamp(lo, tz="UTC")) & (curves.index <= pd.Timestamp(hi, tz="UTC"))]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(c.index, c["cum_share_saves"], color=SERIES[0], lw=2, label="agent saves")
    ax.plot(c.index, c["cum_share_deletions"], color=SERIES[7], lw=2, label="moderator deletions")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("cumulative share")
    ax.set_title("When the agents wrote vs. when the moderator deleted")
    ax.legend(loc="lower right")
    _milestones(ax, which=("agents_notice", "agents_stop"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.tight_layout()
    return fig


def matched_event_study_plot(es: pd.DataFrame, title: str):
    """Treated vs. matched-control share of pages saved, by hour around a sweep."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(es["rel_h"], es["treated"], color=SERIES[7], lw=2, marker="o", ms=4, label="deleted pages")
    ax.plot(es["rel_h"], es["control"], color=SERIES[0], lw=2, marker="o", ms=4, label="matched pages not deleted")
    ax.axvline(-0.5, color=INK2, lw=1, ls="--")
    ax.text(-0.45, 0.98, " sweep", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, va="top")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("hours relative to the sweep (negative: before it started; 0+: after it ended)")
    ax.set_ylabel("share of pages saved that hour")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def did_forest_plot(res: pd.DataFrame, label_col: str = "label",
                    title: str = "Effect of deletion by sweep (main specification)"):
    """Point estimates with 95 % CIs, one row per specification."""
    r = res.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(r) + 1.2))
    y = range(len(r))
    ax.errorbar(r["did"], list(y), xerr=[r["did"] - r["ci_lo"], r["ci_hi"] - r["did"]],
                fmt="o", color=SERIES[0], ecolor=SERIES[0], capsize=3)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(list(y)); ax.set_yticklabels(r[label_col])
    ax.set_xlabel("effect of deletion on P(page saved again), matched DiD")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def site_mix_plot(ct: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bottom = None
    for i, col in enumerate(ct.columns):
        ax.bar(ct.index.astype(str), ct[col], bottom=bottom, color=SERIES[i % len(SERIES)], label=col, width=0.6)
        bottom = ct[col] if bottom is None else bottom + ct[col]
    ax.set_ylabel("share of edits")
    ax.set_title("Which wiki the agents wrote to, by phase")
    ax.legend(title="site", bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    return fig


def moderator_did_figure(es: pd.DataFrame, page: dict, editor: dict, sweep_label: str):
    """The report's moderator figure: event study (left), page-level and editor-level estimates (right).

    ``es`` is from ``causal.matched_event_study``; ``page`` and ``editor`` are results of
    ``causal.matched_did`` for the page panel and the editor panel of the same sweep.
    """
    fig = plt.figure(figsize=(11, 4.2))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.5, 1])
    ax = fig.add_subplot(grid[:, 0])
    ax.plot(es["rel_h"], es["treated"], color=SERIES[7], lw=2, marker="o", ms=4, label="deleted pages")
    ax.plot(es["rel_h"], es["control"], color=SERIES[0], lw=2, marker="o", ms=4, label="matched pages not deleted")
    ax.axvline(-0.5, color=INK2, lw=1, ls="--")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("hours relative to the sweep")
    ax.set_ylabel("share of pages saved that hour")
    ax.set_title(f"Pages around the {sweep_label} sweep")
    ax.legend(loc="upper right")
    panels = [(page, f"Chance a page is saved within 6 h ({page['n_treated']} deleted pages)", "difference in differences"),
              (editor, f"Saves per editor within 6 h ({editor['n_treated']} editors of deleted pages)", "difference in differences (saves)")]
    for i, (r, title, xlabel) in enumerate(panels):
        a = fig.add_subplot(grid[i, 1])
        a.errorbar([r["did"]], [0], xerr=[[r["did"] - r["ci_lo"]], [r["ci_hi"] - r["did"]]], fmt="o", color=SERIES[0], capsize=4)
        a.axvline(0, color=INK2, lw=1)
        a.set_yticks([])
        a.set_ylim(-1, 1)
        a.set_xlabel(xlabel)
        a.set_title(title, fontsize=9)
        a.text(r["did"], 0.35, f"{r['did']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]", ha="center", fontsize=9, color=INK)
    fig.tight_layout()
    return fig
