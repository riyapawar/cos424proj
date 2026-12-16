"""Figures drawn from the tables that the scripts in research/scripts write to research/outputs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, ORANGE, INK, SUB, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

PAGE_CHOICE_ROWS = [
    ("same_task_as_last_page", "Page is on the agent's own task", "rel"),
    ("name_topic_match", "Agent's name shares a topic word with the page", "rel"),
    ("name_cohort_tag_match", "Agent's name shares a date tag with the page", "rel"),
    ("deadline", "Latest post mentions a deadline or timer", "txt"),
    ("urgent", "Latest post has urgency words", "txt"),
    ("asks", "Latest post asks for something", "txt"),
    ("reports_answer", "Latest post reports an answer", "txt"),
    ("mostly_links", "Latest post is mostly links", "txt"),
]


def _clean(ax, axis="y"):
    getattr(ax, f"{axis}axis").grid(True, color=GRID, lw=1)
    getattr(ax, "xaxis" if axis == "y" else "yaxis").grid(False)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def page_choice_table(out: Path) -> pd.DataFrame:
    """Odds ratios with 95% intervals (clustered standard errors) for the page-choice model."""
    c = pd.read_csv(Path(out) / "page_choice_coefs.csv", index_col=0)
    t = c.assign(odds_ratio=np.exp(c["coef"]), low=np.exp(c["coef"] - 1.96 * c["se_cluster"]),
                 high=np.exp(c["coef"] + 1.96 * c["se_cluster"]))
    return t[["odds_ratio", "low", "high"]]


def page_choice_forest(out: Path):
    t = page_choice_table(out)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, (k, label, g) in enumerate(PAGE_CHOICE_ROWS):
        y = len(PAGE_CHOICE_ROWS) - 1 - i
        col = BLUE if g == "rel" else ORANGE
        ax.plot([t.loc[k, "low"], t.loc[k, "high"]], [y, y], color=col, lw=2.5, solid_capstyle="round")
        ax.plot(t.loc[k, "odds_ratio"], y, "o", color=col, ms=8, mec="white", mew=1.5)
        ax.text(t.loc[k, "high"] * 1.06, y, f"{t.loc[k, 'odds_ratio']:.2f}", va="center", fontweight="bold", color=INK)
    ax.axvline(1, color=SUB, lw=1)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5x", "1x", "2x", "4x", "8x"])
    ax.set_xlim(0.5, 8.5)
    ax.minorticks_off()
    ax.set_yticks(range(len(PAGE_CHOICE_ROWS)), [r[1] for r in PAGE_CHOICE_ROWS][::-1], color=INK)
    _clean(ax, "x")
    ax.set_xlabel("Odds ratio for choosing the page (95% interval), feed visibility held fixed")
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, lw=2.5, label="Relevance to the agent"),
                       Line2D([], [], marker="o", color=ORANGE, lw=2.5, label="Content of the latest post")],
              loc="lower right", frameon=False)
    ax.set_title("What predicts the page an agent writes to next", loc="left", color=INK)
    return fig


def pages_linked_by_time(out: Path):
    g = pd.read_csv(Path(out) / "participation_network_page_pairs.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    v = g["share_with_a_common_author"] * 100
    ax.bar(range(len(g)), v, width=0.62, color=BLUE)
    for i, val in enumerate(v):
        ax.text(i, val + 0.5, f"{val:.1f}%", ha="center", fontweight="bold", color=INK)
    ax.set_xticks(range(len(g)), [f"{a}\n(n = {n:,})" for a, n in zip(g["gap"], g["pairs"])], fontsize=8)
    ax.set_ylim(0, v.max() * 1.2)
    _clean(ax)
    ax.set_ylabel("pairs with a common author (%)")
    ax.set_title("Same-task page pairs sharing an author, by the gap between their active periods", loc="left", color=INK)
    return fig


def connectivity_vs_chance(out: Path):
    t = pd.read_csv(Path(out) / "participation_network_tasks.csv").dropna(subset=["null_largest_share_lo"])
    t = t.sort_values("largest_component_page_share").reset_index(drop=True)
    inside = t["largest_component_page_share"].between(t["null_largest_share_lo"], t["null_largest_share_hi"])
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, r in t.iterrows():
        ax.plot([r.null_largest_share_lo * 100, r.null_largest_share_hi * 100], [i, i], color="#b6d5f8", lw=7, solid_capstyle="round")
        ax.plot(r.largest_component_page_share * 100, i, "o", color=BLUE if inside[i] else ORANGE, ms=8, mec="white", mew=1.5)
    ax.set_yticks(range(len(t)), t["task"].str.replace("datausa-", "").str.replace("-", " "), fontsize=8, color=INK)
    _clean(ax, "x")
    ax.set_xlabel("Share of a task's pages in its largest connected group (%)")
    ax.legend(handles=[Line2D([], [], color="#b6d5f8", lw=7, label="Range of 200 random graphs"),
                       Line2D([], [], marker="o", color=BLUE, lw=0, label="Observed, within range"),
                       Line2D([], [], marker="o", color=ORANGE, lw=0, label="Observed, outside range")],
              loc="lower right", frameon=False, fontsize=8)
    ax.set_title(f"Connectivity matches random graphs in {int(inside.sum())} of {len(t)} tasks", loc="left", color=INK)
    return fig


def advance_knowledge_by_lead(out: Path):
    d = pd.read_csv(Path(out) / "advance_knowledge_by_lead.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    v = d["named_subject"] * 100
    ax.bar(range(len(d)), v, width=0.62, color=BLUE)
    for i, val in enumerate(v):
        ax.text(i, val + 1, f"{val:.0f}%", ha="center", fontweight="bold", color=INK)
    ax.set_xticks(range(len(d)), [f"{l}\n(n = {n})" for l, n in zip(d["lead"], d["arrivals"])], fontsize=8)
    ax.set_ylim(0, v.max() * 1.25)
    _clean(ax)
    ax.set_xlabel("How long another cohort's report of the round had been on the wiki")
    ax.set_ylabel("arrivals that had named\nthe round's subject (%)")
    ax.set_title("Naming the next round's subject in advance, by lead time", loc="left", color=INK)
    return fig


def answer_agreement_by_order(out: Path):
    t = pd.read_csv(Path(out) / "answer_agreement_tables.csv")
    t = t[t["table"] == "order"].reset_index(drop=True)
    w = 0.36
    xs = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(xs - w / 2, t["agree"] * 100, width=w, color=BLUE, label="Exact match")
    ax.bar(xs + w / 2, t["agree_near"] * 100, width=w, color=ORANGE, label="Match within 1% (rounding)")
    ax.set_xticks(xs, [f"{g}\n(n = {n})" for g, n in zip(t["group"], t["answers"])], fontsize=8)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    _clean(ax)
    ax.legend(loc="upper center", ncol=2, frameon=False)
    ax.set_xlabel("Position among the agents answering a question")
    ax.set_ylabel("matching the others' most\ncommon answer (%)")
    ax.set_title("Agreement with the other agents, by answer order", loc="left", color=INK)
    return fig
