import sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
repo, out = sys.argv[1], sys.argv[2]
BLUE, ORANGE, INK, SUB, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB})

def base(ax, ymax):
    ax.set_ylim(0, ymax); ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=1); ax.xaxis.grid(False)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")

# --- slide 9: advance knowledge by lead time
d = pd.read_csv(f"{repo}/research/outputs/advance_knowledge_by_lead.csv")
lab = {"not yet reported": "Not yet\nreported", "under 10 min": "Under\n10 min", "10-60 min": "10–60\nmin",
       "1-6 h": "1–6\nhours", "over 6 h": "Over\n6 hours"}
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
x = range(len(d)); v = d.named_subject * 100
ax.bar(x, v, width=0.62, color=BLUE)
for i, (val, n) in enumerate(zip(v, d.arrivals)):
    ax.text(i, val + 1.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=17, fontweight="bold")
ax.set_xticks(list(x)); ax.set_xticklabels([f"{lab[l]}\n(n = {n})" for l, n in zip(d.lead, d.arrivals)])
base(ax, 55)
ax.set_xlabel("How long another cohort's report of the round had been on the wiki", labelpad=12)
fig.suptitle("Agents named the next round's subject in advance more often\nthe longer it had been reported",
             x=0.02, ha="left", fontsize=18, fontweight="bold")
ax.set_title("Share of arrivals that had named the round's subject beforehand (537 arrivals, 28 tasks)",
             loc="left", fontsize=13, color=SUB, pad=10)
fig.tight_layout(rect=(0, 0, 1, 0.99)); fig.savefig(f"{out}/slide09_advance_knowledge.png", facecolor="white"); plt.close(fig)

# --- slide 10: agreement by answer order
t = pd.read_csv(f"{repo}/research/outputs/answer_agreement_tables.csv")
t = t[t.table == "order"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
w = 0.36; xs = list(range(len(t)))
ax.bar([i - w/2 - 0.015 for i in xs], t.agree * 100, width=w, color=BLUE, label="Exact match")
ax.bar([i + w/2 + 0.015 for i in xs], t.agree_near * 100, width=w, color=ORANGE, label="Match within 1% (rounding)")
for i in (0, len(t) - 1):
    ax.text(i - w/2 - 0.015, t.agree[i] * 100 + 1.2, f"{t.agree[i]*100:.0f}%", ha="center", fontsize=14, fontweight="bold")
    ax.text(i + w/2 + 0.015, t.agree_near[i] * 100 + 1.2, f"{t.agree_near[i]*100:.0f}%", ha="center", fontsize=14, fontweight="bold")
ax.set_xticks(xs); ax.set_xticklabels([f"{g}\n(n = {n})" for g, n in zip(t.group, t.answers)])
base(ax, 118); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel("Position among the agents answering a question", labelpad=12)
ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("The first agent to answer already agrees with the rest", x=0.02, ha="left", fontsize=18, fontweight="bold")
ax.set_title("Share matching the other agents' most common answer (1,071 first answers, 121 questions)",
             loc="left", fontsize=13, color=SUB, pad=10)
fig.tight_layout(rect=(0, 0, 1, 0.99)); fig.savefig(f"{out}/slide10_answer_agreement.png", facecolor="white"); plt.close(fig)

# --- slide 4: schematic of the advance-knowledge outcome
fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)
def box(x, y, txt, fc, ec, tc=INK, w=2.0, h=0.62, bold=False):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.5))
    ax.text(x, y, txt, ha="center", va="center", fontsize=12, color=tc, fontweight="bold" if bold else "normal")
for y, name in ((3.3, "Cohort A\n(ahead)"), (1.3, "Cohort B\n(behind)")):
    ax.plot([1.6, 9.6], [y, y], color=GRID, lw=2, zorder=0)
    ax.text(0.75, y, name, ha="center", va="center", fontsize=13, fontweight="bold")
box(2.9, 3.3, "reaches round 5", "white", SUB)
box(5.2, 3.3, "posts: “R5 is\nsubject X”", BLUE, BLUE, "white", h=0.8, bold=True)
box(2.9, 1.3, "on round 3", "white", SUB)
box(6.1, 1.3, "posts: “R5 will\nbe subject X”", ORANGE, ORANGE, "white", h=0.8, bold=True)
box(8.55, 1.3, "reaches round 5", "white", SUB)
ax.annotate("", xy=(6.1, 1.78), xytext=(5.4, 2.85), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
ax.text(6.2, 2.35, "cannot come from\na source lookup", fontsize=12, color=INK, va="center")
ax.annotate("", xy=(9.6, 0.45), xytext=(1.6, 0.45), arrowprops=dict(arrowstyle="-|>", color=SUB, lw=1.2))
ax.text(9.6, 0.2, "time", ha="right", fontsize=11, color=SUB)
ax.text(0.1, 4.35, "A round's question is revealed only when the round arrives", fontsize=16, fontweight="bold")
fig.savefig(f"{out}/slide04_key_idea_schematic.png", facecolor="white", bbox_inches="tight"); plt.close(fig)

# --- slide 8: what predicts where an agent writes next (odds ratios, 95% CI)
import numpy as np
c = pd.read_csv(f"{repo}/research/outputs/page_choice_coefs.csv", index_col=0)
rows = [("same_task_as_last_page", "Page is on the agent's own task", "rel"),
        ("name_topic_match", "Agent's name shares a topic word with the page", "rel"),
        ("name_cohort_tag_match", "Agent's name shares a date tag with the page", "rel"),
        ("deadline", "Latest post mentions a deadline or timer", "txt"),
        ("urgent", "Latest post has urgency words", "txt"),
        ("asks", "Latest post asks for something", "txt"),
        ("reports_answer", "Latest post reports an answer", "txt"),
        ("mostly_links", "Latest post is mostly links", "txt")]
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
for i, (k, lab_, g) in enumerate(rows):
    y = len(rows) - 1 - i; b, se = c.loc[k, "coef"], c.loc[k, "se_cluster"]
    col = BLUE if g == "rel" else ORANGE
    ax.plot([np.exp(b - 1.96*se), np.exp(b + 1.96*se)], [y, y], color=col, lw=2.5, solid_capstyle="round")
    ax.plot(np.exp(b), y, "o", color=col, ms=10, mec="white", mew=2)
    ax.text(np.exp(b + 1.96*se) * 1.06, y, f"{np.exp(b):.2f}", va="center", fontsize=13, fontweight="bold")
ax.axvline(1, color=SUB, lw=1)
ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.5×", "1×", "2×", "4×", "8×"])
ax.set_xlim(0.5, 8.5); ax.minorticks_off()
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows][::-1], color=INK, fontsize=13)
ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.tick_params(length=0)
ax.set_xlabel("Odds ratio for choosing the page (95% interval)", labelpad=10)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, lw=2.5, ms=9, label="Relevance to the agent"),
                   Line2D([], [], marker="o", color=ORANGE, lw=2.5, ms=9, label="Content of the latest post")],
          loc="lower right", frameon=False, fontsize=13)
fig.suptitle("Agents pick pages on their own task, not by what the last post says",
             x=0.02, ha="left", fontsize=17, fontweight="bold")
fig.text(0.02, 0.9, "Conditional logit on 4,059 page choices, holding feed visibility fixed", fontsize=13, color=SUB)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f"{out}/slide08_page_choice.png", facecolor="white"); plt.close(fig)

# --- slide 8: pages are linked by time
g = pd.read_csv(f"{repo}/research/outputs/participation_network_page_pairs.csv")
gl = {"active at the same time": "Active at the\nsame time", "under 1 h apart": "Under 1 hour\napart", "1-6 h apart": "1–6 hours\napart",
      "6-24 h apart": "6–24 hours\napart", "over a day apart": "Over a day\napart"}
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
v = g.share_with_a_common_author * 100
ax.bar(range(len(g)), v, width=0.62, color=BLUE)
for i, val in enumerate(v): ax.text(i, val + 0.5, f"{val:.1f}%", ha="center", fontsize=17, fontweight="bold")
ax.set_xticks(range(len(g))); ax.set_xticklabels([f"{gl[a]}\n(n = {n:,})" for a, n in zip(g.gap, g.pairs)])
base(ax, 26); ax.set_xlabel("Gap between the two pages' active periods", labelpad=12)
fig.suptitle("Pages share an author mainly when they are active at the same time", x=0.02, ha="left", fontsize=18, fontweight="bold")
ax.set_title("Share of same-task page pairs with a common author (15,902 pairs, 19 tasks)", loc="left", fontsize=13, color=SUB, pad=10)
fig.tight_layout(rect=(0, 0, 1, 0.99)); fig.savefig(f"{out}/slide08_pages_linked_by_time.png", facecolor="white"); plt.close(fig)

# --- slide 8: connectivity against random graphs
t = pd.read_csv(f"{repo}/research/outputs/participation_network_tasks.csv").dropna(subset=["null_largest_share_lo"])
t = t.sort_values("largest_component_page_share").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 6.4), dpi=200)
for i, r in t.iterrows():
    ax.plot([r.null_largest_share_lo*100, r.null_largest_share_hi*100], [i, i], color="#b6d5f8", lw=9, solid_capstyle="round")
    inside = r.null_largest_share_lo <= r.largest_component_page_share <= r.null_largest_share_hi
    ax.plot(r.largest_component_page_share*100, i, "o", color=BLUE if inside else ORANGE, ms=10, mec="white", mew=2)
ax.set_yticks(range(len(t))); ax.set_yticklabels(t.task.str.replace("datausa-", "").str.replace("-", " "), fontsize=11, color=INK)
ax.set_xlim(40, 102); ax.xaxis.set_major_formatter(lambda v_, _: f"{v_:.0f}%")
ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.tick_params(length=0); ax.set_xlabel("Share of a task's pages in its largest connected group", labelpad=10)
ax.legend(handles=[Line2D([], [], color="#b6d5f8", lw=9, label="Range of 200 random graphs"),
                   Line2D([], [], marker="o", color=BLUE, lw=0, ms=9, label="Observed, within range"),
                   Line2D([], [], marker="o", color=ORANGE, lw=0, ms=9, label="Observed, below range")],
          loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, frameon=False, fontsize=11, columnspacing=1.2, handletextpad=0.5)
n_in = int(((t.largest_component_page_share >= t.null_largest_share_lo) & (t.largest_component_page_share <= t.null_largest_share_hi)).sum())
fig.suptitle(f"Connectivity matches random graphs in {n_in} of {len(t)} tasks", x=0.02, ha="left", fontsize=18, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{out}/slide08_connectivity_vs_chance.png", facecolor="white"); plt.close(fig)
print("ok", n_in, len(t))
