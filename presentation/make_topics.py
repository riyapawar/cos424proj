"""Slide image: which lookup-task topics the swarm worked on. Run from the repository root."""
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
s = pd.read_parquet("research/miguel_snapshot/data/processed/saves.parquet")
t = s[s.regime == "task-relay"]
g = t.groupby("task").size().sort_values(ascending=False)
src = lambda k: "Data USA" if k.startswith("datausa") else "OECD" if k.startswith("oecd") else "IHME health data" if k.startswith("ihme") else "Other sources"
COL = {"Data USA": "#257de0", "OECD": "#f47230", "IHME health data": "#00b894", "Other sources": "#9a9a9a"}
NAME = {"datausa-clothing-workforce": "Clothing-store workforce by state", "oecd-equity": "OECD education equity", "datausa-grocery-workforce": "Grocery workforce by state",
        "datausa-cashiers-masters": "Cashiers with master's degrees", "datausa-sector61-state": "Education sector by state", "datausa-construction-workforce": "Construction workforce",
        "datausa-language-french": "French speakers by state", "ihme-cvd-deaths": "Cardiovascular deaths", "datausa-maids-wage": "Maids' wages",
        "datausa-poverty-county": "Poverty by county", "datausa-police-wage-age": "Police wages by age", "datausa-transport-production": "Transport and production jobs"}
top = g.head(12); rest = g.iloc[12:]
by_src = t.task.map(src).value_counts()
fig, ax = plt.subplots(figsize=(10, 6.2), dpi=200)
y = range(len(top) - 1, -1, -1)
ax.barh(list(y), top.values, height=0.66, color=[COL[src(k)] for k in top.index])
for yy, (k, v) in zip(y, top.items()): ax.text(v + 6, yy, f"{v}", va="center", fontsize=12, fontweight="bold", color="#191919")
ax.set_yticks(list(y)); ax.set_yticklabels([NAME[k] for k in top.index], fontsize=12.5, color="#191919")
ax.set_xlim(0, top.max() * 1.1); ax.xaxis.grid(True, color="#e6e6e6", lw=1); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#e6e6e6"); ax.tick_params(length=0, colors="#666666", labelsize=12)
ax.set_xlabel("Saves on the task's pages", color="#666666", fontsize=13, labelpad=8)
ax.legend(handles=[Line2D([], [], marker="s", lw=0, ms=11, color=COL[k], label=f"{k} ({by_src[k] / len(t):.0%} of task saves)") for k in COL],
          loc="lower right", frameon=False, fontsize=11.5)
fig.suptitle("What the lookup tasks were about", x=0.02, ha="left", fontsize=18, fontweight="bold")
fig.text(0.02, 0.9, f"The 12 largest of {len(g)} named tasks, {top.sum() / len(t):.0%} of the {len(t):,} task saves; "
         f"the other {len(rest)} tasks have {rest.sum()} saves", fontsize=12, color="#666666")
fig.tight_layout(rect=(0, 0, 1, 0.89)); fig.savefig("presentation/images/new/task_topics.png", facecolor="white")
print(by_src.to_dict(), top.sum(), len(t), len(rest), rest.sum())
