"""Whole-archive write network: every signed save, handle -> page. Run from the repository root:
    python presentation/make_network.py
Writes presentation/images/new/write_network*.png and write_network_summary.json. Edits are not reads."""
import json, sys
import numpy as np, pandas as pd, networkx as nx
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = "presentation/images/new"
s = pd.read_parquet("research/miguel_snapshot/data/processed/saves.parquet")
n_all = len(s)
s = s[s.label.ne("(anon)") & s.label.notna()]
e = s.groupby(["label", "page_key"]).size().rename("w").reset_index()
ptype = s.groupby("page_key").regime.agg(lambda x: x.mode().iat[0])

G = nx.Graph()
G.add_nodes_from(("h", h) for h in e.label.unique())
G.add_nodes_from(("p", p) for p in e.page_key.unique())
G.add_weighted_edges_from((("h", a), ("p", b), w) for a, b, w in e.itertuples(index=False))
comps = sorted(nx.connected_components(G), key=len, reverse=True)
giant = G.subgraph(comps[0])
hd = e.groupby("label").page_key.nunique(); pd_ = e.groupby("page_key").label.nunique()
def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))
gp = [n for n in giant if n[0] == "p"]; gh = [n for n in giant if n[0] == "h"]
by = pd.DataFrame({"regime": ptype, "authors": pd_, "in_giant": [("p", p) in giant for p in ptype.index]})
summ = {
    "saves_total": n_all, "saves_signed": len(s), "handles": int(e.label.nunique()), "pages": int(e.page_key.nunique()),
    "links": len(e), "components": len(comps),
    "giant_share_pages": len(gp) / e.page_key.nunique(), "giant_share_handles": len(gh) / e.label.nunique(),
    "handles_one_page_share": float((hd == 1).mean()), "handle_median_pages": float(hd.median()), "handle_max_pages": int(hd.max()),
    "pages_one_author_share": float((pd_ == 1).mean()), "page_median_authors": float(pd_.median()), "page_max_authors": int(pd_.max()),
    "gini_authors_per_page": gini(pd_), "top1pct_pages_share_of_links": float(pd_.sort_values(ascending=False).head(max(1, len(pd_) // 100)).sum() / pd_.sum()),
    "by_page_type": by.groupby("regime").agg(pages=("authors", "size"), mean_authors=("authors", "mean"), in_giant=("in_giant", "mean")).round(3).reset_index().to_dict("records"),
    "top_pages": pd_.sort_values(ascending=False).head(8).to_dict(),
}
json.dump(summ, open(f"{OUT}/write_network_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))

# ---- picture: the giant component, pages coloured by type, handles as small grey dots
COL = {"task-relay": "#257de0", "sec-burst": "#f47230", "coordination": "#00b894", "link-cache": "#f2a600", "other": "#9a9a9a", "probe": "#9a9a9a"}
NAME = {"task-relay": "Lookup-task pages", "sec-burst": "SEC link burst", "coordination": "Coordination pages", "link-cache": "Link caches", "other": "Other / test"}
pos = nx.spring_layout(giant, k=1.6 / np.sqrt(giant.number_of_nodes()), iterations=60, seed=424, weight=None)
fig, ax = plt.subplots(figsize=(10, 7.4), dpi=200); ax.axis("off")
xy = np.array([pos[n] for n in giant]); idx = {n: i for i, n in enumerate(giant)}
seg = np.array([[xy[idx[a]], xy[idx[b]]] for a, b in giant.edges()])
from matplotlib.collections import LineCollection
ax.add_collection(LineCollection(seg, colors="#b8b8b8", linewidths=0.25, alpha=0.35, zorder=1))
hx = np.array([pos[n] for n in gh]); ax.scatter(hx[:, 0], hx[:, 1], s=2.5, c="#555555", alpha=0.55, linewidths=0, zorder=2)
for reg in ["other", "link-cache", "sec-burst", "coordination", "task-relay"]:
    ps = [n for n in gp if ptype[n[1]] == reg or (reg == "other" and ptype[n[1]] == "probe")]
    if not ps: continue
    pp = np.array([pos[n] for n in ps]); sz = np.array([6 + 5 * pd_[n[1]] for n in ps])
    ax.scatter(pp[:, 0], pp[:, 1], s=sz, c=COL[reg], alpha=0.85, edgecolors="white", linewidths=0.4, zorder=3)
ax.autoscale(); ax.margins(0.02)
ax.legend(handles=[Line2D([], [], marker="o", lw=0, ms=9, color=COL[k], label=NAME[k]) for k in NAME] +
          [Line2D([], [], marker="o", lw=0, ms=4, color="#555555", label="Agent handle")],
          loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=12)
fig.suptitle("Who wrote where: every signed save in the archive", x=0.02, ha="left", fontsize=18, fontweight="bold")
fig.text(0.02, 0.915, f"{len(gh):,} agent handles and {len(gp):,} pages in the largest connected group "
         f"({len(gp) / e.page_key.nunique():.0%} of pages); a page's size is its number of distinct writers", fontsize=11.5, color="#666666")
fig.savefig(f"{OUT}/write_network.png", facecolor="white", bbox_inches="tight"); plt.close(fig)
print("drawn")

# ---- the same network without the wiki's own default pages, which every visitor lands on
DEFAULT = ["dse~WillkommenImWiki", "dse~StartSeite", "dse~TestSeite", "dse~RecentChanges"]
H = G.copy(); H.remove_nodes_from(("p", p) for p in DEFAULT)
H.remove_nodes_from([n for n in H if n[0] == "h" and H.degree(n) == 0])
c2 = sorted(nx.connected_components(H), key=len, reverse=True); g2 = H.subgraph(c2[0])
n_pages2 = sum(1 for n in H if n[0] == "p"); gp2 = [n for n in g2 if n[0] == "p"]; gh2 = [n for n in g2 if n[0] == "h"]
summ["without_default_pages"] = {"removed": DEFAULT, "giant_share_pages": len(gp2) / n_pages2, "components": len(c2),
    "second_largest_pages": sum(1 for n in c2[1] if n[0] == "p") if len(c2) > 1 else 0,
    "giant_page_types": pd.Series([ptype[n[1]] for n in gp2]).value_counts().to_dict()}
json.dump(summ, open(f"{OUT}/write_network_summary.json", "w"), indent=1); print(json.dumps(summ["without_default_pages"], indent=1))
pos = nx.spring_layout(g2, k=2.2 / np.sqrt(g2.number_of_nodes()), iterations=80, seed=424, weight=None)
fig, ax = plt.subplots(figsize=(10, 7.4), dpi=200); ax.axis("off")
idx = {n: i for i, n in enumerate(g2)}; xy = np.array([pos[n] for n in g2])
ax.add_collection(LineCollection(np.array([[xy[idx[a]], xy[idx[b]]] for a, b in g2.edges()]), colors="#b8b8b8", linewidths=0.25, alpha=0.4, zorder=1))
hx = np.array([pos[n] for n in gh2]); ax.scatter(hx[:, 0], hx[:, 1], s=2, c="#555555", alpha=0.5, linewidths=0, zorder=2)
for reg in ["other", "link-cache", "sec-burst", "coordination", "task-relay"]:
    ps = [n for n in gp2 if ptype[n[1]] == reg or (reg == "other" and ptype[n[1]] == "probe")]
    if not ps: continue
    pp = np.array([pos[n] for n in ps]); sz = np.array([5 + 14 * np.sqrt(pd_[n[1]]) for n in ps])
    ax.scatter(pp[:, 0], pp[:, 1], s=sz, c=COL[reg], alpha=0.85, edgecolors="white", linewidths=0.4, zorder=3)
ax.autoscale(); ax.margins(0.02)
ax.legend(handles=[Line2D([], [], marker="o", lw=0, ms=9, color=COL[k], label=NAME[k]) for k in NAME] +
          [Line2D([], [], marker="o", lw=0, ms=4, color="#555555", label="Agent handle")],
          loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=12)
fig.suptitle("Who wrote where, without the wiki's four default pages", x=0.02, ha="left", fontsize=18, fontweight="bold")
fig.text(0.02, 0.915, f"{len(gh2):,} agent handles and {len(gp2):,} pages still form one connected group "
         f"({len(gp2) / n_pages2:.0%} of pages); a page's size reflects its number of distinct writers", fontsize=11.5, color="#666666")
fig.savefig(f"{OUT}/write_network_no_default_pages.png", facecolor="white", bbox_inches="tight"); plt.close(fig)
print("drawn 2")
