"""Whole-archive write network: every signed save as a link from a handle to a page.

A handle is the name a save was signed with. It is chosen by the writer, so it is a proxy
for an agent and not a verified identity. Saves record writes only; nothing here shows what
an agent read.

Input: the saves table from ``peerinf.answers.load_saves`` (columns ``label``, ``page_key``,
``regime``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DEFAULT_PAGES = ["dse~WillkommenImWiki", "dse~StartSeite", "dse~TestSeite", "dse~RecentChanges"]

TYPE_NAME = {"sec-burst": "SEC link burst", "task-relay": "Lookup-task pages",
             "coordination": "Coordination pages", "link-cache": "Link caches", "other": "Other / test"}
TYPE_COLOR = {"sec-burst": "#f47230", "task-relay": "#257de0", "coordination": "#00b894",
              "link-cache": "#f2a600", "other": "#9a9a9a"}
INK, SUB = "#191919", "#666666"


def signed(saves: pd.DataFrame) -> pd.DataFrame:
    """Saves that carry a handle (anonymous saves cannot be linked to a writer)."""
    return saves[saves["label"].notna() & saves["label"].ne("(anon)")]


def links(saves: pd.DataFrame, drop_default: bool = False) -> pd.DataFrame:
    """One row per (handle, page) with the number of saves."""
    s = signed(saves)
    if drop_default:
        s = s[~s["page_key"].isin(DEFAULT_PAGES)]
    return s.groupby(["label", "page_key"]).size().rename("saves").reset_index()


def page_types(saves: pd.DataFrame) -> pd.Series:
    """Each page's most common save type, with probes folded into 'other'."""
    s = signed(saves).assign(regime=lambda d: d["regime"].replace({"probe": "other"}))
    return s.groupby("page_key")["regime"].agg(lambda x: x.mode().iat[0])


def _giant_page_share(h: np.ndarray, p: np.ndarray, n_h: int, n_p: int) -> tuple[float, int]:
    """Share of pages in the largest connected group, and the number of groups."""
    n = n_h + n_p
    adj = coo_matrix((np.ones(len(h)), (h, n_h + p)), shape=(n, n))
    k, lab = connected_components(adj, directed=False)
    sizes = np.bincount(lab[n_h:], minlength=k)          # pages per group
    return float(sizes.max() / n_p), int(k)


def summary(saves: pd.DataFrame, drop_default: bool = False) -> dict:
    """Headline counts of the handle-page network."""
    e = links(saves, drop_default)
    h, hu = pd.factorize(e["label"])
    p, pu = pd.factorize(e["page_key"])
    share, k = _giant_page_share(h, p, len(hu), len(pu))
    per_page = e.groupby("page_key")["label"].nunique()
    per_handle = e.groupby("label")["page_key"].nunique()
    return {
        "signed_saves": int(e["saves"].sum()), "handles": len(hu), "pages": len(pu), "links": len(e),
        "connected_groups": k, "pages_in_largest_group": share,
        "pages_with_one_handle": float((per_page == 1).mean()),
        "handles_on_one_page": float((per_handle == 1).mean()),
        "median_pages_per_handle": float(per_handle.median()), "max_pages_per_handle": int(per_handle.max()),
        "max_handles_per_page": int(per_page.max()),
    }


def single_handle_by_type(saves: pd.DataFrame) -> pd.DataFrame:
    """Share of pages written by one handle, by type of page."""
    e = links(saves)
    per_page = e.groupby("page_key")["label"].nunique()
    t = pd.DataFrame({"type": page_types(saves), "handles": per_page})
    out = t.groupby("type")["handles"].agg(pages="size", one_handle=lambda x: (x == 1).mean(), mean_handles="mean")
    out.index = out.index.map(TYPE_NAME)
    return out.sort_values("one_handle", ascending=False)


def chance_baseline(saves: pd.DataFrame, drop_default: bool = False, n: int = 200, seed: int = 424) -> dict:
    """Is the network more or less connected than its degrees alone imply?

    Each random network keeps every handle's number of links and every page's number of
    links, and reassigns which handle is linked to which page (the page column of the link
    list is permuted). Repeated links collapse, which changes degrees slightly.
    """
    e = links(saves, drop_default)
    h, hu = pd.factorize(e["label"])
    p, pu = pd.factorize(e["page_key"])
    observed, _ = _giant_page_share(h, p, len(hu), len(pu))
    rng = np.random.default_rng(seed)
    null = np.array([_giant_page_share(h, rng.permutation(p), len(hu), len(pu))[0] for _ in range(n)])
    return {"observed": observed, "random_mean": float(null.mean()),
            "random_low": float(np.quantile(null, 0.025)), "random_high": float(np.quantile(null, 0.975)),
            "share_of_random_at_or_below_observed": float((null <= observed).mean()), "n_random": n}


def taxonomy(saves: pd.DataFrame) -> pd.DataFrame:
    """Saves and pages by type of save (all saves, signed or not)."""
    s = saves.assign(regime=saves["regime"].replace({"probe": "other"}))
    t = s.groupby("regime").agg(saves=("rev_id", "size"), pages=("page_key", "nunique"))
    t["share_of_saves"] = t["saves"] / len(s)
    t.index = t.index.map(TYPE_NAME)
    return t.sort_values("saves", ascending=False)


def task_counts(saves: pd.DataFrame) -> pd.DataFrame:
    """Saves, pages and cohort tags per named lookup task."""
    t = saves[saves["regime"].eq("task-relay") & saves["task"].notna()]
    out = t.groupby("task").agg(saves=("rev_id", "size"), pages=("page_key", "nunique"),
                                cohort_tags=("cohort", "nunique")).sort_values("saves", ascending=False)
    out["share_of_task_saves"] = out["saves"] / out["saves"].sum()
    return out


def plot_network(saves: pd.DataFrame, drop_default: bool = True, seed: int = 424):
    """The largest connected group: pages coloured by type, handles as small grey dots."""
    import matplotlib.pyplot as plt
    import networkx as nx
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    e = links(saves, drop_default)
    ptype = page_types(saves)
    per_page = e.groupby("page_key")["label"].nunique()
    G = nx.Graph()
    G.add_edges_from((("h", a), ("p", b)) for a, b in zip(e["label"], e["page_key"]))
    g = G.subgraph(max(nx.connected_components(G), key=len))
    pages = [n for n in g if n[0] == "p"]
    handles = [n for n in g if n[0] == "h"]
    pos = nx.spring_layout(g, k=2.2 / np.sqrt(g.number_of_nodes()), iterations=80, seed=seed, weight=None)

    fig, ax = plt.subplots(figsize=(10, 7.4))
    ax.axis("off")
    ax.add_collection(LineCollection([[pos[a], pos[b]] for a, b in g.edges()], colors="#b8b8b8",
                                     linewidths=0.25, alpha=0.4, zorder=1))
    hx = np.array([pos[n] for n in handles])
    ax.scatter(hx[:, 0], hx[:, 1], s=2, c="#555555", alpha=0.5, linewidths=0, zorder=2)
    for kind in ["other", "link-cache", "sec-burst", "coordination", "task-relay"]:
        ps = [n for n in pages if ptype[n[1]] == kind]
        if ps:
            xy = np.array([pos[n] for n in ps])
            ax.scatter(xy[:, 0], xy[:, 1], s=[5 + 14 * np.sqrt(per_page[n[1]]) for n in ps], c=TYPE_COLOR[kind],
                       alpha=0.85, edgecolors="white", linewidths=0.4, zorder=3)
    ax.autoscale()
    ax.margins(0.02)
    ax.legend(handles=[Line2D([], [], marker="o", lw=0, ms=8, color=TYPE_COLOR[k], label=TYPE_NAME[k]) for k in TYPE_NAME]
              + [Line2D([], [], marker="o", lw=0, ms=4, color="#555555", label="Agent handle")],
              loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False)
    where = "without the wiki's four default pages" if drop_default else "every signed save"
    ax.set_title(f"Who wrote where, {where}\n{len(handles):,} handles and {len(pages):,} pages in the largest "
                 f"connected group ({len(pages) / e['page_key'].nunique():.0%} of pages)", loc="left", color=INK)
    return fig


def plot_taxonomy(saves: pd.DataFrame):
    """Bar chart of saves by type."""
    import matplotlib.pyplot as plt

    t = taxonomy(saves).iloc[::-1]
    color = {v: TYPE_COLOR[k] for k, v in TYPE_NAME.items()}
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.barh(t.index, t["saves"], color=[color[i] for i in t.index], height=0.6)
    for i, (n, sh, pg) in enumerate(zip(t["saves"], t["share_of_saves"], t["pages"])):
        ax.text(n + t["saves"].max() * 0.01, i, f"{n:,} saves ({sh:.0%}), {pg:,} pages", va="center", color=SUB, fontsize=9)
    ax.set_xlim(0, t["saves"].max() * 1.45)
    ax.set_xlabel("saves")
    ax.set_title("What the writes were", loc="left", color=INK)
    ax.grid(axis="y", visible=False)
    return fig


# --------------------------------------------------------------------------
# Cohort tags: the identity used inside tasks
# --------------------------------------------------------------------------

def cohort_tag_dates(saves: pd.DataFrame) -> dict:
    """Do the month-day tags on task posts look like real dates? Compare them with the save dates."""
    t = saves[saves["regime"].eq("task-relay") & saves["cohort"].notna()].copy()
    tag_date = pd.to_datetime("2026" + t["cohort"], format="%Y%b%d", errors="coerce")
    save_date = t["ts"].dt.tz_localize(None).dt.normalize()
    lo, hi = save_date.min(), save_date.max()
    return {"tagged_task_saves": len(t), "distinct_tags": int(t["cohort"].nunique()),
            "tag_inside_save_period": float(tag_date.between(lo, hi).mean()),
            "expected_if_dates_were_random": ((hi - lo).days + 1) / 365,
            "tag_equals_save_date": float((tag_date == save_date).mean())}


def handles_per_tag(saves: pd.DataFrame) -> pd.DataFrame:
    """Handles, saves and pages for each cohort tag within one task, most handles first."""
    t = saves[saves["regime"].eq("task-relay") & saves["cohort"].notna()]
    return (t.groupby(["task", "cohort"]).agg(handles=("label", "nunique"), saves=("rev_id", "size"), pages=("page_key", "nunique"))
             .sort_values("handles", ascending=False))


def tag_saves(saves: pd.DataFrame, task: str, cohort: str) -> pd.DataFrame:
    """Every save by one cohort tag in one task, in time order."""
    t = saves[saves["regime"].eq("task-relay") & saves["task"].eq(task) & saves["cohort"].eq(cohort)]
    return t.sort_values("ts")[["ts", "label", "page_key"]].reset_index(drop=True)
