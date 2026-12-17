"""Participation and network structure of the task posts. No new LLM calls.

This is the alternative named but not analysed in findings.md: how concentrated posting is,
which cohorts connect pages, and whether checking and value-carrying differ by participation pattern.

Run from the repository root, after research/scripts/prepare_data.py:
    .venv/bin/python research/scripts/participation_network.py
Input: the pinned switch-classifier snapshot in research/miguel_snapshot plus the public export.

Units. An "author" is a task-cohort pair (a cohort tag within one task), the same identity proxy
used elsewhere in research/. A link means the author SAVED on the page; reads are not recorded.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "research/miguel_snapshot"
sys.path.insert(0, str(SRC / "src"))
from peerinf import answers, saves  # noqa: E402

OUT = ROOT / "research/outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(424)
MIN_POSTS = 30      # tasks with fewer posts are described but not modelled
N_NULL = 200        # random graphs per task
N_BOOT = 1000       # task-bootstrap resamples

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


# ----------------------------------------------------------------------------- helpers
def gini(x) -> float:
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if n and x.sum() else np.nan


def top_share(x, frac=0.10) -> float:
    x = np.sort(np.asarray(x, float))[::-1]
    return float(x[: max(1, int(np.ceil(frac * len(x))))].sum() / x.sum())


def components(edges) -> dict:
    """Connected components of a bipartite edge list [(author, page)]; returns node -> component id."""
    parent: dict = {}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, p in edges:
        for v in (("a", a), ("p", p)):
            parent.setdefault(v, v)
        ra, rp = find(("a", a)), find(("p", p))
        if ra != rp:
            parent[ra] = rp
    return {v: find(v) for v in parent}


def largest_page_share(edges) -> tuple[int, float]:
    comp = components(edges)
    pages = pd.Series({v[1]: c for v, c in comp.items() if v[0] == "p"})
    vc = pages.value_counts()
    return len(vc), float(vc.iloc[0] / len(pages))


def lpm_fe(df, y, xs, fe="task"):
    """Linear probability model with fixed effects; SE clustered by the fixed effect, plus a task bootstrap."""
    d = df[[y, fe] + xs].astype({c: float for c in [y] + xs})
    dm = d[[y] + xs] - d.groupby(fe)[[y] + xs].transform("mean")
    X, Y = dm[xs].to_numpy(), dm[y].to_numpy()
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ Y
    g = pd.factorize(d[fe])[0]
    S = np.zeros((g.max() + 1, len(xs)))
    np.add.at(S, g, X * (Y - X @ b)[:, None])
    G = g.max() + 1
    se = np.sqrt(np.diag(XtX @ (S.T @ S) @ XtX) * G / (G - 1))
    groups = [np.flatnonzero(g == k) for k in range(G)]
    bs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[k] for k in RNG.integers(0, G, G)])
        Xb, Yb = X[idx], Y[idx]
        bs.append(np.linalg.lstsq(Xb, Yb, rcond=None)[0])
    bs = np.array(bs)
    return pd.DataFrame({"coef": b, "se_cluster": se, "boot_lo": np.percentile(bs, 2.5, axis=0),
                         "boot_hi": np.percentile(bs, 97.5, axis=0)}, index=xs)


# ----------------------------------------------------------------------------- data
s = answers.load_saves(SRC / "data/raw", SRC / "data/processed/saves.parquet")
p = saves.task_posts(s).copy().sort_values(["ts", "rev_id"])
p = p[p.delta.str.strip().ne("")].copy()
p["author"] = p["task"] + " / " + p["cohort"]
basis = pd.read_parquet(SRC / "data/processed/llm_basis_answers.parquet")
p["check"] = p.rev_id.isin(set(basis.loc[basis.strong_check.fillna(False).astype(bool), "rev_id"]))
print(f"{len(p):,} task posts; {p.task.nunique()} tasks; {p.author.nunique()} authors (task-cohort pairs); "
      f"{p.groupby(['task', 'page']).ngroups} task pages; {int(p.check.sum())} posts with the cached strong-check flag")

# ----------------------------------------------------------------------------- A. concentration
per_author = p.groupby("author").size()
per_page = p.groupby(["task", "page"]).size()
conc = dict(
    posts=len(p), authors=len(per_author), pages=len(per_page),
    author_gini=gini(per_author), author_top10_share=top_share(per_author), authors_with_one_post=float((per_author == 1).mean()),
    author_median_posts=float(per_author.median()),
    page_gini=gini(per_page), page_top10_share=top_share(per_page), pages_with_one_post=float((per_page == 1).mean()),
)
print("\nA. CONCENTRATION OF POSTING")
print(f"  authors: Gini {conc['author_gini']:.2f}; top 10% write {conc['author_top10_share']:.0%} of posts; "
      f"{conc['authors_with_one_post']:.0%} post once; median {conc['author_median_posts']:.0f}")
print(f"  pages:   Gini {conc['page_gini']:.2f}; top 10% hold {conc['page_top10_share']:.0%} of posts; {conc['pages_with_one_post']:.0%} hold one post")

# ----------------------------------------------------------------------------- B. bipartite graph per task
edge = p.groupby(["task", "author", "page"]).size().rename("posts").reset_index()
task_rows, author_rows = [], []
IN_MAIN: dict = {}   # (task, page) -> page is in the task's largest connected group
for task, e in edge.groupby("task"):
    E = list(zip(e.author, e.page))
    n_comp, big = largest_page_share(E)
    page_comp = pd.Series({v[1]: c for v, c in components(E).items() if v[0] == "p"})
    main = page_comp.value_counts().index[0]
    IN_MAIN.update({(task, q): c == main for q, c in page_comp.items()})
    pages_of = e.groupby("author").page.agg(list)
    authors_of = e.groupby("page").author.nunique()
    null_comp, null_big = [], []
    if len(p[p.task == task]) >= MIN_POSTS and len(E) > 3:
        a_arr, p_arr = e.author.to_numpy(), e.page.to_numpy()
        for _ in range(N_NULL):
            En = list(set(zip(a_arr, RNG.permutation(p_arr))))
            c, b = largest_page_share(En)
            null_comp.append(c)
            null_big.append(b)
    pw = e.groupby("page").posts.sum()
    task_rows.append(dict(
        task=task, posts=int(e.posts.sum()), authors=e.author.nunique(), pages=e.page.nunique(),
        author_gini=gini(e.groupby("author").posts.sum()), effective_pages=float(1 / ((pw / pw.sum()) ** 2).sum()),
        share_authors_multi_page=float((pages_of.map(len) >= 2).mean()), median_authors_per_page=float(authors_of.median()),
        page_components=n_comp, largest_component_page_share=big,
        null_components_mean=float(np.mean(null_comp)) if null_comp else np.nan,
        null_largest_share_mean=float(np.mean(null_big)) if null_big else np.nan,
        null_largest_share_lo=float(np.percentile(null_big, 2.5)) if null_big else np.nan,
        null_largest_share_hi=float(np.percentile(null_big, 97.5)) if null_big else np.nan))
    # bridges: an author whose removal splits its pages into more than one component
    for a, pgs in pages_of.items():
        joined = 0
        if len(pgs) >= 2:
            comp = components([x for x in E if x[0] != a])
            ids = {comp.get(("p", q), ("alone", q)) for q in pgs}
            joined = len(ids) - 1
        author_rows.append(dict(task=task, author=a, n_pages=len(pgs), components_joined=joined))
T = pd.DataFrame(task_rows).sort_values("posts", ascending=False)
A = pd.DataFrame(author_rows)
first = p.groupby("author").ts.min()
A = A.merge(pd.DataFrame({"posts": per_author, "first_ts": first, "span_min": (p.groupby("author").ts.max() - first).dt.total_seconds() / 60,
                          "checks": p.groupby("author").check.sum()}), left_on="author", right_index=True)
A["multi_page"] = A.n_pages >= 2
A["bridge"] = A.components_joined >= 1
A["any_check"] = A.checks > 0
A["arrival_pct"] = A.groupby("task").first_ts.rank(pct=True)
A["log_posts"] = np.log(A.posts)
big_tasks = T[T.posts >= MIN_POSTS].task
print("\nB. WHO CONNECTS PAGES (author-page graph within each task)")
print(f"  authors on one page: {(A.n_pages == 1).mean():.0%}; on two: {(A.n_pages == 2).mean():.0%}; on three or more: {(A.n_pages >= 3).mean():.0%}")
print(f"  bridges (removing the author separates pages that are otherwise unconnected): {int(A.bridge.sum())} of {len(A)} authors ({A.bridge.mean():.0%});"
      f" they write {A.loc[A.bridge, 'posts'].sum() / A.posts.sum():.0%} of posts")
Tb = T[T.task.isin(big_tasks)]
below = int((Tb.largest_component_page_share < Tb.null_largest_share_lo).sum())
above = int((Tb.largest_component_page_share > Tb.null_largest_share_hi).sum())
print(f"  tasks with >= {MIN_POSTS} posts: {len(Tb)}. Largest connected group holds a median {Tb.largest_component_page_share.median():.0%} of a task's pages"
      f" (random graphs with the same links per author and page: {Tb.null_largest_share_mean.median():.0%}).")
print(f"  more fragmented than the random graphs in {below} tasks, more connected in {above}, within the random range in {len(Tb) - below - above}")
print(Tb[["task", "posts", "authors", "pages", "effective_pages", "share_authors_multi_page", "page_components",
          "largest_component_page_share", "null_largest_share_mean"]].round(2).to_string(index=False))

# ----------------------------------------------------------------------------- C. checking and participation pattern
M = A[A.task.isin(big_tasks)].copy()
print(f"\nC. IS CHECKING CONCENTRATED AMONG AUTHORS WITH A PARTICULAR PARTICIPATION PATTERN?  ({len(M)} authors in {M.task.nunique()} tasks)")
print(f"  authors with any strong-check post: {int(M.any_check.sum())} ({M.any_check.mean():.1%}); in OECD equity: {int(M[M.task == 'oecd-equity'].any_check.sum())}")
desc = M.groupby("bridge").agg(authors=("posts", "size"), posts=("posts", "mean"), pages=("n_pages", "mean"), any_check=("any_check", "mean"), arrival_pct=("arrival_pct", "mean")).round(3)
print(desc.to_string())
XS = ["log_posts", "multi_page", "bridge", "arrival_pct"]
reg_rows = []
for name, sub in (("all tasks", M), ("without OECD equity", M[M.task != "oecd-equity"])):
    r = lpm_fe(sub, "any_check", XS).round(4)
    r.insert(0, "sample", name)
    r.insert(1, "authors", len(sub))
    reg_rows.append(r.reset_index(names="term"))
    print(f"\n  linear probability model of 'author has a strong-check post', task fixed effects — {name} (n={len(sub)})")
    print(r.drop(columns=["sample", "authors"]).to_string())
REG = pd.concat(reg_rows)

# ----------------------------------------------------------------------------- D. who brings an existing value to a new page
v = answers.answer_values(pd.read_parquet(SRC / "data/processed/llm_answers.parquet"), s,
                          statuses=("submitted", "planned", "quoted", "advised", "expected"))
v = v[v.rev_id.isin(p.rev_id)].drop_duplicates(["rev_id", "q", "parsed"])
v = v.drop(columns=[c for c in ("page", "ts", "task", "cohort") if c in v.columns]).merge(p[["rev_id", "page", "ts", "task", "author"]], on="rev_id")
pairs = {r: set(zip(g.q, g.parsed)) for r, g in v.groupby("rev_id")}
entry_rows = []
for task, g in p.groupby("task"):
    on_page: dict = {}      # page -> question-value pairs already there
    in_task: set = set()
    been: dict = {}         # author -> pages written on
    for r in g.itertuples():
        mine = pairs.get(r.rev_id, set())
        if r.page not in been.get(r.author, set()):
            here = on_page.get(r.page, set())
            imported = {x for x in mine if x in in_task and x not in here}
            entry_rows.append(dict(task=task, author=r.author, rev_id=r.rev_id, page=r.page, page_is_new=r.page not in on_page,
                                   mover=bool(been.get(r.author)), n_values=len(mine), imports_value=bool(imported),
                                   brings_new_value=bool({x for x in mine if x not in in_task}), prior_task_values=len(in_task)))
        been.setdefault(r.author, set()).add(r.page)
        on_page.setdefault(r.page, set()).update(mine)
        in_task |= mine
ENT = pd.DataFrame(entry_rows)
Ev = ENT[ENT.task.isin(big_tasks) & (ENT.prior_task_values > 0)].copy()
print(f"\nD. WHO BRINGS AN EXISTING VALUE TO A PAGE THAT DID NOT HAVE IT?  ({len(Ev)} page entries: an author's first post on a page, once the task holds at least one value)")
dsc = Ev.groupby(["mover", "page_is_new"]).agg(entries=("imports_value", "size"), imports_existing_value=("imports_value", "mean"), brings_new_value=("brings_new_value", "mean")).round(3)
dsc.index = dsc.index.set_names(["author_wrote_elsewhere_in_task_before", "opens_a_new_page"])
print(dsc.to_string())
Ev["mover_f"], Ev["new_page_f"] = Ev.mover.astype(float), Ev.page_is_new.astype(float)
r = lpm_fe(Ev, "imports_value", ["mover_f", "new_page_f"]).round(4)
print("\n  linear probability model of 'entry post carries a value that was elsewhere in the task but not on this page', task fixed effects")
print(r.to_string())
imp = Ev[Ev.imports_value]
print(f"  of {len(imp)} such imports, {imp.mover.mean():.0%} are by authors who had written on another page of the task; {1 - imp.mover.mean():.0%} by authors new to the task")

# ----------------------------------------------------------------------------- E. do the busy pages stay busy?
pm = p[p.task.isin(big_tasks)].copy()
pm["rank"] = pm.groupby("task").cumcount()
pm["half"] = np.where(pm["rank"] < pm.groupby("task")["rank"].transform("max") / 2, "first", "second")
hub_rows = []
for task, g in pm.groupby("task"):
    c = g.groupby(["half", "page"]).size().unstack(0, fill_value=0).reindex(columns=["first", "second"], fill_value=0)
    old = c[c["first"] > 0]
    rho = old["first"].rank().corr(old["second"].rank()) if len(old) >= 5 and old["second"].nunique() > 1 else np.nan
    hub_rows.append(dict(task=task, pages=len(c), top_page_share_first=c["first"].max() / c["first"].sum(), top_page_share_second=c["second"].max() / c["second"].sum(),
                         same_top_page=c["first"].idxmax() == c["second"].idxmax(), second_half_posts_on_first_half_pages=old["second"].sum() / c["second"].sum(),
                         first_half_pages_never_used_again=float((old["second"] == 0).mean()), rank_corr_first_second=rho))
H = pd.DataFrame(hub_rows)
span = pm.groupby(["task", "page"]).ts.agg(["min", "max", "size"])
span["hours"] = (span["max"] - span["min"]).dt.total_seconds() / 3600
multi = span[span["size"] >= 2]
print(f"\nE. DO THE BUSY PAGES STAY BUSY?  ({len(H)} tasks, posts split into a first and second half by order)")
print(f"  the busiest page is the same in both halves in {int(H.same_top_page.sum())} of {len(H)} tasks")
print(f"  median share of second-half posts that go to pages already used in the first half: {H.second_half_posts_on_first_half_pages.median():.0%}")
print(f"  median share of first-half pages never written on again: {H.first_half_pages_never_used_again.median():.0%}")
print(f"  median rank correlation of a page's posts between halves: {H.rank_corr_first_second.median():.2f}")
print(f"  pages with two or more posts: median {multi.hours.median():.1f} hours from first to last post; {(multi.hours < 1).mean():.0%} under one hour; {(multi.hours > 24).mean():.0%} over a day")

# ----------------------------------------------------------------------------- F. what links two pages? time
pair_rows = []
auth_of = pm.groupby(["task", "page"]).author.agg(set)
for task, g in span.groupby(level=0):
    names = g.index.get_level_values(1).to_numpy()
    lo, hi = g["min"].to_numpy(), g["max"].to_numpy()
    sets = [auth_of[(task, q)] for q in names]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            gap = max((lo[j] - hi[i]) / np.timedelta64(1, "h"), (lo[i] - hi[j]) / np.timedelta64(1, "h"), 0.0)
            pair_rows.append((task, gap, bool(sets[i] & sets[j])))
PR = pd.DataFrame(pair_rows, columns=["task", "gap_h", "shared_author"])
PR["gap"] = pd.cut(PR.gap_h, [-1, 0, 1, 6, 24, 1e9], labels=["active at the same time", "under 1 h apart", "1-6 h apart", "6-24 h apart", "over a day apart"])
gp = PR.groupby("gap", observed=True).shared_author.agg(pairs="size", share_with_a_common_author="mean")
print(f"\nF. WHAT LINKS TWO PAGES OF THE SAME TASK?  ({len(PR):,} page pairs; {PR.shared_author.mean():.1%} share an author)")
print(gp.round(3).to_string())
print(f"  of the {int(PR.shared_author.sum()):,} linked pairs, {PR[PR.shared_author].gap_h.eq(0).mean():.0%} were active at the same time")
PR["overlap"], PR["log_gap"], PR["y"] = PR.gap_h.eq(0).astype(float), np.log1p(PR.gap_h), PR.shared_author.astype(float)
print(lpm_fe(PR, "y", ["overlap", "log_gap"]).round(4).to_string())

# ----------------------------------------------------------------------------- G. does being unconnected matter?
pg = span.reset_index()
pg["in_main"] = [IN_MAIN[(t, q)] for t, q in zip(pg.task, pg.page)]
pg["authors"] = [len(auth_of[(t, q)]) for t, q in zip(pg.task, pg.page)]
chk = pm.groupby(["task", "page"]).check.any()
pg["any_check"] = [bool(chk[(t, q)]) for t, q in zip(pg.task, pg.page)]
Ev["in_main"] = [IN_MAIN[(t, q)] for t, q in zip(Ev.task, Ev.page)]
print("\nG. PAGES INSIDE AND OUTSIDE THE LARGEST CONNECTED GROUP OF THEIR TASK")
print(pg.groupby("in_main").agg(pages=("page", "size"), posts=("size", "mean"), authors=("authors", "mean"), single_author=("authors", lambda x: (x == 1).mean()),
                                any_check=("any_check", "mean"), hours_active=("hours", "median")).round(2).to_string())
gi = Ev.groupby(["in_main", "page_is_new"]).agg(entries=("imports_value", "size"), imports_existing_value=("imports_value", "mean"), brings_new_value=("brings_new_value", "mean")).round(3)
gi.index = gi.index.set_names(["page_in_largest_group", "opens_a_new_page"])
print(gi.to_string())
H.round(4).to_csv(OUT / "participation_network_hubs.csv", index=False)
gp.round(4).to_csv(OUT / "participation_network_page_pairs.csv")
pg.drop(columns=["min", "max"]).round(4).to_csv(OUT / "participation_network_pages.csv", index=False)

# ----------------------------------------------------------------------------- save
T.round(4).to_csv(OUT / "participation_network_tasks.csv", index=False)
A.drop(columns=["first_ts"]).round(4).to_csv(OUT / "participation_network_authors.csv", index=False)
REG.to_csv(OUT / "participation_network_regressions.csv", index=False)
ENT.to_csv(OUT / "participation_network_entries.csv", index=False)
summary = dict(
    analysis_date="2026-11-17", source_commit="fc64a28ae3a57ca5c6fe1a407b31a55e71f56131", new_paid_llm_calls=0,
    unit="author = task-cohort pair; link = author saved on page (reads are not recorded)",
    concentration={k: round(v, 4) if isinstance(v, float) else v for k, v in conc.items()},
    authors_one_page=round(float((A.n_pages == 1).mean()), 4), authors_three_plus_pages=round(float((A.n_pages >= 3).mean()), 4),
    bridges=int(A.bridge.sum()), bridge_share_of_authors=round(float(A.bridge.mean()), 4),
    bridge_share_of_posts=round(float(A.loc[A.bridge, "posts"].sum() / A.posts.sum()), 4),
    modelled_tasks=int(len(Tb)), tasks_more_fragmented_than_random=below, tasks_more_connected_than_random=above,
    median_largest_component_page_share=round(float(Tb.largest_component_page_share.median()), 4),
    median_null_largest_component_page_share=round(float(Tb.null_largest_share_mean.median()), 4),
    page_entries=int(len(Ev)), imports=int(len(imp)), imports_by_movers=round(float(imp.mover.mean()), 4),
    import_rate_movers=round(float(Ev[Ev.mover].imports_value.mean()), 4), import_rate_newcomers=round(float(Ev[~Ev.mover].imports_value.mean()), 4),
)
(OUT / "participation_network_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("\nwrote research/outputs/participation_network_{tasks,authors,regressions,entries}.csv and _summary.json")
