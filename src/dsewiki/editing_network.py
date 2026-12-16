"""Editor-page networks and editing sequences within lookup tasks.

The computations are those of ``research/notebooks/agent_swarm_network.ipynb``
(Luke Sanborn), wrapped in functions so the main notebook can call them.

Input: the saves table built by ``peerinf.answers.load_saves``
(``data/processed/saves.parquet``), with columns
rev_id, ts, page_key, task, regime, cohort, label, is_repeat, delta.

Units. An *edit* is a non-empty, non-repeated save on a lookup-task page. An *editor*
is a cohort date tag within one task (or a saved handle, in the sensitivity checks).
Every shuffle permutes editors among the edits of one task inside fixed time blocks,
so pages, times and each editor's number of edits stay as recorded.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

MIN_COHORTS = 20
N_SHUFFLES = 499
SEED = 424
BLUE, ORANGE, GRAY = "#276a87", "#bd5637", "#566879"

SEQUENCE_CATEGORIES = [
    "First recorded page edit", "Join a page", "Return to a shared page",
    "Return to a page used only by this editor",
]
_ABBREVIATED = ["First recorded edit", "Join a page", "Return to a shared page",
                "Return to a page only this editor used"]
_TASK_NAMES = {
    "ihme-cvd-deaths": "Cardiovascular deaths",
    "datausa-language-french": "French speakers by state",
    "datausa-sector61-state": "Education sector by state",
    "datausa-cashiers-masters": "Cashiers with master’s degrees",
    "datausa-occupation-salary-61-62": "Occupation salaries, sectors 61–62",
    "oecd-equity": "OECD education equity",
    "ihme-family-planning": "Family planning",
}


def task_name(task: str) -> str:
    """Readable name for a task key."""
    return _TASK_NAMES.get(task, task.removeprefix("datausa-").replace("-", " ").capitalize())


# --------------------------------------------------------------------------- data
@dataclass
class Samples:
    """The edit samples every analysis below draws on."""
    saves: pd.DataFrame        # all archived saves
    task_saves: pd.DataFrame   # eligible task edits
    tagged: pd.DataFrame       # eligible edits with a cohort tag
    coverage: pd.DataFrame     # per task: eligible edits, tagged edits, cohorts
    tasks: pd.Index            # tasks with at least `min_cohorts` cohort tags
    primary: pd.DataFrame      # tagged edits in those tasks (the main sample)
    matched: pd.DataFrame      # primary edits that also carry a saved handle
    named_all: pd.DataFrame    # all eligible edits in those tasks with a saved handle


def default_saves_path(root: Path | str | None = None) -> Path:
    """Path of the saves table, searching upward for the repository root if none is given."""
    if root is None:
        root = next(p for p in [Path.cwd(), *Path.cwd().parents]
                    if (p / "src/dsewiki").exists())
    return Path(root) / "data/processed/saves.parquet"


def load_task_saves(path: Path | str | None = None, min_cohorts: int = MIN_COHORTS) -> Samples:
    """Read the saves table and build the edit samples."""
    path = Path(path) if path is not None else default_saves_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with peerinf.answers.load_saves('data/raw', 'data/processed/saves.parquet').")
    return build_samples(pd.read_parquet(path), min_cohorts)


def build_samples(saves: pd.DataFrame, min_cohorts: int = MIN_COHORTS) -> Samples:
    """Build the edit samples from an already loaded saves table."""
    task_saves = saves.loc[
        saves.regime.eq("task-relay") & ~saves.is_repeat
        & saves.delta.fillna("").str.strip().ne("")
    ].copy()
    tagged = task_saves.dropna(subset=["cohort"]).copy()
    coverage = task_saves.groupby("task").size().rename("eligible_edits").to_frame()
    coverage = coverage.join(tagged.groupby("task").agg(
        tagged_edits=("rev_id", "size"), cohorts=("cohort", "nunique")
    )).fillna(0).astype(int)
    coverage["tagged_share"] = coverage.tagged_edits / coverage.eligible_edits
    tasks = coverage[coverage.cohorts.ge(min_cohorts)].sort_values("cohorts", ascending=False).index
    primary = tagged[tagged.task.isin(tasks)].copy()
    matched = primary[primary.label.notna() & ~primary.label.isin(["(anon)", ""])].copy()
    named_all = task_saves[
        task_saves.task.isin(tasks) & task_saves.label.notna()
        & ~task_saves.label.isin(["(anon)", ""])
    ].copy()
    return Samples(saves, task_saves, tagged, coverage, tasks, primary, matched, named_all)


# --------------------------------------------------------------- hub dependence
def _shared_pairs(pages):
    pairs = set()
    for editors in pages.values():
        pairs.update(combinations(sorted(editors), 2))
    return pairs


def _largest_group(n_editors, pairs):
    if not pairs:
        return 1
    a, b = np.asarray(sorted(pairs)).T
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(n_editors, n_editors))
    _, memberships = connected_components(graph, directed=False)
    return int(np.bincount(memberships).max())


def hub_dependence(frame: pd.DataFrame, identity: str = "cohort") -> pd.DataFrame:
    """Per task: the most widely edited page (the hub), the share of editors it reaches,
    and the share of editor pairs sharing a page that disappear when it is removed."""
    rows = []
    for task, group in frame.groupby("task", sort=True):
        editor_id, editors = pd.factorize(group[identity], sort=True)
        edges = group.assign(editor_id=editor_id)
        page_editors = edges.groupby("page_key").editor_id.agg(set).to_dict()
        page_edits = edges.page_key.value_counts()
        hub = min(page_editors, key=lambda p: (-len(page_editors[p]), -page_edits[p], p))
        all_pairs = _shared_pairs(page_editors)
        remaining_pairs = _shared_pairs({p: e for p, e in page_editors.items() if p != hub})
        n_editors = len(editors)
        rows.append({
            "task": task, "edits": len(edges), "editors": n_editors, "pages": len(page_editors),
            "hub": hub, "hub_editors": len(page_editors[hub]),
            "hub_editor_share": len(page_editors[hub]) / n_editors,
            "single_editor_page_share": np.mean([len(e) == 1 for e in page_editors.values()]),
            "pairs": len(all_pairs),
            "pairs_lost": len(all_pairs) - len(remaining_pairs),
            "pair_loss_share": (1 - len(remaining_pairs) / len(all_pairs)) if all_pairs else np.nan,
            "largest_group": _largest_group(n_editors, all_pairs) / n_editors,
            "largest_without_hub": _largest_group(n_editors, remaining_pairs) / n_editors,
        })
    return pd.DataFrame(rows).set_index("task")


# ----------------------------------------------------------- page specialization
def _multi_page_share(editor_ids, page_ids, n_editors, n_pages):
    unique_edges = np.unique(editor_ids * n_pages + page_ids)
    degree = np.bincount(unique_edges // n_pages, minlength=n_editors)
    return np.mean(degree >= 2)


def page_specialization(frame: pd.DataFrame, identity: str = "cohort", minutes: int = 360,
                        n_shuffles: int = N_SHUFFLES, seed: int = SEED) -> pd.DataFrame:
    """Per task: share of editors who edited two or more pages, observed and under a shuffle
    of editors among the task's edits inside `minutes`-long blocks."""
    rng = np.random.default_rng(seed)
    rows = []
    for task, group in frame.groupby("task", sort=True):
        editor_ids, editors = pd.factorize(group[identity], sort=True)
        page_ids, pages = pd.factorize(group.page_key, sort=True)
        blocks = list(group.groupby(group.ts.dt.floor(f"{minutes}min")).indices.values())
        movable = [idx for idx in blocks if np.unique(editor_ids[idx]).size > 1
                   and np.unique(page_ids[idx]).size > 1]
        observed = _multi_page_share(editor_ids, page_ids, len(editors), len(pages))
        reference = np.empty(n_shuffles)
        for draw in range(n_shuffles):
            assignment = editor_ids.copy()
            for idx in movable:
                assignment[idx] = rng.permutation(editor_ids[idx])
            reference[draw] = _multi_page_share(assignment, page_ids, len(editors), len(pages))
        q_low, q_high = np.quantile(reference, [.025, .975])
        rows.append({
            "task": task, "editors": len(editors), "observed": observed,
            "shuffled_mean": reference.mean(), "shuffle_low": q_low, "shuffle_high": q_high,
            "gap": observed - reference.mean(),
            "empirical_lower_tail": (1 + np.sum(reference <= observed)) / (n_shuffles + 1),
            "permute_eligible_edit_share": sum(map(len, movable)) / len(group),
        })
    return pd.DataFrame(rows).set_index("task")


def specialization_by_window(frame: pd.DataFrame, identity: str = "cohort",
                             windows=(15, 60, 360, 1440), n_shuffles: int = N_SHUFFLES,
                             seed: int = SEED) -> tuple[dict, pd.DataFrame]:
    """`page_specialization` for several block lengths, and a one-row-per-window summary."""
    by_window = {m: page_specialization(frame, identity, m, n_shuffles, seed) for m in windows}
    summary = pd.DataFrame({
        m: {"median_gap_pp": 100 * r.gap.median(),
            "tasks_below_shuffled_mean": r.gap.lt(0).sum(),
            "median_eligible_edit_share": r.permute_eligible_edit_share.median()}
        for m, r in by_window.items()
    }).T.rename_axis("block_minutes")
    return by_window, summary


# ------------------------------------------------------------- editing sequences
def _edit_history_counts(editors, pages, times, n_pages):
    prior_editors = [set() for _ in range(n_pages)]
    counts = np.zeros(len(SEQUENCE_CATEGORIES), dtype=int)
    boundaries = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1, len(times)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        batch = list(zip(editors[start:stop].tolist(), pages[start:stop].tolist()))
        for editor, page in batch:
            prior = prior_editors[page]
            if not prior:
                counts[0] += 1
            elif editor not in prior:
                counts[1] += 1
            elif len(prior) > 1:
                counts[2] += 1
            else:
                counts[3] += 1
        for editor, page in batch:
            prior_editors[page].add(editor)
    return counts


# At timestamp 0, both editors write before either edit enters the prior history.
assert _edit_history_counts(
    np.array([0, 1, 0, 2, 2, 2]), np.array([0, 0, 0, 0, 1, 1]),
    np.array([0, 0, 1, 2, 2, 3]), 2
).tolist() == [3, 1, 1, 1]


def edit_sequences(frame: pd.DataFrame, identity: str = "cohort", minutes: int = 360,
                   n_shuffles: int = N_SHUFFLES, seed: int = SEED) -> pd.DataFrame:
    """Per task and category (first edit on a page, join, return to a shared page, return to
    a page only this editor used): share of edits observed and under the shuffle. Long format,
    one row per (task, category), with columns observed_pct, shuffle_pct, gap_pp."""
    rng = np.random.default_rng(seed)
    rows = []
    for task, group in frame.groupby("task", sort=True):
        group = group.sort_values(["ts", "rev_id"]).reset_index(drop=True)
        editor_ids, _ = pd.factorize(group[identity], sort=True)
        page_ids, pages = pd.factorize(group.page_key, sort=True)
        time_ids = group.ts.to_numpy()
        blocks = group.groupby(group.ts.dt.floor(f"{minutes}min")).indices
        movable = [idx for idx in blocks.values()
                   if len(idx) > 1 and np.unique(editor_ids[idx]).size > 1]
        observed = _edit_history_counts(editor_ids, page_ids, time_ids, len(pages))
        simulated = np.empty((n_shuffles, len(SEQUENCE_CATEGORIES)), dtype=int)
        for draw in range(n_shuffles):
            shuffled = editor_ids.copy()
            for idx in movable:
                shuffled[idx] = rng.permutation(editor_ids[idx])
            simulated[draw] = _edit_history_counts(shuffled, page_ids, time_ids, len(pages))
        assert observed.sum() == len(group)
        assert np.all(simulated.sum(axis=1) == len(group))
        assert np.all(simulated[:, 0] == observed[0])
        for k, category in enumerate(SEQUENCE_CATEGORIES):
            rows.append({
                "task": task, "category": category, "edits": len(group),
                "observed_pct": 100 * observed[k] / len(group),
                "shuffle_pct": 100 * simulated[:, k].mean() / len(group),
            })
    result = pd.DataFrame(rows)
    result["gap_pp"] = result.observed_pct - result.shuffle_pct
    return result


def sequence_means(sequences: pd.DataFrame) -> pd.DataFrame:
    """Average over tasks of the observed share, shuffle share and gap, per category."""
    means = sequences.groupby("category")[["observed_pct", "shuffle_pct", "gap_pp"]].mean()
    return means.loc[SEQUENCE_CATEGORIES]


def collapse_to_visits(frame: pd.DataFrame, gap_minutes: int = 5) -> pd.DataFrame:
    """Keep the first save of each visit: saves by one editor on one page less than
    `gap_minutes` apart count as one visit."""
    ordered = frame.sort_values(["ts", "rev_id"])
    since = ordered.groupby(["task", "cohort", "page_key"]).ts.diff()
    return ordered.loc[since.isna() | since.gt(pd.Timedelta(minutes=gap_minutes))]


# ------------------------------------------------------------------- sensitivity
def sensitivity(samples: Samples, main: pd.DataFrame | None = None, sequences: pd.DataFrame | None = None,
                n_shuffles: int = N_SHUFFLES, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """The notebook's robustness tables.

    identity:  hub reach, pair loss and the multi-page gap under four editor definitions.
    task_size: the same for tasks with at least 10, 20 and 30 cohort tags.
    returns:   the join and return gaps for date tags or handles, 6-hour or 15-minute blocks,
               and for saves grouped into visits (last row).
    Pass `main` (6-hour `page_specialization` of the primary sample) and `sequences`
    (6-hour `edit_sequences` of the primary sample) to avoid recomputing them.
    """
    s = samples
    if main is None:
        main = page_specialization(s.primary, "cohort", 360, n_shuffles, seed).loc[s.tasks]
    if sequences is None:
        sequences = edit_sequences(s.primary, "cohort", 360, n_shuffles, seed)

    variants = {
        "Tagged edits, date tags": (s.primary, "cohort"),
        "Same named edits, date tags": (s.matched, "cohort"),
        "Same named edits, handles": (s.matched, "label"),
        "All named edits, handles": (s.named_all, "label"),
    }
    rows = []
    for label, (edits, identity) in variants.items():
        graph = hub_dependence(edits, identity)
        shuffled = main if label == "Tagged edits, date tags" else page_specialization(
            edits, identity, 360, n_shuffles, seed)
        rows.append({
            "definition": label, "edits": len(edits), "tasks": len(graph),
            "median_hub_reach_pct": 100 * graph.hub_editor_share.median(),
            "median_shared_pairs_lost_pct": 100 * graph.pair_loss_share.median(),
            "median_observed_multi_page_pct": 100 * shuffled.observed.median(),
            "median_shuffle_gap_pp": 100 * shuffled.gap.median(),
            "tasks_below_shuffle_mean": shuffled.gap.lt(0).sum(),
        })
    identity_table = pd.DataFrame(rows).set_index("definition")

    cohorts_10 = s.coverage.index[s.coverage.cohorts.ge(10)]
    extended = s.tagged[s.tagged.task.isin(cohorts_10)]
    extended_graph = hub_dependence(extended, "cohort")
    extra = extended[~extended.task.isin(s.tasks)]
    extended_shuffle = (pd.concat([main, page_specialization(extra, "cohort", 360, n_shuffles, seed)])
                        if not extra.empty else main)
    size_rows = []
    for cutoff in (10, 20, 30):
        subset = extended_graph[extended_graph.editors.ge(cutoff)]
        gaps = extended_shuffle.loc[subset.index, "gap"]
        size_rows.append({
            "minimum_cohorts": cutoff, "tasks": len(subset),
            "median_pairs_lost_pct": 100 * subset.pair_loss_share.median(),
            "median_six_hour_gap_pp": 100 * gaps.median(),
            "tasks_below_shuffle_mean": int(gaps.lt(0).sum()),
        })
    size_table = pd.DataFrame(size_rows).set_index("minimum_cohorts")

    sequence_variants = {
        "Date tags, six hours": sequences,
        "Date tags, 15 minutes": edit_sequences(s.primary, "cohort", 15, n_shuffles, seed),
        "Saved handles, six hours": edit_sequences(s.matched, "label", 360, n_shuffles, seed),
        "Saved handles, 15 minutes": edit_sequences(s.matched, "label", 15, n_shuffles, seed),
        "Grouped saves, 15 minutes": edit_sequences(collapse_to_visits(s.primary), "cohort", 15,
                                                    n_shuffles, seed),
    }
    returns = pd.DataFrame({
        name: result.groupby("category").gap_pp.mean() for name, result in sequence_variants.items()
    }).T.loc[:, SEQUENCE_CATEGORIES]
    returns["All returns"] = returns[SEQUENCE_CATEGORIES[2:]].sum(axis=1)
    return {"identity": identity_table, "task_size": size_table, "returns": returns}


# ------------------------------------------------------------------------- plots
def plot_hub_dependence(network: pd.DataFrame) -> plt.Figure:
    """Largest connected group of editors per task, with and without the hub page."""
    order = network.sort_values("largest_group").index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, 5.7))
    start = network.loc[order, "largest_without_hub"] * 100
    end = network.loc[order, "largest_group"] * 100
    ax.hlines(y, start, end, color="#c5d4da", linewidth=2)
    ax.scatter(end, y, color=BLUE, label="All pages", zorder=3)
    ax.scatter(start, y, color=ORANGE, label="Most widely edited page removed", zorder=4)
    ax.set_yticks(y, [task_name(t) for t in order])
    ax.set(xlim=(0, 105), xlabel="Share of cohort tags in largest connected group (%)",
           title="Dependence on the most widely edited page")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3, frameon=False)
    fig.tight_layout()
    return fig


def plot_specialization(main: pd.DataFrame) -> plt.Figure:
    """Share of editors on two or more pages per task: observed against the shuffle."""
    order = main.sort_values("observed").index
    y = np.arange(len(order))
    shown = main.loc[order, ["observed", "shuffled_mean", "shuffle_low", "shuffle_high"]] * 100
    fig, ax = plt.subplots(figsize=(9, 5.7))
    ax.hlines(y, shown.shuffle_low, shown.shuffle_high, color="#accee1",
              linewidth=6, label="Middle 95% of shuffles")
    ax.scatter(shown.shuffled_mean, y, color=BLUE, marker="|", s=140, label="Shuffle mean")
    ax.scatter(shown.observed, y, color=ORANGE, label="Observed", zorder=4)
    ax.set_yticks(y, [task_name(t) for t in order])
    ax.set(xlim=(0, 100), xlabel="Editors contributing to two or more pages (%)",
           title="Fewer editors use multiple pages than expected")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3, frameon=False)
    fig.tight_layout()
    return fig


def plot_joins_returns(sequences: pd.DataFrame) -> plt.Figure:
    """Share of edits in each category in the average task: observed against the shuffle."""
    shown = sequence_means(sequences)
    y = np.arange(len(shown))
    fig, ax = plt.subplots(figsize=(9.6, 3.5))
    ax.barh(y - .17, shown.observed_pct, height=.30, color=BLUE, label="Recorded edits")
    ax.barh(y + .17, shown.shuffle_pct, height=.30, color="#a9c6d3", label="Six-hour shuffle")
    ax.set_yticks(y, _ABBREVIATED)
    ax.invert_yaxis()
    ax.set(xlabel="Share of edits in the average task (%)",
           xlim=(0, 1.1 * shown[["observed_pct", "shuffle_pct"]].to_numpy().max()),
           title="Observed edits include fewer joins and more returns")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2, frameon=False)
    fig.tight_layout()
    return fig


def plot_return_gap_robustness(returns: pd.DataFrame) -> plt.Figure:
    """The return gap under the five comparisons in `sensitivity(...)["returns"]`."""
    names = ["Date tags · 6-hour blocks", "Date tags · 15-minute blocks",
             "Saved handles · 6-hour blocks", "Saved handles · 15-minute blocks",
             "Grouped saves · 15-minute blocks"]
    gaps = returns["All returns"].to_numpy()
    y = np.arange(len(gaps))
    fig, ax = plt.subplots(figsize=(8.9, 3.9))
    ax.hlines(y, 0, gaps, color="#b9ccd5", linewidth=3)
    ax.scatter(gaps[:-1], y[:-1], color=BLUE, s=55, zorder=3)
    ax.scatter(gaps[-1], y[-1], color=ORANGE, s=55, zorder=3)
    for i, gap in enumerate(gaps):
        ax.text(gap + .35, i, f"{gap:+.1f}", va="center", fontsize=10)
    ax.axvline(0, linewidth=1, color=GRAY)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set(xlim=(min(0, gaps.min()) - .5, max(0, gaps.max()) + 2),
           xlabel="Observed return share minus shuffle average (percentage points)",
           title="The return gap persists across five comparisons")
    ax.grid(axis="x", alpha=.18)
    fig.tight_layout()
    return fig
