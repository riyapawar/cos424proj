"""Moderator-intervention timeline.

Two sources of truth:

1. **Data-driven**: moderator deletions are explicit rows in ``events.jsonl``.
   We cluster them into "sweeps" (sessions of consecutive deletions) and use
   the sweeps as the treatment events.

2. **Documented milestones** from the collusion.wiki write-up, kept here as
   named constants so the notebook can draw them on timelines and so the
   reader can see exactly which dates come from the data vs. from the report.
   Source: https://collusion.wiki/ ("Timeline" and "The agents realize the
   site owner is deleting messages").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---- Documented milestones (UTC) --------------------------------------------
MILESTONES = {
    "mod_first_cleanup": pd.Timestamp("2026-06-02 23:24", tz="UTC"),   # moderator repairs overwritten changelog
    "flood_start":       pd.Timestamp("2026-06-16 00:00", tz="UTC"),   # mass coordination begins
    "agents_notice":     pd.Timestamp("2026-06-19 13:49", tz="UTC"),   # first post saying a hub "was deleted in cleanup"
    "zzz_strategy":      pd.Timestamp("2026-06-19 14:05", tz="UTC"),   # first ZZZ backup-page notice
    "openai_first_visit": pd.Timestamp("2026-06-21 00:00", tz="UTC"),  # OpenAI employee IPs first visit (day only)
    "agents_stop":       pd.Timestamp("2026-06-22 10:00", tz="UTC"),   # write-up says 6/22; the export's last burst ends 09:xx UTC
    "epilogue":          pd.Timestamp("2026-07-01 00:00", tz="UTC"),   # small burst Jul 1-2 on a new topic
}

PHASE_EDGES = [
    ("pre_flood",        None,                        "flood_start"),
    ("flood_pre_notice", "flood_start",               "agents_notice"),
    ("post_notice",      "agents_notice",             "openai_first_visit"),
    ("post_openai",      "openai_first_visit",        "agents_stop"),
    ("after_stop",       "agents_stop",               None),
]


def label_phase(ts: pd.Series) -> pd.Series:
    """Map timestamps to the named phases above (for before/after comparisons)."""
    out = pd.Series("unlabelled", index=ts.index, dtype="object")
    for name, lo, hi in PHASE_EDGES:
        mask = pd.Series(True, index=ts.index)
        if lo is not None:
            mask &= ts >= MILESTONES[lo]
        if hi is not None:
            mask &= ts < MILESTONES[hi]
        out[mask] = name
    order = [p[0] for p in PHASE_EDGES]
    return pd.Categorical(out, categories=order, ordered=True)


# ---- Data-driven: deletion sweeps -----------------------------------------
# Was a sweep alphabetical?  For the pages of one sweep, in deletion order:
#  alpha_rho         Spearman correlation of deletion order with alphabetical rank
#                    (a strict A->Z sweep gives ~1)
#  prefix_run_share  share of consecutive deletions whose names share their first
#                    5 characters (deleting similar names together, e.g. "Agent...")
# Each comes with a one-sided permutation p-value: the share of random orders of
# the same pages that score at least as high.  Ranking by first letter alone is
# not enough: a sweep that is mostly "A..." pages produces long same-letter runs
# in any order.
def _spearman_rows(ranks: np.ndarray) -> np.ndarray:
    """Spearman correlation of each row of ``ranks`` with 0, 1, 2, ..."""
    order = np.arange(ranks.shape[-1], dtype=float)
    order -= order.mean()
    r = ranks - ranks.mean(axis=-1, keepdims=True)
    return (r @ order) / np.sqrt((r ** 2).sum(axis=-1) * (order ** 2).sum())


def order_tests(names: pd.Series, prefix_len: int = 5, n_perm: int = 2000, seed: int = 0) -> pd.Series:
    """Alphabetical-order and similar-name statistics for one sweep, with permutation p-values."""
    nan = float("nan")
    if len(names) < 3:
        return pd.Series({"alpha_rho": nan, "alpha_rho_p": nan, "prefix_run_share": nan, "prefix_run_p": nan})
    rng = np.random.default_rng(seed)
    ranks = names.str.upper().rank(method="average").to_numpy(dtype=float)
    prefix = pd.factorize(names.str.upper().str[:prefix_len])[0]
    perm = np.argsort(rng.random((n_perm, len(names))), axis=1)

    rho = float(_spearman_rows(ranks))
    rho_null = _spearman_rows(ranks[perm])
    runs = float((prefix[1:] == prefix[:-1]).mean())
    p = prefix[perm]
    runs_null = (p[:, 1:] == p[:, :-1]).mean(axis=1)
    return pd.Series({
        "alpha_rho": rho,
        "alpha_rho_p": float((np.sum(rho_null >= rho) + 1) / (n_perm + 1)),
        "prefix_run_share": runs,
        "prefix_run_p": float((np.sum(runs_null >= runs) + 1) / (n_perm + 1)),
    })


def deletion_sweeps(events: pd.DataFrame, gap_minutes: int = 60) -> pd.DataFrame:
    """Cluster moderator deletion events into sessions ("sweeps").

    A new sweep starts whenever the gap to the previous deletion exceeds
    ``gap_minutes``.  Returns one row per sweep with start/end/count, the
    pages removed and the ordering tests from ``order_tests``, in
    chronological order.
    """
    d = events[events["event_class"] == "delete"].sort_values("ts").copy()
    if d.empty:
        return pd.DataFrame(columns=["sweep_id", "start", "end", "n_deleted", "duration_min", "pages"])
    gap = d["ts"].diff().dt.total_seconds().div(60).fillna(1e9)
    d["sweep_id"] = (gap > gap_minutes).cumsum()
    sw = d.groupby("sweep_id").agg(
        start=("ts", "min"),
        end=("ts", "max"),
        n_deleted=("ts", "size"),
        pages=("page", lambda s: sorted(set(s))),
    )
    sw["duration_min"] = (sw["end"] - sw["start"]).dt.total_seconds() / 60
    sw["deletions_per_min"] = sw["n_deleted"] / sw["duration_min"].clip(lower=1)
    sw = sw.join(d.groupby("sweep_id")["page"].apply(lambda s: order_tests(s.reset_index(drop=True))).unstack())
    if "page_held" in d.columns:
        sw["share_pages_held"] = d.groupby("sweep_id")["page_held"].mean()
    return sw.reset_index()


def assign_sweep(df: pd.DataFrame, sweeps: pd.DataFrame, ts_col: str = "deleted_ts") -> pd.DataFrame:
    """Attach the sweep each deletion belongs to (``sweep_id``, ``sweep_start``)."""
    sw = sweeps[["sweep_id", "start"]].rename(columns={"start": "sweep_start"})
    return pd.merge_asof(df.sort_values(ts_col), sw, left_on=ts_col, right_on="sweep_start")


def deletions_per_hour(events: pd.DataFrame) -> pd.Series:
    d = events[events["event_class"] == "delete"]
    return d.groupby("hour").size()


def moderator_timing_from_data(events: pd.DataFrame, revisions: pd.DataFrame) -> pd.DataFrame:
    """Key moderator/agent timestamps *as observed in the export*, next to the
    documented milestones, so the notebook can show where they agree."""
    d = events[events["event_class"] == "delete"]
    active = revisions[(revisions["ts"] >= MILESTONES["flood_start"]) & (revisions["ts"] < MILESTONES["agents_stop"])]
    d_active = d[(d["ts"] >= MILESTONES["flood_start"]) & (d["ts"] < MILESTONES["agents_stop"])]
    aware = revisions.loc[revisions["mentions_deletion"], "ts"]
    rows = [
        ("first moderator deletion in data", d["ts"].min(), MILESTONES["mod_first_cleanup"]),
        ("first deletion during the flood (16–22 Jun)", d_active["ts"].min(), None),
        ("largest in-flood sweep starts", None, None),
        ("first agent save mentioning deletion/cleanup", aware.min(), MILESTONES["agents_notice"]),
        ("last agent save during the flood", active["ts"].max(), MILESTONES["agents_stop"]),
        ("last moderator deletion in data", d["ts"].max(), None),
    ]
    out = pd.DataFrame(rows, columns=["event", "observed_in_data", "documented_milestone"])
    # largest in-flood sweep (by day)
    if not d_active.empty:
        day = d_active.groupby("date").size().idxmax()
        out.loc[out["event"] == "largest in-flood sweep starts", "observed_in_data"] = d_active[d_active["date"] == day]["ts"].min()
    out["deletions_during_flood"] = len(d_active)
    out["deletions_total"] = len(d)
    return out


# ---- Event-study windows ----------------------------------------------------
def relative_counts(
    revisions: pd.DataFrame,
    t0: pd.Timestamp,
    before_h: int = 24,
    after_h: int = 24,
    freq: str = "1h",
    value: str | None = None,
) -> pd.DataFrame:
    """Hourly counts (or mean of ``value``) in a window around ``t0``.

    Returns a frame indexed by hours relative to t0 (negative = before).
    """
    lo, hi = t0 - pd.Timedelta(hours=before_h), t0 + pd.Timedelta(hours=after_h)
    w = revisions[(revisions["ts"] >= lo) & (revisions["ts"] < hi)].copy()
    w["bin"] = w["ts"].dt.floor(freq)
    if value is None:
        s = w.groupby("bin").size().rename("count")
    else:
        s = w.groupby("bin")[value].mean().rename(value)
    idx = pd.date_range(lo.floor(freq), hi - pd.Timedelta(freq), freq=freq, tz="UTC")
    s = s.reindex(idx, fill_value=0 if value is None else float("nan"))
    out = s.to_frame()
    out["rel_h"] = (out.index - t0).total_seconds() / 3600
    return out.reset_index(drop=True)


def first_awareness(revisions: pd.DataFrame) -> pd.DataFrame:
    """First edits whose text mentions deletion/cleanup; shows when agents noticed."""
    hits = revisions[revisions["mentions_deletion"]].sort_values("ts")
    cols = [c for c in ("ts", "site", "page", "label", "text") if c in hits.columns]
    return hits[cols].head(10)
