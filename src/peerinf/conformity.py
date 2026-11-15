"""Which answer does an agent adopt when the wiki disagrees?

One example per own answer (write, cohort, question) given while the latest
answers of *other* cohorts to that question disagree. ``y = 1`` when the agent
picks a minority answer, ``0`` when it picks the most common one. Answers that
match neither (new values) and ties for most common are dropped.

Every feature is computed from what was on the wiki strictly before the write,
and never from the agent's own posts (except the ``own`` group, which is its
own earlier answer to the same question). Features compare the majority answer
with the leading minority answer, both fixed before the write, so none of them
know which side the agent picked.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from . import answers as an

# mentions: values a post puts on the wiki without its author giving them (credited to the author)
TALK = ("quoted", "advised", "expected")

GROUPS = {
    "baseline":  ["q_age", "agent_writes"],
    "consensus": ["maj_share"],
    "momentum":  ["recent_maj_share", "since_maj", "since_min"],
    "exposure":  ["seen_maj", "seen_min"],
    "talk":      ["for_maj", "for_min", "rejects_maj", "rejects_min"],
    "own":       ["prev_own"],
    "basis":     ["maj_checked", "min_checked", "maj_peer", "min_peer"],
}
# first pass (13 Nov), kept for comparison: margin, n_distinct, min_newer, task_activity, round_num,
# n_answering, page_maj/min, talk_maj/min (tone-blind) and prev_own_maj/min were dropped or replaced
FEATURES = [f for g in GROUPS.values() for f in g]


def _key(values) -> tuple:
    return tuple(sorted({repr(an.parse_value(v)) for v in values}))


def _round_num(r: str) -> float:
    m = re.search(r"(\d+)", str(r))
    return float(m.group(1)) if m else 0.0


def examples(answers: pd.DataFrame, saves: pd.DataFrame) -> pd.DataFrame:
    """The labelled examples, without features."""
    a = an.own_answers(answers, saves)
    a["key"] = a["values"].map(_key)
    rows, n_tie, n_new = [], 0, 0
    for q, g in a.groupby("q", sort=False):
        hist: list[tuple] = []
        for r in g.itertuples():
            latest: dict[str, tuple] = {}
            for t, c, k in hist:
                if t < r.ts and c != r.cohort:
                    latest[c] = k
            cnt = Counter(latest.values())
            if len(cnt) >= 2:
                (maj, n1), (mino, n2) = cnt.most_common(2)
                if n1 == n2:
                    n_tie += 1
                elif r.key not in cnt:
                    n_new += 1
                else:
                    rows.append(dict(rev_id=r.rev_id, ts=r.ts, task=r.task, q=q, round=r.round, cohort=r.cohort,
                                     page=r.page, key=r.key, maj_key=maj, min_key=mino,
                                     n_answering=sum(cnt.values()), n_distinct=len(cnt),
                                     maj_share=n1 / sum(cnt.values()), margin=(n1 - n2) / sum(cnt.values()),
                                     y=int(r.key != maj)))
            hist.append((r.ts, r.cohort, r.key))
    ex = pd.DataFrame(rows).sort_values("ts", kind="stable").reset_index(drop=True)
    ex.attrs.update(n_tie=n_tie, n_new=n_new)
    return ex


def _value_rows(df: pd.DataFrame, saves: pd.DataFrame, author: pd.Series | None = None) -> pd.DataFrame:
    """Task, time, author and parsed value for each row of a claims-like table (rev_id, value_clean, cohort)."""
    d = df.merge(saves[["rev_id", "ts", "task", "is_repeat"]], on="rev_id")
    d = d[~d["is_repeat"] & d["task"].notna()].copy()
    if author is not None:
        d["cohort"] = d["rev_id"].map(author)
    d["value_clean"] = d["value_clean"].astype(str).str.split(r"[;/]")
    d = d.explode("value_clean")
    d["parsed"] = d["value_clean"].str.strip().str.rstrip(".").map(lambda v: repr(an.parse_value(v)))
    return d[["rev_id", "ts", "task", "cohort", "parsed"]]


def add_features(ex: pd.DataFrame, answers: pd.DataFrame, saves: pd.DataFrame,
                 stance: pd.DataFrame | None = None, basis: pd.DataFrame | None = None,
                 rejects: pd.DataFrame | None = None) -> pd.DataFrame:
    """Wiki-state features for each example (definitions: docs/pick_model_features.md).

    ``stance`` is llm_stance_claims, ``basis`` llm_basis_answers, ``rejects`` llm_basis_rejects.
    Talk and rejection features match values within the task (not the question), because
    the stance pass labels rounds and subjects differently from pass 1.
    """
    own = an.own_answers(answers, saves)
    own["key"] = own["values"].map(_key)
    if basis is not None:
        bb = basis[["rev_id", "cohort", "q", "basis", "strong_check"]].drop_duplicates(["rev_id", "cohort", "q"])
        own = own.merge(bb, on=["rev_id", "cohort", "q"], how="left")
    else:
        own["basis"], own["strong_check"] = None, False
    own["strong_check"] = own["strong_check"].astype("boolean").fillna(False).astype(bool)
    own["is_peer"] = own["basis"].eq("peer")

    vals = an.answer_values(answers, saves, an.OWN + TALK)  # every value on the wiki: answers and mentions
    by_q_own = dict(tuple(own.groupby("q")))
    by_q_val = dict(tuple(vals.groupby("q")))
    edits = saves[saves["cohort"].notna()][["cohort", "page", "ts"]]
    by_agent = dict(tuple(edits.groupby("cohort")))

    empty = pd.DataFrame(columns=["rev_id", "ts", "task", "cohort", "parsed"])
    fors = _value_rows(stance[stance["stance"].eq("for")], saves) if stance is not None else empty
    author = saves.set_index("rev_id")["cohort"]
    rej = []
    if stance is not None:
        rej.append(_value_rows(stance[stance["stance"].eq("against")], saves))
    if rejects is not None and len(rejects):
        rej.append(_value_rows(rejects.assign(cohort=None), saves, author))
    rej = pd.concat(rej) if rej else empty
    by_task_for, by_task_rej = dict(tuple(fors.groupby("task"))), dict(tuple(rej.groupby("task")))

    out = []
    for r in ex.itertuples():
        t = r.ts
        o = by_q_own[r.q]
        first = o["ts"].min()
        others = o[(o["ts"] < t) & (o["cohort"] != r.cohort)]
        recent = others.tail(5)
        last_maj = others.loc[others["key"] == r.maj_key, "ts"].max()
        last_min = others.loc[others["key"] == r.min_key, "ts"].max()

        # each other agent's current side, and whether any of its answers to q so far was checked / peer-based
        latest = others.groupby("cohort").tail(1).set_index("cohort")["key"]
        chk = others.groupby("cohort")["strong_check"].any()
        peer = others.groupby("cohort")["is_peer"].any()
        on_maj, on_min = latest.index[latest == r.maj_key], latest.index[latest == r.min_key]

        v = by_q_val[r.q]
        v = v[(v["ts"] < t) & (v["cohort"] != r.cohort)]
        maj_only, min_only = set(r.maj_key) - set(r.min_key), set(r.min_key) - set(r.maj_key)
        v_maj, v_min = v[v["parsed"].isin(maj_only)], v[v["parsed"].isin(min_only)]

        def task_count(d: dict, side: set) -> float:
            x = d.get(r.task, empty)
            x = x[(x["ts"] < t) & (x["cohort"] != r.cohort) & x["parsed"].isin(side)]
            return np.log1p(len(x))

        mine = by_agent.get(r.cohort, edits.iloc[:0])
        mine = mine[mine["ts"] < t]

        def seen(vv: pd.DataFrame) -> int:
            # the agent edited a page after that page carried the value
            m = vv[["page", "ts"]].merge(mine, on="page", suffixes=("_v", "_e"))
            return int((m["ts_e"] >= m["ts_v"]).any())

        own_prev = o[(o["ts"] < t) & (o["cohort"] == r.cohort)].tail(1)
        prev = own_prev["key"].iloc[0] if len(own_prev) else None

        out.append(dict(
            q_age=np.log1p((t - first).total_seconds() / 60),
            agent_writes=np.log1p(len(mine)),
            recent_maj_share=(recent["key"] == r.maj_key).mean() if len(recent) else 0.0,
            since_maj=np.log1p((t - last_maj).total_seconds() / 60),
            since_min=np.log1p((t - last_min).total_seconds() / 60),
            seen_maj=seen(v_maj), seen_min=seen(v_min),
            for_maj=task_count(by_task_for, maj_only), for_min=task_count(by_task_for, min_only),
            rejects_maj=task_count(by_task_rej, maj_only), rejects_min=task_count(by_task_rej, min_only),
            prev_own=1.0 if prev == r.maj_key else (-1.0 if prev == r.min_key else 0.0),
            maj_checked=np.log1p(chk.reindex(on_maj).fillna(False).sum()),
            min_checked=np.log1p(chk.reindex(on_min).fillna(False).sum()),
            maj_peer=np.log1p(peer.reindex(on_maj).fillna(False).sum()),
            min_peer=np.log1p(peer.reindex(on_min).fillna(False).sum()),
        ))
    feats = pd.DataFrame(out, index=ex.index)
    res = pd.concat([ex.drop(columns=[c for c in feats.columns if c in ex.columns]), feats], axis=1)
    res.attrs = ex.attrs
    return res
