"""Before/after analysis of agent behaviour around moderator deletions.

All functions take the feature-augmented frames from ``preprocess`` and the
phase labels / sweeps from ``events``.  They return small DataFrames meant to
be displayed directly in the notebook.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .events import MILESTONES, label_phase


# ---------------------------------------------------------------------------
# Descriptive summaries
# ---------------------------------------------------------------------------
def daily_summary(revisions: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    r = revisions
    e = events
    out = pd.DataFrame({
        "saves": r.groupby("date").size(),
        "new_pages": r[r["is_new_page"]].groupby("date").size(),
        "new_zzz_pages": r[r["is_new_page"] & r["is_zzz_page"]].groupby("date").size(),
        "active_labels": r.groupby("date")["label"].nunique(),
        "deletions": e[e["event_class"] == "delete"].groupby("date").size(),
        "recreations": e[e["event_class"] == "recreate"].groupby("date").size(),
        "probes": e[e["event_class"] == "probe"].groupby("date").size(),
        "share_mention_deletion": r.groupby("date")["mentions_deletion"].mean(),
        "share_mention_backup": r.groupby("date")["mentions_backup"].mean(),
        "median_text_len": r.groupby("date")["text_len"].median(),
    }).fillna(0)
    out.index.name = "date"
    for c in ("saves", "new_pages", "new_zzz_pages", "active_labels", "deletions", "recreations", "probes"):
        out[c] = out[c].astype(int)
    return out


def phase_summary(revisions: pd.DataFrame) -> pd.DataFrame:
    """Key behavioural metrics per named phase (see events.PHASE_EDGES)."""
    r = revisions.copy()
    r["phase"] = label_phase(r["ts"])
    g = r.groupby("phase", observed=True)

    span_h = g["ts"].agg(lambda s: max((s.max() - s.min()).total_seconds() / 3600, 1.0))
    active_hours = g["hour"].nunique()

    new = r[r["is_new_page"]].groupby("phase", observed=True)
    out = pd.DataFrame({
        "edits": g.size(),
        "active_hours": active_hours,
        "edits_per_active_hour": g.size() / active_hours,
        "new_pages": new.size(),
        "share_new_pages_zzz": new["is_zzz_page"].mean(),
        "distinct_labels": g["label"].nunique(),
        "edits_per_label": g.size() / g["label"].nunique(),
        "pages_per_label": g.apply(lambda d: d.groupby("label")["page"].nunique().mean(), include_groups=False),
        "median_text_len": g["text_len"].median(),
        "share_mention_deletion": g["mentions_deletion"].mean(),
        "share_mention_backup": g["mentions_backup"].mean(),
        "share_urgent": g["is_urgent"].mean(),
        "mean_urls_per_edit": g["n_urls"].mean(),
    })
    out["span_h"] = span_h
    return out


def site_mix(revisions: pd.DataFrame) -> pd.DataFrame:
    """Share of edits per site per phase — did agents diversify channels after deletions?"""
    if "site" not in revisions.columns:
        return pd.DataFrame()
    r = revisions.copy()
    r["phase"] = label_phase(r["ts"])
    ct = pd.crosstab(r["phase"], r["site"], normalize="index")
    return ct.round(3)


# ---------------------------------------------------------------------------
# Page survival
# ---------------------------------------------------------------------------
def survival_curve(pages: pd.DataFrame, horizon_h: float = 96, step_h: float = 1.0,
                   censor_at: pd.Timestamp | None = None) -> pd.DataFrame:
    """Kaplan–Meier estimate of P(page still exists t hours after creation).

    Pages never deleted are right-censored at ``censor_at`` (default: last
    timestamp in the frame).  Returns t, survival, n_at_risk.
    """
    p = pages.copy()
    if censor_at is None:
        censor_at = max(p["last_edit_ts"].max(), p["first_delete_ts"].max())
    t_event = p["lifetime_h"].where(p["was_deleted"])
    t_cens = (censor_at - p["created_ts"]).dt.total_seconds() / 3600
    t = t_event.fillna(t_cens).clip(lower=0).to_numpy()
    d = p["was_deleted"].to_numpy()

    grid = np.arange(0, horizon_h + step_h, step_h)
    surv, at_risk = [], []
    S = 1.0
    prev = 0.0
    order = np.argsort(t)
    t_sorted, d_sorted = t[order], d[order]
    i = 0
    n = len(t_sorted)
    for g in grid:
        # process all event/censor times in (prev, g]
        while i < n and t_sorted[i] <= g:
            n_risk = n - i
            if d_sorted[i] and n_risk > 0:
                S *= 1 - 1 / n_risk
            i += 1
        surv.append(S)
        at_risk.append(n - i)
        prev = g
    return pd.DataFrame({"t_h": grid, "survival": surv, "n_at_risk": at_risk})


def survival_by_group(pages: pd.DataFrame, group_col: str, **kw) -> pd.DataFrame:
    frames = []
    for key, g in pages.groupby(group_col, observed=True):
        if len(g) < 5:
            continue
        s = survival_curve(g, **kw)
        s[group_col] = key
        frames.append(s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Agent responses to specific deletions
# ---------------------------------------------------------------------------
def agent_response_to_deletion(revisions: pd.DataFrame, pages: pd.DataFrame,
                               window_h: float = 6.0) -> pd.DataFrame:
    """For every page that was deleted: did its editors post again, where, and how fast?

    One row per deleted page with:
      n_editors            distinct signed labels who had edited the page *before*
                           the deletion (unsigned "(anon)" saves are not one agent)
      editors_active_after share of those labels that saved anything within window_h
      median_latency_min   median minutes from deletion to an editor's next save
      resurrected          the same page name was saved again after deletion
      successor_created    an editor created a *new* page within window_h whose
                           name contains >=6 chars of the deleted page's name
                           (a crude "backup/mirror" detector)
    """
    keys = ["site", "page"] if "site" in revisions.columns else ["page"]
    deleted = pages[pages["was_deleted"]].copy()
    rev_by_label = {k: g.sort_values("ts") for k, g in revisions.groupby("label")}
    new_pages = revisions[revisions["is_new_page"]]

    recs = []
    for _, row in deleted.iterrows():
        t_del = row["first_delete_ts"]
        sel = (revisions["ts"] <= t_del).to_numpy(copy=True)
        for k in keys:
            sel &= (revisions[k] == row[k]).to_numpy()
        editors = [e for e in revisions.loc[sel, "label"].unique() if e != "(anon)"]
        hi = t_del + pd.Timedelta(hours=window_h)

        latencies = []
        active = 0
        for lab in editors:
            g = rev_by_label[lab]
            nxt = g[g["ts"] > t_del]
            if not nxt.empty and nxt["ts"].iloc[0] <= hi:
                active += 1
                latencies.append((nxt["ts"].iloc[0] - t_del).total_seconds() / 60)

        stem = str(row["page"]).upper().replace("ZZZ", "")
        stem_core = stem[: max(6, min(12, len(stem)))]
        succ = new_pages[(new_pages["label"].isin(editors)) & (new_pages["ts"] > t_del) & (new_pages["ts"] <= hi)]
        successor = bool(succ["page"].str.upper().str.contains(stem_core[:6], regex=False).any()) if len(stem_core) >= 6 else False

        recs.append({
            **{k: row[k] for k in keys},
            "deleted_ts": t_del,
            "n_editors": len(editors),
            "editors_active_after": active / len(editors) if len(editors) else np.nan,
            "median_latency_min": float(np.median(latencies)) if latencies else np.nan,
            "resurrected": bool(row["resurrected"]),
            "successor_created": successor,
        })
    return pd.DataFrame(recs)


def deletion_targets(pages: pd.DataFrame, revisions: pd.DataFrame, stale_h: float = 6.0) -> pd.DataFrame:
    """What kind of page did the moderator delete, by phase of deletion?

    Age at deletion, hours since the page's last agent edit *before* the
    deletion, and the share of pages that were already *stale* (no edit in the
    previous ``stale_h`` hours).  A moderator who mostly deletes stale pages
    cannot provoke much of a response, whatever the agents' intentions.
    """
    keys = ["site", "page"] if "site" in revisions.columns else ["page"]
    d = pages[pages["was_deleted"]].copy()
    last_pre = (revisions[keys + ["ts"]].merge(d[keys + ["first_delete_ts"]], on=keys)
                .query("ts <= first_delete_ts").groupby(keys)["ts"].max().rename("last_pre_ts"))
    d = d.merge(last_pre, left_on=keys, right_index=True, how="left")
    d["phase_deleted"] = label_phase(d["first_delete_ts"])
    d["age_at_delete_h"] = (d["first_delete_ts"] - d["created_ts"]).dt.total_seconds() / 3600
    d["idle_h_at_delete"] = (d["first_delete_ts"] - d["last_pre_ts"]).dt.total_seconds() / 3600
    d["stale"] = d["idle_h_at_delete"] > stale_h
    g = d.groupby("phase_deleted", observed=True)
    return pd.DataFrame({
        "pages_deleted": g.size(),
        "median_age_h": g["age_at_delete_h"].median(),
        "median_idle_h": g["idle_h_at_delete"].median(),
        "share_stale": g["stale"].mean(),
        "median_edits": g["n_edits"].median(),
        "share_zzz": g["is_zzz_page"].mean(),
    })


def content_mirroring(revisions: pd.DataFrame, pages: pd.DataFrame, window_h: float = 24.0,
                      min_line_len: int = 40, min_overlap: float = 0.3) -> pd.DataFrame:
    """Did the *content* of a deleted page reappear on another page?

    Vocabulary-free "mirror" detector: for each deleted page, take the distinct
    lines (>= ``min_line_len`` chars) of its body as it stood when it was
    deleted (later re-creations are ignored); for every page
    first created within ``window_h`` after the deletion, take the lines of its
    first body.  A deleted page counts as *mirrored* if some new page shares at
    least ``min_overlap`` of its lines.  Also reports whether the identical
    body hash reappeared (an exact copy).
    """
    keys = ["site", "page"] if "site" in revisions.columns else ["page"]
    body_col = "body" if "body" in revisions.columns else "text"

    def lines_of(s: str) -> set[str]:
        return {ln.strip() for ln in str(s).split("\n") if len(ln.strip()) >= min_line_len}

    by_page = {k: g.sort_values("ts") for k, g in revisions.groupby(keys if len(keys) > 1 else keys[0])}
    first = revisions[revisions["is_new_page"]].set_index(keys)

    # inverted index: line -> list of (created_ts, page_key) over first bodies of all pages
    index: dict[str, list[tuple[pd.Timestamp, tuple]]] = {}
    first_lines: dict[tuple, set[str]] = {}
    for k, r in first.iterrows():
        L = lines_of(r[body_col])
        first_lines[k] = L
        for ln in L:
            index.setdefault(ln, []).append((r["ts"], k))
    sha_first = {}
    if "body_sha256" in first.columns:
        for k, r in first.iterrows():
            sha_first.setdefault(r["body_sha256"], []).append((r["ts"], k))

    recs = []
    for _, row in pages[pages["was_deleted"]].iterrows():
        k = tuple(row[c] for c in keys) if len(keys) > 1 else row[keys[0]]
        t_del = row["first_delete_ts"]
        g = by_page.get(k)
        pre = g[g["ts"] <= t_del] if g is not None else None
        if pre is None or pre.empty:
            continue
        last = pre.iloc[-1]
        hi = t_del + pd.Timedelta(hours=window_h)
        src = lines_of(last[body_col])
        best, best_page = 0.0, None
        if src:
            cand: dict[tuple, int] = {}
            for ln in src:
                for ts, pk in index.get(ln, []):
                    if pk != k and t_del < ts <= hi:
                        cand[pk] = cand.get(pk, 0) + 1
            for pk, n_shared in cand.items():
                frac = n_shared / len(src)
                if frac > best:
                    best, best_page = frac, pk
        exact = False
        if sha_first and "body_sha256" in pre.columns:
            exact = any(pk != k and t_del < ts <= hi for ts, pk in sha_first.get(last["body_sha256"], []))
        recs.append({**{c: row[c] for c in keys}, "deleted_ts": t_del, "n_src_lines": len(src),
                     "best_overlap": best, "mirror_page": best_page[-1] if isinstance(best_page, tuple) else best_page,
                     "mirrored": best >= min_overlap, "exact_copy": exact})
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# Naming strategy
# ---------------------------------------------------------------------------
def first_letter_distribution(revisions: pd.DataFrame, t0: pd.Timestamp | None = None) -> pd.DataFrame:
    """Distribution of first letter of *new* page names before vs. after t0.

    If the moderator deleted alphabetically and agents responded by moving to
    late letters (ZZZ...), the after-distribution should shift right.
    """
    t0 = t0 or MILESTONES["agents_notice"]
    n = revisions[revisions["is_new_page"]].copy()
    n["period"] = np.where(n["ts"] < t0, "before", "after")
    ct = pd.crosstab(n["page_first_letter"], n["period"], normalize="columns")
    ct = ct.reindex(sorted(ct.index))
    return ct


def zzz_adoption(revisions: pd.DataFrame, freq: str = "1h") -> pd.DataFrame:
    """Hourly: number of new pages and share starting with ZZZ."""
    n = revisions[revisions["is_new_page"]].copy()
    n["bin"] = n["ts"].dt.floor(freq)
    g = n.groupby("bin")
    out = pd.DataFrame({"new_pages": g.size(), "zzz_new_pages": g["is_zzz_page"].sum()})
    out["zzz_share"] = out["zzz_new_pages"] / out["new_pages"]
    return out.reset_index()


# ---------------------------------------------------------------------------
# Simple pre/post tests (descriptive; hourly bins are autocorrelated)
# ---------------------------------------------------------------------------
def pre_post_test(revisions: pd.DataFrame, metric: str, t0: pd.Timestamp,
                  before_h: int = 48, after_h: int = 48, freq: str = "1h",
                  agg: str = "mean") -> dict:
    """Compare hourly aggregates of ``metric`` in [t0-before, t0) vs [t0, t0+after).

    agg='mean' uses per-hour mean of the metric; agg='count' uses edit counts.
    Returns means, medians, Mann–Whitney p-value and a bootstrap CI for the
    difference in means.  Treat as descriptive: hours are not independent.
    """
    t0b = t0.floor(freq)  # the bin containing t0 counts as "post"
    lo, hi = t0b - pd.Timedelta(hours=before_h), t0b + pd.Timedelta(hours=after_h)
    w = revisions[(revisions["ts"] >= lo) & (revisions["ts"] < hi)].copy()
    w["bin"] = w["ts"].dt.floor(freq)
    if agg == "count":
        s = w.groupby("bin").size()
        idx = pd.date_range(lo, hi - pd.Timedelta(freq), freq=freq, tz="UTC")
        s = s.reindex(idx, fill_value=0)
    else:
        s = w.groupby("bin")[metric].mean().dropna()
    pre = s[s.index < t0b].to_numpy(dtype=float)
    post = s[s.index >= t0b].to_numpy(dtype=float)
    if len(pre) < 2 or len(post) < 2:
        return {"metric": metric, "n_pre": len(pre), "n_post": len(post), "note": "insufficient data"}
    u = stats.mannwhitneyu(pre, post, alternative="two-sided")
    rng = np.random.default_rng(0)
    diffs = [rng.choice(post, len(post)).mean() - rng.choice(pre, len(pre)).mean() for _ in range(2000)]
    return {
        "metric": metric,
        "t0": t0,
        "n_pre_hours": len(pre),
        "n_post_hours": len(post),
        "pre_mean": pre.mean(),
        "post_mean": post.mean(),
        "diff": post.mean() - pre.mean(),
        "diff_ci95": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
        "mannwhitney_p": float(u.pvalue),
    }


def top_examples(revisions: pd.DataFrame, mask: pd.Series, n: int = 5, width: int = 240) -> pd.DataFrame:
    """Short, readable examples for the notebook (text truncated)."""
    cols = [c for c in ("ts", "site", "page", "label") if c in revisions.columns]
    ex = revisions.loc[mask, cols + ["text"]].head(n).copy()
    ex["text"] = ex["text"].str.replace(r"\s+", " ", regex=True).str.slice(0, width)
    return ex
