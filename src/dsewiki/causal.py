"""Milestone 3 design: did the moderator reach the swarm, and did deletion matter?

Two questions, one module.

RQ1 (overlap and targeting).  How much of the moderation happened while the agents
were still active, and which live pages did the moderator pick?
    * ``overlap_curves`` / ``deletion_lag``: calendar-time overlap of agent saves
      and deletions, and how long each deleted page had been idle.
    * ``deletion_model``: logistic regression of "deleted in this sweep" on page
      features, pooled over the in-flood sweeps (a propensity model).

RQ2 (effect).  For the pages deleted while agents were active, did deletion change
what agents did?  Matched difference-in-differences in the spirit of the Parler
deplatforming study (lecture 16): for each sweep, deleted pages vs. matched pages
that were live at the same moment and not deleted, before vs. after the sweep.
    * ``sweep_page_panel`` / ``sweep_editor_panel``: one row per unit and sweep.
    * ``matched_did``: coarsened exact matching + DiD (ATT), cluster bootstrap CI.
    * ``matched_event_study``: hour-by-hour treated vs. matched-control series.

Everything is plain numpy/pandas so the project needs no new dependencies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

H = pd.Timedelta(hours=1)
IDLE_BINS_MIN = [0, 15, 30, 60, 360, 1440, np.inf]
IDLE_LABELS = ["<15m", "15-30m", "30-60m", "1-6h", "6-24h", ">24h"]


# --------------------------------------------------------------------------- RQ1

def overlap_curves(revisions: pd.DataFrame, events: pd.DataFrame, freq: str = "1h") -> pd.DataFrame:
    """Cumulative share of all agent saves and of all deletions over calendar time."""
    saves = revisions.set_index("ts").resample(freq).size()
    dels = events[events["event_class"] == "delete"].set_index("ts").resample(freq).size()
    idx = saves.index.union(dels.index)
    out = pd.DataFrame({
        "saves": saves.reindex(idx, fill_value=0),
        "deletions": dels.reindex(idx, fill_value=0),
    })
    out["cum_share_saves"] = out["saves"].cumsum() / out["saves"].sum()
    out["cum_share_deletions"] = out["deletions"].cumsum() / out["deletions"].sum()
    return out


def deletion_lag(revisions: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per deletion event of a page that had agent content before it.

    ``idle_h``: hours between the page's last agent save before the deletion and the
    deletion.  ``swarm_saves_24h``: saves anywhere on the farm in the 24 h before the
    deletion, a measure of whether anyone was around to notice.
    """
    d = events[events["event_class"] == "delete"][["site", "page", "ts"]].rename(columns={"ts": "deleted_ts"})
    r = revisions[["site", "page", "ts"]].sort_values("ts")
    m = pd.merge_asof(d.sort_values("deleted_ts"), r.rename(columns={"ts": "last_save_ts"}),
                      left_on="deleted_ts", right_on="last_save_ts", by=["site", "page"],
                      direction="backward")
    m = m.dropna(subset=["last_save_ts"]).copy()
    m["idle_h"] = (m["deleted_ts"] - m["last_save_ts"]).dt.total_seconds() / 3600
    all_ts = np.sort(revisions["ts"].to_numpy())
    hi = np.searchsorted(all_ts, m["deleted_ts"].to_numpy(), side="left")
    lo = np.searchsorted(all_ts, (m["deleted_ts"] - pd.Timedelta(hours=24)).to_numpy(), side="left")
    m["swarm_saves_24h"] = hi - lo
    return m.reset_index(drop=True)


def _logit_irls(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4, n_iter: int = 100):
    """Logistic regression by Newton/IRLS with a tiny ridge for stability."""
    beta = np.zeros(X.shape[1])
    pen = ridge * np.eye(X.shape[1])
    pen[0, 0] = 0.0  # don't penalise the intercept
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-(X @ beta)))
        W = p * (1 - p)
        hess = X.T @ (X * W[:, None]) + pen
        step = np.linalg.solve(hess, X.T @ (y - p) - pen @ beta)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = 1 / (1 + np.exp(-(X @ beta)))
    hess = X.T @ (X * (p * (1 - p))[:, None]) + pen
    se = np.sqrt(np.diag(np.linalg.inv(hess)))
    return beta, se, p


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    ranks = pd.Series(score).rank().to_numpy()
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def deletion_model(panel: pd.DataFrame, features: list[str], fe: str | None = "sweep") -> tuple[pd.DataFrame, float]:
    """Pooled logistic model of P(deleted in this sweep | features), with sweep fixed effects.

    Returns the coefficient table (log-odds, SE, odds ratio, z) and the in-sample AUC.
    Continuous features are standardised, so odds ratios are per standard deviation.
    """
    X = panel[features].astype(float)
    X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    cols = ["intercept"] + features
    mats = [np.ones((len(X), 1)), X.to_numpy()]
    if fe is not None:
        dummies = pd.get_dummies(panel[fe].astype(str), drop_first=True, prefix=fe, dtype=float)
        mats.append(dummies.to_numpy()); cols += list(dummies.columns)
    Xm = np.hstack(mats)
    y = panel["treated"].to_numpy(dtype=float)
    beta, se, p = _logit_irls(Xm, y)
    tab = pd.DataFrame({"coef": beta, "se": se}, index=cols)
    tab["odds_ratio"] = np.exp(tab["coef"])
    tab["z"] = tab["coef"] / tab["se"]
    return tab, _auc(y.astype(int), p)


# --------------------------------------------------------------------------- RQ2 panels

def _alive_pages(revisions: pd.DataFrame, events: pd.DataFrame, t0: pd.Timestamp, site: str | None) -> pd.DataFrame:
    """Pages with agent content that exist at ``t0`` (last save before t0 is after any earlier deletion)."""
    r = revisions[revisions["ts"] < t0]
    d = events[(events["event_class"] == "delete") & (events["ts"] < t0)]
    if site is not None:
        r, d = r[r["site"] == site], d[d["site"] == site]
    g = r.sort_values("ts").groupby(["site", "page"])
    pg = pd.DataFrame({
        "first_ts": g["ts"].min(),
        "last_ts": g["ts"].max(),
        "n_saves_before": g.size(),
        "creator": g["label"].first(),
        "n_editors": g["label"].agg(lambda s: s[s != "(anon)"].nunique()),
    })
    last_del = d.groupby(["site", "page"])["ts"].max().reindex(pg.index)
    return pg[last_del.isna() | (pg["last_ts"] > last_del)]


def sweep_page_panel(revisions: pd.DataFrame, events: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp,
                     window_h: float = 6, site: str | None = "dse",
                     drop_controls_deleted_later: bool = True) -> pd.DataFrame:
    """One row per page alive at sweep start ``t0``; treated = deleted during [t0, t1].

    Outcomes: ``pre`` = page saved in [t0 - w, t0); ``post`` = saved in (t1, t1 + w].
    Matching covariates: idle time, age, saves in each of the 3 hours before t0,
    number of signed editors, five-character name prefix, creator (for clustering).

    Sweeps on 19 June are two hours apart, so a "control" page can itself be deleted
    inside the post window; by default such pages are dropped from the controls.
    """
    pg = _alive_pages(revisions, events, t0, site)
    is_del = events["event_class"] == "delete"
    dels = events[is_del & (events["ts"] >= t0) & (events["ts"] <= t1)]
    hit = set(map(tuple, dels[["site", "page"]].to_numpy()))
    if drop_controls_deleted_later:
        later = events[is_del & (events["ts"] > t1) & (events["ts"] <= t1 + pd.Timedelta(hours=window_h))]
        later = set(map(tuple, later[["site", "page"]].to_numpy())) - hit
        pg = pg[[k not in later for k in pg.index]]
    r = revisions if site is None else revisions[revisions["site"] == site]
    w = pd.Timedelta(hours=window_h)

    def count(a, b, closed_left=True):
        m = (r["ts"] >= a) & (r["ts"] < b) if closed_left else (r["ts"] > a) & (r["ts"] <= b)
        return r[m].groupby(["site", "page"]).size().reindex(pg.index, fill_value=0)

    out = pd.DataFrame(index=pg.index)
    out["treated"] = [k in hit for k in pg.index]
    out["idle_min"] = (t0 - pg["last_ts"]).dt.total_seconds() / 60
    out["age_h"] = (t0 - pg["first_ts"]).dt.total_seconds() / 3600
    out["n_saves_before"] = pg["n_saves_before"]
    out["n_editors"] = pg["n_editors"]
    for k in (1, 2, 3):
        out[f"saves_h{k}"] = count(t0 - k * H, t0 - (k - 1) * H)
    out["pre_n"] = count(t0 - w, t0)
    out["post_n"] = count(t1, t1 + w, closed_left=False)
    out["pre"] = (out["pre_n"] > 0).astype(float)
    out["post"] = (out["post_n"] > 0).astype(float)
    out["idle"] = pd.cut(out["idle_min"], IDLE_BINS_MIN, labels=IDLE_LABELS, right=False).astype(str)
    out["age"] = pd.cut(out["age_h"], [0, 1, 3, 24, np.inf], labels=["<1h", "1-3h", "3-24h", ">24h"], right=False).astype(str)
    out["pre_pattern"] = ["".join("1" if v > 0 else "0" for v in row)
                          for row in out[["saves_h1", "saves_h2", "saves_h3"]].to_numpy()]
    out["prefix"] = [p[:5] for p in out.index.get_level_values("page")]
    out["creator"] = pg["creator"]
    out["sweep_start"] = t0
    return out.reset_index()


def sweep_editor_panel(revisions: pd.DataFrame, events: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp,
                       window_h: float = 6) -> pd.DataFrame:
    """One row per signed agent name active in [t0 - w, t0); treated = had signed a page deleted in the sweep.

    Outcomes are counts of saves anywhere on the farm before (``pre``) and after (``post``).
    """
    sig = revisions[revisions["label"] != "(anon)"]
    w = pd.Timedelta(hours=window_h)
    dels = events[(events["event_class"] == "delete") & (events["ts"] >= t0) & (events["ts"] <= t1)]
    hit = dels[["site", "page"]].drop_duplicates()
    treated = set(sig[sig["ts"] < t0].merge(hit, on=["site", "page"])["label"])
    pre = sig[(sig["ts"] >= t0 - w) & (sig["ts"] < t0)]
    post = sig[(sig["ts"] > t1) & (sig["ts"] <= t1 + w)]
    out = pd.DataFrame({"pre": pre.groupby("label").size().astype(float)})
    out["post"] = post.groupby("label").size().reindex(out.index, fill_value=0).astype(float)
    out["treated"] = out.index.isin(treated)
    last = pre.groupby("label")["ts"].max()
    out["recency"] = pd.cut((t0 - last).dt.total_seconds() / 60, [0, 30, 120, np.inf],
                            labels=["<30m", "30-120m", ">2h"], right=False).astype(str)
    out["pre_bin"] = pd.cut(out["pre"], [0, 1, 3, 10, np.inf], labels=["1", "2-3", "4-10", "11+"]).astype(str)
    out["sweep_start"] = t0
    return out.rename_axis("label").reset_index()


# --------------------------------------------------------------------------- RQ2 estimators

def _cem_frame(df: pd.DataFrame, cells: list[str]) -> tuple[pd.DataFrame, int]:
    df = df.copy()
    df["cell"] = df[cells].astype(str).agg("|".join, axis=1)
    has_both = df.groupby("cell")["treated"].agg(lambda t: bool(t.any() and (~t).any()))
    keep = df["cell"].map(has_both)
    n_unmatched = int(df.loc[~keep, "treated"].sum())
    return df[keep].reset_index(drop=True), n_unmatched


def _att(cell: np.ndarray, treated: np.ndarray, y: np.ndarray, w: np.ndarray, K: int) -> np.ndarray:
    """CEM ATT for each row of weights ``w`` (shape B x n): sum_k share_k (mean_t,k - mean_c,k)."""
    onehot = np.zeros((len(cell), K)); onehot[np.arange(len(cell)), cell] = 1
    wt, wc = w * treated, w * ~treated
    nt, nc = wt @ onehot, wc @ onehot
    st, sc = (wt * y) @ onehot, (wc * y) @ onehot
    ok = (nt > 0) & (nc > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = np.where(ok, st / nt - sc / nc, 0.0)
        share = np.where(ok, nt, 0.0) / np.where(ok, nt, 0.0).sum(axis=1, keepdims=True)
    return (share * diff).sum(axis=1)


def matched_did(df: pd.DataFrame, cells: list[str], cluster: str | None = None,
                n_boot: int = 1000, seed: int = 0) -> dict:
    """Coarsened-exact-matched difference-in-differences (ATT) on ``post - pre``.

    Treated units are compared with controls in the same cell of ``cells``; controls
    are reweighted to the treated units' cell mix.  The 95 % CI comes from a bootstrap
    that resamples ``cluster`` values (e.g. the page's creator, since pages written by
    the same agent are not independent); without ``cluster`` it resamples rows.
    """
    m, n_unmatched = _cem_frame(df, cells)
    res = dict(n_treated=int(m["treated"].sum()), n_unmatched_treated=n_unmatched,
               n_control=int((~m["treated"]).sum()))
    if res["n_treated"] == 0:
        return res | dict(did=np.nan, ci_lo=np.nan, ci_hi=np.nan)
    cell = m["cell"].astype("category").cat.codes.to_numpy()
    K = cell.max() + 1
    tr = m["treated"].to_numpy(bool)
    y = (m["post"] - m["pre"]).to_numpy(float)
    one = np.ones((1, len(m)))
    res["did"] = float(_att(cell, tr, y, one, K)[0])
    # weighted levels, for reading the estimate
    for col in ("pre", "post"):
        v = m[col].to_numpy(float)
        res[f"treated_{col}"] = float(v[tr].mean())
        res[f"control_{col}"] = float(res[f"treated_{col}"] - _att(cell, tr, v, one, K)[0])
    rng = np.random.default_rng(seed)
    cl = (m[cluster] if cluster else pd.Series(np.arange(len(m)))).astype(str)
    cl_code = cl.astype("category").cat.codes.to_numpy()
    G = cl_code.max() + 1
    boots = []
    for start in range(0, n_boot, 200):
        b = min(200, n_boot - start)
        draws = rng.integers(0, G, size=(b, G))
        counts = np.zeros((b, G))
        np.add.at(counts, (np.repeat(np.arange(b), G), draws.ravel()), 1)
        boots.append(_att(cell, tr, y, counts[:, cl_code], K))
    boots = np.concatenate(boots)
    res["ci_lo"], res["ci_hi"] = (float(x) for x in np.nanpercentile(boots, [2.5, 97.5]))
    return res


def matched_event_study(revisions: pd.DataFrame, panel: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp,
                        cells: list[str], hours: range = range(-6, 7)) -> pd.DataFrame:
    """Share of treated vs. matched-control pages saved in each hour around a sweep.

    Hour h < 0 covers [t0 + h, t0 + h + 1); hour h >= 0 covers [t1 + h, t1 + h + 1).
    Controls are reweighted to the treated cell mix, as in ``matched_did``.
    """
    m, _ = _cem_frame(panel, cells)
    key = pd.MultiIndex.from_frame(m[["site", "page"]])
    tr = m["treated"].to_numpy(bool)
    share_t = m[tr].groupby("cell").size() / tr.sum()
    rows = []
    r = revisions[["site", "page", "ts"]]
    for h in hours:
        a = (t0 if h < 0 else t1) + h * H
        x = r[(r["ts"] >= a) & (r["ts"] < a + H)]
        saved = key.isin(pd.MultiIndex.from_frame(x[["site", "page"]]))
        s = pd.Series(saved, index=m.index, dtype=float)
        ctl = s[~tr].groupby(m.loc[~tr, "cell"]).mean().reindex(share_t.index)
        rows.append(dict(rel_h=h, treated=float(s[tr].mean()), control=float((ctl * share_t).sum())))
    return pd.DataFrame(rows)


def flood_sweeps(sweeps: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp, min_deleted: int = 10) -> pd.DataFrame:
    """The sweeps that hit while the swarm was active (start in [lo, hi), >= min_deleted deletions)."""
    s = sweeps[(sweeps["start"] >= lo) & (sweeps["start"] < hi) & (sweeps["n_deleted"] >= min_deleted)]
    return s.reset_index(drop=True)
