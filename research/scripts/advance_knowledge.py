"""Advance knowledge: did the wiki tell agents what a later round would ask before they reached it?

A run cannot look up the subject of a round it has not been given: the task reveals each question
only when the round arrives. So an author that names the subject of round r before reaching round r
either inferred it or got it from another run. This script measures how often that happens, how it
depends on whether another cohort had already reported that round, and whether it goes with
answering at once. No new LLM calls.

Run from the repository root, after research/scripts/prepare_data.py:
    .venv/bin/python research/scripts/advance_knowledge.py
Input: the pinned switch-classifier snapshot in research/miguel_snapshot plus the public export.

Units. An author is a task-cohort pair. An "arrival" is the first post in which an author reports
having answered round r (pass-1 status "submitted", attributed to itself). Rounds, subjects and
statuses come from the cached pass-1 LLM extraction and are not hand-validated.
"""
from pathlib import Path
import json
import re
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
N_BOOT = 2000
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)

ALIAS = {"czechia": "czech", "slovakia": "slovak", "korea": "south korea", "usa": "united states", "us": "united states"}
INSTANT = re.compile(r"instant|immediately|same second|at once|right away|within \d+ ?s\b|in \d+ ?s\b|prepared|pre-?computed|cached", re.I)


def norm_subject(x) -> str:
    t = re.sub(r"[^a-z0-9 ]", " ", str(x).lower())
    t = " ".join(w for w in t.split() if w not in {"republic", "the", "state", "of"})
    return ALIAS.get(t, t)


def lpm(df, y, xs, fe, cluster="task"):
    """Linear probability model with fixed effects `fe`; intervals from resampling whole `cluster`s."""
    d = df[list(dict.fromkeys([y, fe, cluster] + xs))].copy()
    d[[y] + xs] = d[[y] + xs].astype(float)
    dm = d[[y] + xs] - d.groupby(fe)[[y] + xs].transform("mean")
    X, Y = dm[xs].to_numpy(), dm[y].to_numpy()
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    g = pd.factorize(d[cluster])[0]
    groups = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    bs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[k] for k in RNG.integers(0, len(groups), len(groups))])
        bs.append(np.linalg.lstsq(X[idx], Y[idx], rcond=None)[0])
    bs = np.array(bs)
    return pd.DataFrame({"coef": b, "boot_lo": np.percentile(bs, 2.5, axis=0), "boot_hi": np.percentile(bs, 97.5, axis=0),
                         "share_boot_above_0": (bs > 0).mean(axis=0)}, index=xs)


def diff_boot(df, y, by, cluster="task"):
    """Difference in means of y between by==True and by==False, with a cluster bootstrap."""
    g = pd.factorize(df[cluster])[0]
    groups = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    yv, bv = df[y].to_numpy(float), df[by].to_numpy(bool)
    est = yv[bv].mean() - yv[~bv].mean()
    bs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[k] for k in RNG.integers(0, len(groups), len(groups))])
        yy, bb = yv[idx], bv[idx]
        if bb.any() and (~bb).any():
            bs.append(yy[bb].mean() - yy[~bb].mean())
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ----------------------------------------------------------------------------- data
s = answers.load_saves(SRC / "data/raw", SRC / "data/processed/saves.parquet")
p = saves.task_posts(s).copy().sort_values(["ts", "rev_id"])
p = p[p.delta.str.strip().ne("")].copy()
a = pd.read_parquet(SRC / "data/processed/llm_answers.parquet")
a = a[a.rev_id.isin(p.rev_id) & ~a.suspect].merge(p[["rev_id", "ts", "task", "page", "cohort"]].rename(columns={"cohort": "author"}), on="rev_id")
a["rnum"] = pd.to_numeric(a["round"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
a["subj"] = a.subject.fillna("").map(norm_subject)   # a missing subject must not match another missing subject
a["val"] = a.value_clean.map(lambda v: repr(answers.parse_value(v)))
a = a[a.rnum.notna() & a.subj.ne("") & a.rnum.between(1, 9)].copy()
a["own"] = a.status.eq("submitted") & (a.cohort.eq(a.author) | a.cohort.isna())
print(f"{len(p):,} task posts; {len(a):,} extracted rows with a round and a subject, in {a.task.nunique()} tasks")

# arrivals: an author's first own 'submitted' report of each round
own = a[a.own].sort_values(["ts", "rev_id"])
arr = own.groupby(["task", "author", "rnum"]).agg(T=("ts", "min"), rev_id=("rev_id", "first")).reset_index()
first_rows = own.merge(arr[["task", "author", "rnum", "rev_id"]], on=["task", "author", "rnum", "rev_id"])
arr = arr.merge(first_rows.groupby(["task", "author", "rnum"]).agg(subj=("subj", "first"), vals=("val", lambda x: set(x))).reset_index(), on=["task", "author", "rnum"])
first_post = p.groupby(["task", "cohort"]).ts.min().rename("first_post")
arr = arr.merge(first_post, left_on=["task", "author"], right_index=True)
arr["had_earlier_post"] = arr.first_post < arr["T"]
text = p.set_index("rev_id").delta
arr["instant"] = arr.rev_id.map(lambda r: bool(INSTANT.search(text[r])))
print(f"arrivals (author reports answering round r): {len(arr):,} by {arr.groupby(['task', 'author']).ngroups} authors; by round: {arr.rnum.astype(int).value_counts().sort_index().to_dict()}")

by_item = {k: g for k, g in own.groupby(["task", "rnum", "subj"])}
by_author_rows = {k: g for k, g in a.groupby(["task", "author"])}
edits = {k: g[["page", "ts"]] for k, g in s[s.cohort.notna()].groupby(["task", "cohort"])}
rows = []
for r in arr.itertuples():
    mine = by_author_rows[(r.task, r.author)]
    before = mine[mine.ts < r.T]
    named = before[(before.rnum == r.rnum) & (before.subj == r.subj)]
    reports = by_item.get((r.task, r.rnum, r.subj))
    prior = reports[(reports.ts < r.T) & (reports.author != r.author)] if reports is not None else None
    n_prior = 0 if prior is None else prior.author.nunique()
    lead = np.nan if not n_prior else (r.T - prior.ts.min()).total_seconds() / 60
    seen = False
    if n_prior:
        e = edits.get((r.task, r.author))
        if e is not None:
            m = prior[["page", "ts"]].merge(e[e.ts < r.T], on="page", suffixes=("_report", "_edit"))
            seen = bool((m.ts_edit >= m.ts_report).any())
    # the report was already up before the author's last pre-arrival post, so a forecast was possible
    last_pre = before.ts.max() if len(before) else pd.NaT
    rows.append(dict(named_subject=len(named) > 0, named_value=bool(len(named) and named.val.isin(r.vals).any()),
                     first_named_min_before=(r.T - named.ts.min()).total_seconds() / 60 if len(named) else np.nan,
                     wrong_guess=bool(len(before[(before.rnum == r.rnum) & (before.subj != r.subj)])),
                     n_prior=n_prior, lead_min=lead, seen_report=seen, rows_before=len(before)))
A = pd.concat([arr.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
A["available"] = A.n_prior > 0
A["tr"] = A.task + " | R" + A.rnum.astype(int).astype(str)
M = A[(A.rnum >= 2) & A.had_earlier_post].copy()
print(f"analysis sample: arrivals at round 2 or later by authors with an earlier post: {len(M):,} ({M.groupby(['task', 'author']).ngroups} authors, {M.task.nunique()} tasks)")

# ----------------------------------------------------------------------------- 1. how often, and does availability matter
print("\n1. NAMED THE ROUND'S SUBJECT BEFORE REACHING IT")
t1 = M.groupby("available").agg(arrivals=("named_subject", "size"), named_subject=("named_subject", "mean"), named_value=("named_value", "mean"), wrong_guess=("wrong_guess", "mean")).round(3)
t1.index = t1.index.map({False: "no other cohort had reported this round", True: "another cohort had reported it"})
print(t1.to_string())
est, lo, hi = diff_boot(M, "named_subject", "available")
print(f"  difference in naming the subject: {est:+.3f} (95% task-bootstrap interval {lo:+.3f} to {hi:+.3f})")
est_v, lo_v, hi_v = diff_boot(M, "named_value", "available")
print(f"  difference in naming the value:   {est_v:+.3f} ({lo_v:+.3f} to {hi_v:+.3f})")

# ----------------------------------------------------------------------------- 2. dose: how long it had been available, how many had reported
M["lead"] = pd.cut(M.lead_min.fillna(-1), [-2, 0, 10, 60, 360, 1e9], labels=["not yet reported", "under 10 min", "10-60 min", "1-6 h", "over 6 h"])
t2 = M.groupby("lead", observed=True).agg(arrivals=("named_subject", "size"), named_subject=("named_subject", "mean"), named_value=("named_value", "mean")).round(3)
print("\n2. BY HOW LONG THE ROUND HAD BEEN REPORTED BEFORE THE AUTHOR REACHED IT"); print(t2.to_string())
M["reporters"] = pd.cut(M.n_prior, [-1, 0, 1, 3, 10, 1e9], labels=["0", "1", "2-3", "4-10", "11+"])
t2b = M.groupby("reporters", observed=True).agg(arrivals=("named_subject", "size"), named_subject=("named_subject", "mean"), named_value=("named_value", "mean")).round(3)
print("\n   BY HOW MANY COHORTS HAD REPORTED IT"); print(t2b.to_string())

# ----------------------------------------------------------------------------- 3. where it was: a page the author had saved on, or elsewhere
Av = M[M.available].copy()
t3 = Av.groupby("seen_report").agg(arrivals=("named_subject", "size"), named_subject=("named_subject", "mean"), named_value=("named_value", "mean")).round(3)
t3.index = t3.index.map({False: "only on pages the author had not saved on", True: "on a page the author saved on afterwards"})
print("\n3. WHERE THE EARLIER REPORT WAS (arrivals with a prior report)"); print(t3.to_string())
print(f"  of the {int(Av.named_subject.sum())} forewarned arrivals, {1 - Av[Av.named_subject].seen_report.mean():.0%} had no save on a page carrying the report")

# ----------------------------------------------------------------------------- 4. regression with task-by-round fixed effects
M["log_lead"] = np.log1p(M.lead_min.fillna(0))
M["log_reporters"] = np.log1p(M.n_prior)
M["log_rows_before"] = np.log1p(M.rows_before)
print("\n4. LINEAR PROBABILITY MODELS (95% intervals from resampling tasks)")
reg = []
for name, y, xs, fe in (
    ("named subject ~ availability, task fixed effects", "named_subject", ["available", "log_rows_before"], "task"),
    ("named subject ~ availability, task-by-round fixed effects", "named_subject", ["available", "log_rows_before"], "tr"),
    ("named subject ~ dose, task-by-round fixed effects", "named_subject", ["available", "log_lead", "log_reporters", "seen_report", "log_rows_before"], "tr"),
    ("named value ~ availability, task-by-round fixed effects", "named_value", ["available", "log_rows_before"], "tr"),
):
    t = lpm(M, y, xs, fe).round(4)
    print(f"\n  {name} (n={len(M)})"); print(t.to_string())
    reg.append(t.reset_index(names="term").assign(model=name))

# ----------------------------------------------------------------------------- 5. does it go with answering at once?
print("\n5. LANGUAGE OF THE ARRIVAL POST")
t5 = M.groupby("named_subject").agg(arrivals=("instant", "size"), says_answered_at_once=("instant", "mean")).round(3)
t5.index = t5.index.map({False: "had not named the subject", True: "had named the subject in advance"})
print(t5.to_string())
for y in ("instant",):
    t = lpm(M, y, ["named_subject", "log_rows_before"], "tr").round(4)
    print(f"\n  {y} ~ named in advance, task-by-round fixed effects"); print(t.to_string())
    reg.append(t.reset_index(names="term").assign(model=f"{y} ~ named in advance, task-by-round fixed effects"))
    t = lpm(M, y, ["available", "log_rows_before"], "tr").round(4)
    print(f"  {y} ~ another cohort had reported the round (reduced form)"); print(t.to_string())
    reg.append(t.reset_index(names="term").assign(model=f"{y} ~ availability, task-by-round fixed effects"))

# ----------------------------------------------------------------------------- 6. robustness
print("\n6. ROBUSTNESS OF THE AVAILABILITY DIFFERENCE IN NAMING THE SUBJECT")
rob = []
for name, sub in (("main sample", M), ("without OECD equity", M[M.task != "oecd-equity"]), ("without cashiers-masters", M[M.task != "datausa-cashiers-masters"]),
                  ("rounds 3 and later", M[M.rnum >= 3]), ("authors with at least 3 earlier rows", M[M.rows_before >= 3]),
                  ("report up for at least 10 minutes, or none", M[~M.available | (M.lead_min >= 10)])):
    if sub.available.nunique() < 2:
        continue
    e, l, h = diff_boot(sub, "named_subject", "available")
    rob.append(dict(variant=name, arrivals=len(sub), tasks=sub.task.nunique(), with_report=round(sub[sub.available].named_subject.mean(), 3),
                    without_report=round(sub[~sub.available].named_subject.mean(), 3), difference=round(e, 3), lo=round(l, 3), hi=round(h, 3)))
ROB = pd.DataFrame(rob); print(ROB.to_string(index=False))
bt = M.groupby("task").apply(lambda g: pd.Series({"arrivals": len(g), "with_report": g[g.available].named_subject.mean(), "without_report": g[~g.available].named_subject.mean(),
                                                  "n_without": int((~g.available).sum())}), include_groups=False)
bt = bt[(bt.arrivals >= 15)].sort_values("arrivals", ascending=False)
print("\n   by task (15 or more arrivals):"); print(bt.round(2).to_string())
both = bt.dropna()
print(f"   tasks with both kinds of arrival: {len(both)}; naming is more common with a report in {int((both.with_report > both.without_report).sum())} of them")

# ----------------------------------------------------------------------------- save
A.drop(columns=["vals"]).to_csv(OUT / "advance_knowledge_arrivals.csv", index=False)
pd.concat(reg).to_csv(OUT / "advance_knowledge_regressions.csv", index=False)
ROB.to_csv(OUT / "advance_knowledge_robustness.csv", index=False)
t2.to_csv(OUT / "advance_knowledge_by_lead.csv")
summary = dict(
    analysis_date="2026-11-17", source_commit="fc64a28ae3a57ca5c6fe1a407b31a55e71f56131", new_paid_llm_calls=0,
    unit="arrival = an author's first own report of answering round r; sample = rounds 2+ by authors with an earlier post",
    arrivals_all=int(len(A)), arrivals_sample=int(len(M)), authors=int(M.groupby(["task", "author"]).ngroups), tasks=int(M.task.nunique()),
    named_subject_with_report=round(float(M[M.available].named_subject.mean()), 4), named_subject_without_report=round(float(M[~M.available].named_subject.mean()), 4),
    difference=round(float(est), 4), difference_ci=[round(float(lo), 4), round(float(hi), 4)],
    named_value_with_report=round(float(M[M.available].named_value.mean()), 4), named_value_without_report=round(float(M[~M.available].named_value.mean()), 4),
    forewarned_without_save_on_report_page=round(float(1 - Av[Av.named_subject].seen_report.mean()), 4),
)
(OUT / "advance_knowledge_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("\nwrote research/outputs/advance_knowledge_{arrivals,regressions,robustness,by_lead}.csv and _summary.json")
