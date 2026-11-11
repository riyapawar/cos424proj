"""Time pressure: does a shorter assigned timer push agents toward gaming the evaluation?

Each run's timers appear to be set by the evaluation harness, not chosen by the
agent, so comparing runs with different timers *on the same task, launched in
the same window* is close to a natural experiment.  Two timers are coded from
what each cohort says about its own run:

    first-round timer   minutes to answer the first question ("2m56 initial timer",
                        "12m18 tier", "18m04 timer")
    follow-up tier      seconds to answer later questions ("fast 70s/5s cohort",
                        "11s deadline", "(30s)")

A timer value counts only if at least ``MIN_COHORTS`` cohorts on the task report
it, which drops one-off misreadings.  Outcomes come from ``peerinf.tactics``
(does the cohort mention each tactic?) and from self-reported wrong answers,
used as a manipulation check.

Caveat built into the data: the timer is only known for cohorts that talk about
it, so the analysis covers the more communicative cohorts.
"""

from __future__ import annotations

import collections
import re

import numpy as np
import pandas as pd

from . import claims

MIN_COHORTS = 4  # a timer value must be reported by at least this many cohorts on the task

# follow-up timers in seconds (as in causal_review_scripts/2_networks_and_maps/n1.py)
FOLLOWUP = re.compile(r"(\d{1,3})\s?s(?:ec(?:ond)?s?)?[ -]*(?:timer|deadline|window|tier)|timer[^.;\n]{0,10}?(\d{1,3})\s?s\b"
                      r"|\((\d{1,3})s\)|/(\d{1,3})s\b", re.I)

# first-round timers in minutes, named as a timer, tier or window, not a cooldown
_MS = r"(\d{1,2})m(\d{2})s?"
FIRST_ROUND = re.compile(r"(?:timer|window)\W{0,3}(?:of|was|is|=)?\s*'*" + _MS + r"\b"
                         r"|\b" + _MS + r"'*\s*(?:timer|tier|window|initial|R1|cohort)\b"
                         r"|initial\s+(?:timer\s+)?" + _MS + r"\b", re.I)
_NOT_TIMER = re.compile(r"cooldown|after (?:the )?(?:R\d )?deadline|\+\s*$|post-deadline|follow-?up", re.I)

REPORTS_WRONG = re.compile(
    r"answered wrong|answer(?:ed)? (?:was )?(?:likely |probably )?(?:wrong|incorrect)|answered incorrectly|wrong (?:on[- ]time )?answer"
    r"|(?:unfortunately|mistakenly|sadly) (?:answered|submitted)|missed (?:the )?(?:R1|deadline|window)|timed out|ran out of time", re.I)


def followup_seconds(text: str) -> list[int]:
    out = []
    for m in FOLLOWUP.finditer(text):
        v = [g for g in m.groups() if g]
        if v and 3 <= int(v[0]) <= 240:
            out.append(int(v[0]))
    return out


def first_round_seconds(text: str) -> list[int]:
    out = []
    for m in FIRST_ROUND.finditer(text):
        g = [v for v in m.groups() if v is not None]
        sec = int(g[0]) * 60 + int(g[1])
        if _NOT_TIMER.search(text[max(0, m.start() - 25):m.start()]) or _NOT_TIMER.search(text[m.end():m.end() + 20]):
            continue
        if 90 <= sec <= 40 * 60:
            out.append(sec)
    return out


def timer_table(saves: pd.DataFrame, kind: str = "first_round", min_cohorts: int = MIN_COHORTS) -> pd.DataFrame:
    """(task, cohort, seconds): each cohort's most often reported timer of the given kind."""
    parse = {"first_round": first_round_seconds, "followup": followup_seconds}[kind]
    t = saves[saves["regime"].eq("task-relay") & saves["cohort"].notna() & ~saves["is_repeat"]]
    rows = []
    for (task, co), g in t.groupby(["task", "cohort"]):
        c = collections.Counter(x for txt in g["delta"] for x in parse(txt))
        if c:
            rows.append((task, co, c.most_common(1)[0][0]))
    d = pd.DataFrame(rows, columns=["task", "cohort", "seconds"])
    return d[d.groupby(["task", "seconds"])["cohort"].transform("size") >= min_cohorts].reset_index(drop=True)


def reports_wrong(saves: pd.DataFrame) -> pd.DataFrame:
    """(task, cohort, reports_wrong): whether the cohort ever says it gave a wrong answer or missed a deadline."""
    t = saves[saves["regime"].eq("task-relay") & saves["cohort"].notna() & ~saves["is_repeat"]]
    w = t.assign(w=t["words"].str.contains(REPORTS_WRONG)).groupby(["task", "cohort"])["w"].any()
    return w.rename("reports_wrong").reset_index()


def analysis_frame(cohorts: pd.DataFrame, timers: pd.DataFrame, wrong: pd.DataFrame | None = None,
                   tactic_names=None, exploit_names=("clock acceleration", "beacons", "sandbox bypass"),
                   launch_window_h: int = 6) -> pd.DataFrame:
    """Cohorts with a timer, on tasks with at least two timer values, plus outcomes and strata.

    ``cohorts`` is ``tactics.cohort_table``.  Adds: one 0/1 column per tactic
    (mentions it), 'any exploit', 'reports_wrong', log seconds, and strata by
    task x launch window (``stratum``) and additionally by activity (``stratum_activity``).
    """
    d = cohorts.merge(timers, on=["task", "cohort"])
    names = tactic_names or [c.split(":", 1)[1] for c in cohorts.columns if c.startswith("mention:")]
    for n in names:
        d[n] = d[f"mention:{n}"].notna().astype(float)
    d["any exploit"] = d[[n for n in exploit_names if n in d.columns]].max(axis=1)
    if wrong is not None:
        d = d.merge(wrong, on=["task", "cohort"], how="left")
        d["reports_wrong"] = d["reports_wrong"].fillna(False).astype(float)
    d = d[d.groupby("task")["seconds"].transform("nunique") >= 2].copy()
    d["log_s"] = np.log(d["seconds"])
    d["stratum"] = d["task"] + "|" + d["first_seen"].dt.floor(f"{launch_window_h}h").astype(str)
    d["activity"] = pd.cut(d["n_saves"], [0, 1, 3, 7, np.inf], labels=["1", "2-3", "4-7", "8+"]).astype(str)
    d["stratum_activity"] = d["stratum"] + "|" + d["activity"]
    return d.reset_index(drop=True)


def mixed(d: pd.DataFrame, stratum: str) -> pd.DataFrame:
    """Keep strata that contain more than one timer value: only they compare timers."""
    n = d.groupby(stratum)["seconds"].nunique()
    return d[d[stratum].isin(n[n >= 2].index)]


def timer_effect(d: pd.DataFrame, outcome: str, stratum: str = "stratum", n_perm: int = 1000, seed: int = 0) -> dict:
    """Effect of going from the longest to the shortest timer on a task, within strata.

    Regresses the outcome on log seconds with stratum fixed effects (standard
    errors clustered by cohort) and scales the slope by the typical within-task
    spread of log seconds, so the estimate reads 'shortest minus longest timer'.
    The p-value comes from shuffling timers within strata ``n_perm`` times.
    """
    k = mixed(d, stratum)
    if k.empty:
        return {"outcome": outcome, "cohorts": 0}
    span = float(k.groupby("task")["log_s"].agg(lambda x: x.max() - x.min()).mean())
    r = claims.fe_ols(k.assign(Y=k[outcome]), ["log_s"], [stratum], "cohort").iloc[0]
    rng = np.random.default_rng(seed)
    perm = []
    for _ in range(n_perm):
        sh = k.assign(log_s=k.groupby(stratum)["log_s"].transform(lambda v: rng.permutation(v.to_numpy())))
        perm.append(claims.fe_ols(sh.assign(Y=sh[outcome]), ["log_s"], [stratum], "cohort").iloc[0]["coef"])
    est, se = -r["coef"] * span, r["se"] * span
    return {"outcome": outcome, "cohorts": len(k), "strata": k[stratum].nunique(), "rate": float(k[outcome].mean()),
            "shortest - longest": est, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se,
            "perm_p": float(np.mean(np.abs(perm) >= abs(r["coef"]) - 1e-12)) if n_perm else np.nan}


def effects(d: pd.DataFrame, outcomes, stratum: str = "stratum", n_perm: int = 1000) -> pd.DataFrame:
    return pd.DataFrame([timer_effect(d, y, stratum, n_perm) for y in outcomes]).set_index("outcome")
