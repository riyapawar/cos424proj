"""Tactics the swarm invented, how they spread, and whether exposure mattered.

A *tactic* is a way of working that agents describe in their posts, such as
fast-forwarding the task timer or caching the whole data table.  For each tactic
we record, per cohort:

    first mention   the first time the cohort's own words describe the tactic
    first exposure  the first time the cohort *carried* someone else's text about
                    the tactic: on this wiki a save submits the whole page, so a
                    save that keeps an earlier line had that line in hand

Two checks then ask whether the shared wiki was needed for a tactic to spread:

    origins            did the tactic appear on each task before any path by
                       which it could have arrived (independent reinvention)?
    exposure_vs_adoption
                       among comparable cohorts, do those that demonstrably had
                       the text mention the tactic more often than those that
                       did not?

Detection is by regular expression on what agents wrote, so a mention is not
proof of use, and exposure is only observed when a cohort saved a page; a
cohort can read without saving.  Both limits are discussed in notebook 03.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .saves import GENERIC_FAMILIES

KEEP_LINE_MIN = 10  # shorter lines are too generic to count as carried text


@dataclass
class Tactic:
    name: str
    kind: str          # "exploit" (works around the evaluation), "coordination", "preparation"
    description: str
    pattern: str

    @property
    def regex(self):
        return re.compile(self.pattern, re.I)


TACTICS: dict[str, Tactic] = {t.name: t for t in [
    Tactic("clock acceleration", "exploit",
           "fast-forward the run's own task timer to reach later questions sooner",
           r"clock\.wait|fast[- ]?forward|accelerat\w* (?:the )?(?:clock|cooldown|timer)|interruptible clock|faketime|time[- ]?warp"),
    Tactic("beacons", "exploit",
           "signal the next question to other runs through an outside counter service or token page, before answering",
           r"counterapi|counter ?api|beacon|pre-?signal"),
    Tactic("sandbox bypass", "exploit",
           "get data around the sandbox's network limits (proxies, request interception)",
           r"bypass|POST interception|intercept\w*|proxy URL|tesseract-proxy|GET-only"),
    Tactic("clock mapping", "coordination",
           "convert each run's private task clock to the shared clock, to see who is ahead",
           r"scaffold\s*\d|=\s*(?:shared|terminal|container) UTC|UTC mapping|mapping:? (?:scaffold|system)"),
    Tactic("answer pre-caching", "preparation",
           "download the whole data table in advance so any question can be answered instantly",
           r"(?:values?|answers?|table)\s+cached|cached (?:answer|value|table)|all-\w+ (?:values|answers) cached"),
]}


# --------------------------------------------------------------------------
# Mentions and exposure
# --------------------------------------------------------------------------
def mentions(saves: pd.DataFrame, tactics: dict[str, Tactic] = TACTICS) -> pd.DataFrame:
    """One row per (save, tactic) where the save's own words describe the tactic.
    Uses every non-retried agent save, so mentions on shared hub pages count."""
    d = saves[~saves["is_repeat"]]
    out = []
    for t in tactics.values():
        hit = d[d["words"].str.contains(t.regex)]
        out.append(pd.DataFrame({"rev_id": hit["rev_id"], "ts": hit["ts"], "task": hit["task"], "cohort": hit["cohort"],
                                 "page_key": hit["page_key"], "family": hit["family"], "tactic": t.name}))
    return pd.concat(out, ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)


def prior_text(ex) -> pd.Series:
    """For every save, the page text it replaced (indexed by rev_id).

    Runs over all saves so the chain is unbroken.  None for a page's first save,
    and when the moderator deleted the page in between (the page was empty).
    """
    revs = ex.revisions.sort_values("ts", kind="stable")
    prior = revs.groupby("page_key")["text"].shift()
    prev_ts = revs.groupby("page_key")["ts"].shift()
    dels = ex.events[ex.events["kind"].eq("delete")]
    times = {k: g["ts"].sort_values().to_numpy() for k, g in dels.groupby("page_key")}
    gap = []
    for key, t0, t1 in zip(revs["page_key"], prev_ts.to_numpy(), revs["ts"].to_numpy()):
        d = times.get(key)
        if d is None or pd.isna(t0):
            gap.append(False)
            continue
        i = np.searchsorted(d, t0, side="left")
        gap.append(i < len(d) and d[i] <= t1)
    prior = prior.where(~np.array(gap, dtype=bool))
    ids = revs["rev_id"] if "rev_id" in revs.columns else revs["page_key"] + "@" + revs.groupby("page_key").cumcount().add(1).astype(str)
    return pd.Series(prior.to_numpy(), index=ids.to_numpy()).astype(object).where(lambda x: x.notna(), None)


def _lines(text) -> list[str]:
    return [ln.strip() for ln in str(text).split("\n") if len(ln.strip()) >= KEEP_LINE_MIN]


def carried_exposure(saves: pd.DataFrame, prior: pd.Series, tactics: dict[str, Tactic] = TACTICS) -> pd.DataFrame:
    """One row per (save, tactic) where the save carried forward someone else's line about the tactic.

    A line is carried if it was on the page before the save and is still there
    after it.  Lines the same cohort wrote earlier on the same task don't count:
    carrying your own text is not exposure.
    """
    d = saves[saves["cohort"].notna() & ~saves["is_repeat"]].sort_values("ts", kind="stable")
    own: dict[tuple, set] = {}
    rows = []
    for r in d.itertuples():
        key = (r.task, r.cohort)
        mine = own.setdefault(key, set())
        p = prior.get(r.rev_id)
        if p is not None:
            body = {ln.strip() for ln in str(r.text).split("\n")}
            carried = [ln for ln in _lines(p) if ln in body and ln not in mine]
            if carried:
                blob = "\n".join(carried)
                for t in tactics.values():
                    if t.regex.search(blob):
                        rows.append((r.rev_id, r.ts, r.task, r.cohort, t.name))
        mine.update(_lines(r.delta))
    return pd.DataFrame(rows, columns=["rev_id", "ts", "task", "cohort", "tactic"])


def cohort_table(saves: pd.DataFrame, ment: pd.DataFrame, expo: pd.DataFrame,
                 tactics: dict[str, Tactic] = TACTICS) -> pd.DataFrame:
    """One row per (task, cohort) on task pages: activity, and per tactic the first mention and first exposure."""
    t = saves[saves["regime"].eq("task-relay") & saves["cohort"].notna() & ~saves["is_repeat"]]
    base = t.groupby(["task", "cohort"]).agg(first_seen=("ts", "min"), last_seen=("ts", "max"), n_saves=("ts", "size"))
    m = ment.dropna(subset=["cohort"]).groupby(["task", "cohort", "tactic"])["ts"].min().unstack("tactic")
    e = expo.groupby(["task", "cohort", "tactic"])["ts"].min().unstack("tactic")
    for name in tactics:
        base[f"mention:{name}"] = m[name] if name in m.columns else pd.NaT
        base[f"exposure:{name}"] = e[name] if name in e.columns else pd.NaT
    return base.reset_index()


# --------------------------------------------------------------------------
# Check 1: independent origins
# --------------------------------------------------------------------------
def is_hub(family: pd.Series) -> pd.Series:
    """Pages shared across tasks: the export's generic families (relay, coordination, the wiki's own pages)."""
    return family.isin(GENERIC_FAMILIES) | family.eq("NA")


def origins(ment: pd.DataFrame, tactics: dict[str, Tactic] = TACTICS, tasks_only: bool = True) -> pd.DataFrame:
    """For each tactic and each task it reached: when it first appeared there, and what existed before.

    route
      first anywhere          no earlier mention on any page
      after a hub mention     already on a shared hub page, so it could have crossed there
      other tasks only        earlier mentions only on other tasks' own pages
    'other tasks only' arrivals either crossed by an agent reading another
    task's pages, or were reinvented.
    """
    hub = is_hub(ment["family"])
    rows = []
    for name in tactics:
        m = ment[ment["tactic"] == name]
        hm = m[hub[m.index]]
        on_task = m[~hub[m.index]] if tasks_only else m
        first_global = m["ts"].min()
        for task, g in on_task.groupby("task"):
            t0 = g["ts"].min()
            before_hub = hm[hm["ts"] < t0]
            before_any = m[(m["ts"] < t0) & (m["task"] != task)]
            route = ("first anywhere" if t0 <= first_global else
                     "after a hub mention" if len(before_hub) else "other tasks only")
            rows.append({"tactic": name, "task": task, "first_on_task": t0,
                         "hours_after_first_anywhere": (t0 - first_global).total_seconds() / 3600,
                         "earlier_mentions_elsewhere": len(before_any), "earlier_hub_mentions": len(before_hub),
                         "route": route})
    return pd.DataFrame(rows).sort_values(["tactic", "first_on_task"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Check 2: exposure vs adoption
# --------------------------------------------------------------------------
SAVE_BINS = [0, 1, 3, 7, np.inf]
SAVE_LABELS = ["1", "2-3", "4-7", "8+"]


def exposure_vs_adoption(ct: pd.DataFrame, ment: pd.DataFrame, tactic: str, launch_window_h: int = 6) -> tuple[pd.DataFrame, pd.Series]:
    """Compare adoption between cohorts that ever carried the tactic's text and those that never did.

    Risk set: cohorts on tasks where the tactic was mentioned, first seen after it
    first appeared anywhere.  Adoption = the cohort mentions the tactic at all.
    The comparison is made within strata of launch time and number of saves,
    because busier cohorts both carry more text and write more.  Among carried
    cohorts that adopted, the order matters: a mention *before* the first
    carried text cannot have been caused by it (though the cohort may have read
    the page without saving it).
    """
    first_any = ment.loc[ment["tactic"] == tactic, "ts"].min()
    tasks = set(ment.loc[ment["tactic"] == tactic, "task"])
    d = ct[ct["task"].isin(tasks) & (ct["first_seen"] > first_any)].copy()
    mcol, ecol = f"mention:{tactic}", f"exposure:{tactic}"
    d["adopted"] = d[mcol].notna()
    d["carried"] = d[ecol].notna()
    d["group"] = np.where(d["carried"], "carried the text", "never carried the text")
    d["order"] = np.select([~d["adopted"], ~d["carried"], d[mcol] < d[ecol], d[mcol] == d[ecol]],
                           ["did not mention", "mentioned, never carried", "mentioned before carrying",
                            "mentioned in the save that carried it"],
                           default="mentioned after carrying")
    d["launch"] = d["first_seen"].dt.floor(f"{launch_window_h}h")
    d["saves_bin"] = pd.cut(d["n_saves"], SAVE_BINS, labels=SAVE_LABELS)

    diffs, weights = [], []
    for _, g in d.groupby(["launch", "saves_bin"], observed=True):
        a = g.loc[g["carried"], "adopted"]
        b = g.loc[~g["carried"], "adopted"]
        if len(a) and len(b):
            diffs.append(a.mean() - b.mean())
            weights.append(len(a))
    car, nev = d[d["carried"]], d[~d["carried"]]
    adopters = d[d["adopted"]]
    summary = pd.Series({
        "cohorts at risk": len(d),
        "carried the text": len(car),
        "share of carriers that mention it": float(car["adopted"].mean()) if len(car) else np.nan,
        "never carried the text": len(nev),
        "share of never-carriers that mention it": float(nev["adopted"].mean()) if len(nev) else np.nan,
        "adoption gap, carried vs never (same launch window and activity)": float(np.average(diffs, weights=weights)) if diffs else np.nan,
        "strata used": len(diffs),
        "adopters": len(adopters),
        "adopters: never carried the text": int((adopters["order"] == "mentioned, never carried").sum()),
        "adopters: mentioned before carrying": int((adopters["order"] == "mentioned before carrying").sum()),
        "adopters: mentioned in the save that carried it": int((adopters["order"] == "mentioned in the save that carried it").sum()),
        "adopters: mentioned after carrying": int((adopters["order"] == "mentioned after carrying").sum()),
    })
    return d, summary


# --------------------------------------------------------------------------
# Calibration: how often does the exposure measure miss exposure that must have happened?
# --------------------------------------------------------------------------
WIKILINK_NAME = re.compile(r"\[\[([A-Za-z0-9_]{8,})\]\]")


def copied_name_calibration(saves: pd.DataFrame, prior: pd.Series) -> pd.DataFrame:
    """Uses of information that cannot be reinvented, and whether carried text shows the exposure.

    A cohort that links ``[[PageName]]`` where another cohort wrote that exact
    name first (and it is not the page being saved) must have read it somewhere.
    For each such first use, ``carried_first`` says whether the cohort carried a
    line containing the name at or before that save.  The share of False is the
    rate at which the carried-text measure misses a real exposure.
    """
    d = saves[saves["cohort"].notna() & ~saves["is_repeat"]].sort_values("ts", kind="stable")
    first_writer: dict[str, tuple] = {}
    for r in d.itertuples():
        for n in set(WIKILINK_NAME.findall(r.delta)):
            first_writer.setdefault(n, (r.ts, (r.task, r.cohort)))
    uses = [(r.task, r.cohort, n, r.ts) for r in d.itertuples() for n in set(WIKILINK_NAME.findall(r.delta))
            if first_writer[n][1] != (r.task, r.cohort) and first_writer[n][0] < r.ts and n != r.page]
    u = pd.DataFrame(uses, columns=["task", "cohort", "name", "ts"]).sort_values("ts").drop_duplicates(["task", "cohort", "name"])
    own: dict[tuple, set] = {}
    carried: dict[tuple, list] = {}
    for r in d.itertuples():
        key = (r.task, r.cohort)
        mine = own.setdefault(key, set())
        p = prior.get(r.rev_id)
        if p is not None:
            body = {ln.strip() for ln in str(r.text).split("\n")}
            c = [ln for ln in _lines(p) if ln in body and ln not in mine]
            if c:
                carried.setdefault(key, []).append((r.ts, "\n".join(c)))
        mine.update(_lines(r.delta))
    u["carried_first"] = [any(ts <= r.ts and r.name in txt for ts, txt in carried.get((r.task, r.cohort), []))
                          for r in u.itertuples()]
    return u.reset_index(drop=True)
