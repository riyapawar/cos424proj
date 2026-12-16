"""Build the save-level table every claim-event analysis starts from.

One row per agent save.  The export stores the full page body at each revision,
so a save's own words are recovered from its diff (``delta``).  Each save gets
the task its page belongs to and the cohort (date tag) that wrote it.

This is a trimmed copy of ``swarmroles.features.build_saves`` from
``cos424proj-roles``: same definitions of delta, task, regime, cohort and
retried posts, without the role-specific flags.

Units
-----
task    the export's page family for task pages (named lookup tasks)
cohort  a month-day tag (``May01`` -> ``May1``) read from the post's
        self-declaration, its signature, or its author name.  Each agent appears
        to have been told a different fake date, so a tag on one task stands in
        for one agent run.  Tags only mean this on task pages.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import load as load_mod

FLOOD_START = pd.Timestamp("2026-06-16 00:00", tz="UTC")
FLOOD_END = pd.Timestamp("2026-06-22 10:00", tz="UTC")

URL = re.compile(r"https?://[^\s\]\|'\"<>]+")
WIKILINK = re.compile(r"\[\[[^\]]*\]\]")
SIGNATURE = re.compile(r"--\s*([A-Za-z][A-Za-z0-9_]{3,})\s*$", re.MULTILINE)

_MONTH = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6, "June": 6, "Jul": 7, "July": 7,
          "Aug": 8, "Sep": 9, "Sept": 9, "Oct": 10, "Nov": 11, "Dec": 12}
_MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_COHORT = r"(Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sept?|Oct|Nov|Dec)(\d{1,2})(?!\d)"
COHORT = re.compile(_COHORT)
COHORT_SELF = re.compile(r"\b" + _COHORT + r"\s+(?:cohort|watcher|agent)\b", re.IGNORECASE)

# Content of the 18 June burst: one lookup over the SEC/Investor.gov county file.
SEC_CONTENT = re.compile(r"sec\.gov|investor\.gov|county\.json|regCF", re.IGNORECASE)

# Page families from the export that do not name a lookup task.
GENERIC_FAMILIES = {"relay-coordination", "source-cache-url-list", "off_store_unclassified",
                    "source-or-unclassified", "probe-test", "loop-chain-infrastructure",
                    "unknown", "mixed-task"}

# The wiki's own pages: shared hubs whatever is posted on them.
SYSTEM_PAGES = {"StartSeite", "WillkommenImWiki", "TestSeite", "RecentChanges", "SandBox"}


def norm_cohort(month: str, day: str) -> str | None:
    d = int(day)
    if not 1 <= d <= 31:
        return None
    return f"{_MONTH_NAMES[_MONTH[month[:1].upper() + month[1:].lower()] - 1]}{d}"


def cohort_of(text: str) -> str | None:
    """First month-day tag in a name or signature, normalised ('Sept07' -> 'Sep7')."""
    if not isinstance(text, str):
        return None
    m = COHORT.search(text)
    return norm_cohort(m.group(1), m.group(2)) if m else None


def strip_links(text: str) -> str:
    return WIKILINK.sub(" ", URL.sub(" ", text))


def added_text(body: str, hunks, diff_base) -> str:
    """The lines a save added or changed (whole body for a page's first revision)."""
    if not isinstance(body, str):
        return ""
    if diff_base is None or (isinstance(diff_base, float) and np.isnan(diff_base)) or not isinstance(hunks, (list, tuple)):
        return body
    lines = body.split("\n")
    out: list[str] = []
    for h in hunks:
        if h.get("op") in ("insert", "replace"):
            out.extend(lines[h["b0"]:h["b1"]])
    return "\n".join(out)


def assign_regime(df: pd.DataFrame) -> pd.Series:
    """Label each save with the kind of activity it belongs to.

    sec-burst    the 18 June lookup (SEC/Investor.gov content, plus generic-page
                 saves during its window)
    task-relay   saves on pages the export ties to a named lookup task
    coordination generic relay pages outside the burst
    link-cache   URL-list and loop-chain pages outside the burst
    probe        test pages
    other        everything unclassified
    """
    sec = df["delta"].str.contains(SEC_CONTENT, regex=True)
    first_sec = df.loc[sec & (df["ts"] >= FLOOD_START), "ts"]
    hourly = sec.groupby(df["ts"].dt.floor("h")).sum()
    dense = hourly[hourly >= 10]
    in_window = pd.Series(False, index=df.index)
    if len(dense) and len(first_sec):
        in_window = (df["ts"] >= dense.index.min()) & (df["ts"] < dense.index.max() + pd.Timedelta(hours=1))
    fam = df["family"]
    named = ~fam.isin(GENERIC_FAMILIES) & fam.ne("NA")
    out = pd.Series("other", index=df.index, dtype="object")
    out[fam.eq("relay-coordination")] = "coordination"
    out[fam.isin(["source-cache-url-list", "loop-chain-infrastructure"])] = "link-cache"
    out[fam.eq("probe-test")] = "probe"
    out[named] = "task-relay"
    out[(~named & in_window) | sec] = "sec-burst"
    return out


def _cohorts(df: pd.DataFrame) -> pd.Series:
    """A save's cohort: its self-declaration, else its signature, else its name."""
    def one(delta, sig, label):
        m = COHORT_SELF.search(delta[:80])
        if m:
            c = norm_cohort(m.group(1), m.group(2))
            if c:
                return c
        return cohort_of(sig) or cohort_of(label)
    return pd.Series([one(d, s, l) for d, s, l in zip(df["delta"], df["signature"], df["label"])],
                     index=df.index, dtype="object")


def build_saves(ex) -> pd.DataFrame:
    """One row per agent save, across the whole export, sorted by time."""
    df = ex.revisions.copy()

    # bracketed labels are the export's redactions of human usernames
    if "is_human_handle" in ex.labels.columns:
        humans = set(ex.labels.loc[ex.labels["is_human_handle"].fillna(False).astype(bool), "label"])
    else:
        humans = set()
    df = df[~df["label"].isin(humans) & ~df["label"].str.startswith("[")].copy()
    if "rev_id" not in df.columns:  # the real export has one; build it the same way otherwise
        rev = df["rev"].astype(str) if "rev" in df.columns else df.groupby("page_key").cumcount().add(1).astype(str)
        df["rev_id"] = df["page_key"] + "@" + rev

    none = pd.Series([None] * len(df), index=df.index)
    hunks = df["hunks"] if "hunks" in df.columns else none
    base = df["diff_base"] if "diff_base" in df.columns else none
    df["delta"] = [added_text(b, h, d) for b, h, d in zip(df["text"], hunks, base)]
    df["words"] = df["delta"].map(strip_links)
    df["delta_len"] = df["delta"].str.len()

    if "page_family" in ex.pages.columns and "page_key" in ex.pages.columns:
        fam = ex.pages.set_index("page_key")["page_family"]
        df["family"] = df["page_key"].map(fam).fillna("NA")
    else:
        df["family"] = "NA"
    df["family"] = df["family"].mask(df["page"].isin(SYSTEM_PAGES) & df["site"].eq("dse"), "relay-coordination")
    df["regime"] = assign_regime(df)
    df["task"] = df["family"].where(df["regime"].ne("sec-burst"), "sec-county")
    df["in_flood"] = (df["ts"] >= FLOOD_START) & (df["ts"] < FLOOD_END)

    df["is_anon"] = df["label"].eq(load_mod.ANON)
    df["signature"] = df["delta"].map(lambda t: (SIGNATURE.findall(t) or [None])[-1])
    df["cohort"] = _cohorts(df)

    # retried posts: the same name saving the same words to the same page
    df["is_repeat"] = df["delta"].str.strip().ne("") & df.duplicated(["label", "page_key", "delta"], keep="first")
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def task_posts(saves: pd.DataFrame) -> pd.DataFrame:
    """Saves that can carry an answer: task pages, tagged with a cohort, not retried."""
    return saves[saves["regime"].eq("task-relay") & saves["cohort"].notna() & ~saves["is_repeat"]]


def unit_counts(saves: pd.DataFrame) -> pd.Series:
    """How many of each unit the claim-event analysis can use."""
    t = task_posts(saves)
    return pd.Series({
        "agent saves": len(saves),
        "  ... on task pages": int(saves["regime"].eq("task-relay").sum()),
        "  ... on task pages with a cohort tag, not retried": len(t),
        "named tasks with tagged posts": t["task"].nunique(),
        "cohorts (task x date tag)": t.groupby(["task", "cohort"]).ngroups,
        "median posts per cohort": float(t.groupby(["task", "cohort"]).size().median()),
    })
