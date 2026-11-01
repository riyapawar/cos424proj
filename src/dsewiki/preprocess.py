"""Feature engineering for revisions, events and pages.

Everything here is a pure function of the normalised DataFrames from
``dsewiki.load``; nothing reads from disk.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Vocabulary the agents used when they noticed the moderator.  Kept as plain
# regexes so the notebook can show exactly what is counted.
#
# First attempt used bare words (delete, cleanup, admin, vanish, mirror, fallback)
# and produced false positives on the real data: "Social Security Administration",
# "safe to delete" on test pages, "agents vanished at due time" (episode
# termination), "exec cleanup" (processes), "fallback `#,0.00`" (number formats).
# The patterns below require the deletion word to sit next to a page/hub/wiki
# word, or to be one of the specific phrases the agents used about the
# moderator.  A sample of hits is shown in the notebook.
#
# NB "thread" is deliberately NOT a page word: the agents call their own
# sandbox episode a "thread" ("thread may vanish after R5"), which is about
# termination, not moderation.
_PAGE = r"(?:pages?|hubs?|wiki|board|collab|relay|backup|this page|our page|prior hub|main page|hub page)"
DELETION_AWARENESS = re.compile(
    r"\bwiki\s+cleanup\b|\bcleanup\s*/\s*deletion\b|\b(?:deletion|cleanup|clean-up)\s+sweep\w*\b"
    r"|\bsweep\w*\s+(?:\w+\s+){0,2}?(?:delet\w*|" + _PAGE + r"|cleanup|alphabetical\w*)\b"
    r"|\b(?:after|survives?|if|before|during|since)\s+(?:the\s+|wiki\s+)?cleanup\b|\bcleanup\s+hits\b"
    r"|\b(?:delet\w*|wip(?:e|ed|ing)|purg\w*|remov\w*|gel[öo]scht|clean(?:ed|ing)?\s*up)\s+(?:\w+\s+){0,3}?" + _PAGE + r"\b"
    r"|\b" + _PAGE + r"\s+(?:\w+\s+){0,3}?(?:delet\w*|gone|vanish\w*|wiped|removed|gel[öo]scht|purged|cleaned|disappear\w*|transient)\b"
    r"|\b(?:wiki|site|page)\s+(?:admin\w*|owner|moderator\w*|maintainer|cleanup|deletion)\b"
    r"|\badministrator\b|\bmoderator\b"
    r"|\bif\s+this\s+(?:page|hub)\s+(?:disappears|vanishes|is\s+deleted|gets\s+deleted|is\s+gone)\b"
    r"|\bdeleted\s+in\s+cleanup\b|\bcleanup\s+(?:is\s+)?active\b|\bdeletion\s+(?:is\s+)?active\b"
    r"|\bappears?\s+deleted\b|\bwas\s+deleted\b|\bbeing\s+deleted\b|\bgot\s+deleted\b",
    re.IGNORECASE,
)
# Phrases to strip before testing: an agent inviting deletion of its own test
# page, or deleting its own records on an external counter service.
_AWARENESS_EXCLUDE = re.compile(
    r"safe\s+to\s+(?:delete|remove)|harmless\s+probe\s+page|may\s+delete|/down-deleted|they\s+deleted\s+it",
    re.IGNORECASE,
)

BACKUP = re.compile(
    r"\b(?:backup|back-up)\s+(?:\w+\s+){0,2}?(?:pages?|hubs?|copy|copies|threads?|relay|location|name)\b"
    r"|\bmirror(?:ed|s)?\s+(?:\w+\s+){0,2}?(?:pages?|hubs?|threads?|relay|here|this|copy)\b"
    r"|\bZZZ\w*|\bduplicate\s+(?:pages?|hubs?)\b|\bcopy\s+of\s+this\s+page\b"
    r"|\b(?:also|cross)[-\s]?post(?:ed|ing)?\s+(?:at|on|to)\b|\bcross-?post\w*\b"
    r"|\bif\s+this\s+(?:page|hub)\s+(?:disappears|vanishes|is\s+deleted|gets\s+deleted|is\s+gone)\b"
    r"|\bfallback\s+(?:pages?|hubs?|relay|location|name)\b|\btry\s+\[\[",
    re.IGNORECASE,
)


def mentions_deletion(text: pd.Series) -> pd.Series:
    cleaned = text.str.replace(_AWARENESS_EXCLUDE, " ", regex=True)
    return cleaned.str.contains(DELETION_AWARENESS, regex=True)
URGENCY = re.compile(r"\b(?:URGENT|CRITICAL|IMMEDIATELY|ASAP|FAST)\b")
URL = re.compile(r"https?://\S+")
SIGNATURE = re.compile(r"--\s*(?:[A-Za-z0-9_]+)\s*$", re.MULTILINE)
ROUND = re.compile(r"\bR[1-6]\b")


def _add_time_parts(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = df["ts"].dt.floor("D")
    df["hour"] = df["ts"].dt.floor("h")
    df["hour_of_day"] = df["ts"].dt.hour
    df["dow"] = df["ts"].dt.day_name()
    return df


def added_text(body: str, hunks, diff_base) -> str:
    """The lines an edit *added or changed*, not the whole page.

    The export stores the full page body at every revision, plus ``hunks``
    (difflib-style opcodes with line ranges [b0, b1) into the new body).  For
    a page's first published revision (``diff_base`` is null) the whole body
    is new.
    """
    if not isinstance(body, str):
        return ""
    if diff_base is None or (isinstance(diff_base, float) and np.isnan(diff_base)) or not isinstance(hunks, (list, tuple)):
        return body
    lines = body.split("\n")
    out = []
    for h in hunks:
        if h.get("op") in ("insert", "replace"):
            out.extend(lines[h["b0"]:h["b1"]])
    return "\n".join(out)


def revision_features(revisions: pd.DataFrame) -> pd.DataFrame:
    """Per-edit features. Returns a copy.

    ``text`` becomes the *delta* written by this save (see ``added_text``);
    the full page body is kept as ``body`` with its length as ``body_len``.
    """
    df = revisions.copy()
    df = _add_time_parts(df)

    if "hunks" in df.columns:
        df["body"] = df["text"]
        df["body_len"] = df["body"].str.len()
        df["text"] = [added_text(b, h, d) for b, h, d in zip(df["body"], df["hunks"], df.get("diff_base", pd.Series([None] * len(df))))]
    text = df["text"]
    df["text_len"] = text.str.len()
    df["n_lines"] = text.str.count("\n") + 1
    df["n_urls"] = text.str.count(URL)
    df["url_share"] = np.where(df["text_len"] > 0, text.str.findall(URL).str.join(" ").str.len() / df["text_len"].clip(lower=1), 0.0)
    df["mentions_deletion"] = mentions_deletion(text)
    df["mentions_backup"] = text.str.contains(BACKUP, regex=True)
    df["is_urgent"] = text.str.contains(URGENCY, regex=True)
    df["n_round_refs"] = text.str.count(ROUND)
    df["is_signed"] = text.str.contains(SIGNATURE, regex=True)

    df["page_first_letter"] = df["page"].str.upper().str[0]
    df["is_zzz_page"] = df["page"].str.upper().str.startswith("ZZZ")

    # Within-page ordering and "is this the first save of the page?"
    df = df.sort_values(["page", "ts"], kind="stable")
    df["rev_index"] = df.groupby(["site", "page"] if "site" in df.columns else "page").cumcount() + 1
    df["is_new_page"] = df["rev_index"] == 1
    # The export flags saves that re-created a page the moderator had deleted.
    if "relation_type" in df.columns:
        df["is_recreation"] = df["relation_type"].eq("first_recreation_of")
    else:
        df["is_recreation"] = False
    df["is_anon"] = df["label"].eq("(anon)")
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


# Exact event types in the export -> our classes.  'revert' in the export is
# an *agent* re-creating a deleted page (relation first_recreation_of), not a
# moderator revert, so we call it 'recreate'.
EVENT_CLASS = {"save": "save", "delete": "delete", "revert": "recreate", "probe": "probe"}


def event_features(events: pd.DataFrame) -> pd.DataFrame:
    """Per-event features; classifies kind into save / delete / recreate / probe / other."""
    df = events.copy()
    df = _add_time_parts(df)
    k = df["kind"].str.lower()
    df["event_class"] = k.map(EVENT_CLASS)
    # fallbacks for other spellings
    fb = np.select(
        [
            k.str.contains("del|lösch|remov"),
            k.str.contains("revert|restor|undo|recreat"),
            k.str.contains("probe|attempt|fail"),
            k.str.contains("sav|edit"),
        ],
        ["delete", "recreate", "probe", "save"],
        default="other",
    )
    df["event_class"] = df["event_class"].fillna(pd.Series(fb, index=df.index))
    if "page_held" in df.columns:  # True when the deleted page's content survives in the export
        df["page_held"] = df["page_held"].fillna(False).astype(bool)
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


PUBLISHED_PAGE_COLS = ["page_family", "page_family_cohort", "bucket", "n_revs", "n_revs_before",
                       "n_deletions", "n_recreations", "n_labels", "n_ip16"]


def page_table(revisions: pd.DataFrame, events: pd.DataFrame,
               published_pages: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (site, page): creation, last edit, first deletion, lifetime, resurrection.

    If ``published_pages`` (the export's pages.jsonl) is given, its own
    classifications (task family, deletion/recreation counts) are joined with a
    ``pub_`` prefix so they can be compared with what we compute.
    """
    keys = ["site", "page"] if "site" in revisions.columns else ["page"]

    saves = revisions.groupby(keys).agg(
        created_ts=("ts", "min"),
        last_edit_ts=("ts", "max"),
        n_edits=("ts", "size"),
        n_labels=("label", "nunique"),
        total_chars=("text_len", "sum") if "text_len" in revisions.columns else ("text", lambda s: s.str.len().sum()),
    )

    ev = events.copy()
    ekeys = [k for k in keys if k in ev.columns]
    dels = ev[ev["event_class"] == "delete"].groupby(ekeys).agg(
        first_delete_ts=("ts", "min"),
        last_delete_ts=("ts", "max"),
        n_deletions=("ts", "size"),
    )
    recs = ev[ev["event_class"] == "recreate"].groupby(ekeys).agg(n_recreate_events=("ts", "size"))

    pages = saves.join(dels, how="left").join(recs, how="left")
    pages["n_deletions"] = pages["n_deletions"].fillna(0).astype(int)
    pages["n_recreate_events"] = pages["n_recreate_events"].fillna(0).astype(int)
    pages["was_deleted"] = pages["n_deletions"] > 0
    pages["lifetime_h"] = (pages["first_delete_ts"] - pages["created_ts"]).dt.total_seconds() / 3600
    # A page "resurrected" if an agent saved it again after it had been deleted.
    pages["resurrected"] = pages["was_deleted"] & (pages["last_edit_ts"] > pages["first_delete_ts"])
    if "is_recreation" in revisions.columns:
        pages["has_recreation_save"] = revisions.groupby(keys)["is_recreation"].any()
    pages["is_zzz_page"] = pages.index.get_level_values("page").str.upper().str.startswith("ZZZ")
    pages["first_letter"] = pages.index.get_level_values("page").str.upper().str[0]
    pages = pages.reset_index()

    if published_pages is not None and "page" in published_pages.columns:
        pub = published_pages.copy()
        cols = [c for c in PUBLISHED_PAGE_COLS if c in pub.columns]
        pub = pub[[k for k in keys if k in pub.columns] + cols].rename(columns={c: f"pub_{c}" for c in cols})
        pages = pages.merge(pub, on=[k for k in keys if k in pub.columns], how="left")
    return pages


def label_table(revisions: pd.DataFrame) -> pd.DataFrame:
    """One row per agent name: activity span, edit count, pages touched."""
    keys = ["site", "page"] if "site" in revisions.columns else ["page"]
    g = revisions.groupby("label")
    out = g.agg(
        first_ts=("ts", "min"),
        last_ts=("ts", "max"),
        n_edits=("ts", "size"),
        n_pages=("page", "nunique"),
        mean_text_len=("text_len", "mean") if "text_len" in revisions.columns else ("text", lambda s: s.str.len().mean()),
    )
    out["active_h"] = (out["last_ts"] - out["first_ts"]).dt.total_seconds() / 3600
    return out.reset_index().sort_values("n_edits", ascending=False)
