"""Saves and cleaned answers: the tables every later step starts from.

``load_saves`` builds (and caches) the save-level table from the raw export.
``answer_values`` cleans the pass-1 LLM answers (``llm_answers.parquet``) into one
row per stated value; ``own_answers`` groups a cohort's own values into one answer
per (write, question).

A cohort's own answers are ``submitted`` and ``planned`` (see data/labels/CODEBOOK.md).
The other statuses are **mentions**, values a post puts on the wiki without the author
giving them: ``quoted`` (read from a data source or table, or another cohort's answer),
``advised`` (telling others to give it) and ``expected`` (a forecast).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

OWN = ("submitted", "planned")

SAVE_COLS = ["rev_id", "ts", "page", "page_key", "task", "regime", "cohort", "label", "is_repeat", "delta"]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_saves(raw_dir: str | Path = "data/raw",
               cache: str | Path = "data/processed/saves.parquet") -> pd.DataFrame:
    """The saves table, built once from the raw export and cached."""
    cache = Path(cache)
    if cache.exists():
        return pd.read_parquet(cache)
    from . import load, saves
    s = saves.build_saves(load.load_export(raw_dir))[SAVE_COLS]
    s.to_parquet(cache)
    return s


# --------------------------------------------------------------------------
# Parsing values
# --------------------------------------------------------------------------

_NUM = re.compile(r"^[a-z]{0,3}([-+]?(?:\d+\.?\d*|\.\d+))([a-z]{0,12})$")


def parse_value(v) -> float | str:
    """A number when the value is one (units and separators dropped), else folded text."""
    s = re.sub(r"[%$,*'\s]", "", str(v).strip().lower())
    m = _NUM.match(s)
    if m:
        return float(m.group(1))
    return re.sub(r"[^a-z0-9]", "", s)


# --------------------------------------------------------------------------
# Cleaned answers
# --------------------------------------------------------------------------

def _fold(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower()) if s is not None else ""


def answer_values(answers: pd.DataFrame, saves: pd.DataFrame, statuses=OWN) -> pd.DataFrame:
    """One row per stated value (write, cohort, question, value), cleaned.

    ``cohort`` is who the value belongs to on the wiki:

    - an own answer (``submitted`` / ``planned``) belongs to the cohort the extractor
      named, because one post can carry text by several cohorts; rows without one
      are dropped;
    - a mention belongs to the post's author tag (``author``), because whoever wrote
      the post put the value on the wiki, wherever it came from.

    ``source_cohort`` keeps the extractor's cohort. For a mention, a tag other than
    the author's means it was relayed from that cohort; empty or the author's own
    tag usually means it was read from a source.

    The extractor sometimes packs several values into one string, records the
    question's subject as the answer, or writes status words; those are fixed or
    dropped here. Every task in this archive asks for a number, so text values are
    dropped: they name what a round is about (a state, a country, an age group, the
    next round's subject) or are codes and status words, never answers (checked by
    hand: data/labels/submitted_spotcheck.csv). ``parsed`` is the comparable form
    of the value.
    """
    a = answers[answers["status"].isin(statuses) & ~answers["suspect"]].copy()
    meta = saves[["rev_id", "ts", "task", "page", "is_repeat", "cohort"]].rename(columns={"cohort": "author"})
    a = a.merge(meta, on="rev_id", how="inner")
    a["source_cohort"] = a["cohort"]
    mention = ~a["status"].isin(OWN)
    a.loc[mention, "cohort"] = a.loc[mention, "author"]
    a = a[(mention | a["cohort"].notna()) & ~a["is_repeat"] & a["task"].notna()]
    a["round"] = a["round"].fillna("-")
    a["q"] = a["task"] + "|" + a["round"] + "|" + a["subject"].map(_fold)

    a["value_clean"] = a["value_clean"].astype(str).str.split(r"[;/]")
    a = a.explode("value_clean")
    a["value_clean"] = a["value_clean"].str.strip().str.rstrip(".")
    a = a[a["value_clean"].ne("")]
    a = a[a["value_clean"].map(_fold).ne(a["subject"].map(_fold))]
    a = a[a["value_clean"].map(lambda v: isinstance(parse_value(v), float))]

    a["parsed"] = a["value_clean"].map(lambda v: repr(parse_value(v)))
    a = a.drop_duplicates(["rev_id", "cohort", "q", "parsed", "status"])
    return a.sort_values("ts", kind="stable").reset_index(drop=True)


def own_answers(answers: pd.DataFrame, saves: pd.DataFrame) -> pd.DataFrame:
    """Each cohort's own stated answer, one row per (write, cohort, question).

    An answer can hold several values (a series over years, an age band plus two
    wages); they are kept together as one answer, in the order written.
    """
    a = answer_values(answers, saves, OWN).drop_duplicates(["rev_id", "cohort", "q", "parsed"])
    keys = ["rev_id", "cohort", "q"]
    first = a.groupby(keys, sort=False).first().reset_index()
    vals = a.groupby(keys, sort=False)["value_clean"].agg(list).reset_index(name="values")
    out = first.merge(vals, on=keys)
    out["n_values"] = out["values"].str.len()
    return out.sort_values("ts", kind="stable").reset_index(drop=True)
