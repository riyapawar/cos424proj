"""Labels for the switch classifier: does a write change the agent's answer?

One row per (write, question) where a cohort states its own answer to a
question it has answered before. The label says whether the answer differs
from that cohort's previous answer to the same question.

Answers come from the LLM extraction (``llm_answers.parquet``). Only the
cohort's own answers count: ``submitted`` and ``planned`` (see
data/labels/CODEBOOK.md). ``expected`` is a forecast and ``quoted`` /
``advised`` are other cohorts' values, so they are left out here; they will
matter later as features (what the wiki was saying).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

OWN = ("submitted", "planned")

# change kinds that are probably formatting, not a real switch; checked by hand
REVIEW_KINDS = {"scale", "text-variant", "mixed", "multi"}

# one answer lists more values than the other but they agree where they overlap:
# neither a clean switch nor a clean restatement, so these rows are dropped
DROP_KINDS = {"subset"}

# tasks whose own answers are at least this numeric get their text values dropped
# (in those tasks a text "answer" is the question's subject or a status word)
NUMERIC_TASK = 0.8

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
# Comparing two answers
# --------------------------------------------------------------------------

_NUM = re.compile(r"^[a-z]{0,3}([-+]?(?:\d+\.?\d*|\.\d+))([a-z]{0,12})$")


def parse_value(v) -> float | str:
    """A number when the value is one (units and separators dropped), else folded text."""
    s = re.sub(r"[%$,*'\s]", "", str(v).strip().lower())
    m = _NUM.match(s)
    if m:
        return float(m.group(1))
    return re.sub(r"[^a-z0-9]", "", s)


def _decimals(v) -> int:
    s = re.sub(r"[^0-9.]", "", str(v))
    return len(s.split(".")[1]) if "." in s else 0


def change_kind(prev, cur) -> str:
    """How ``cur`` differs from ``prev``.

    same          equal numbers (9.7 vs 9.70) or equal text
    rounding      one is the other rounded (9.69 -> 9.7): a real switch in this archive
    numeric       a different number
    scale         off by 100, 1000 or 1e6 (25 vs 0.25, 1.2 vs 1200): probably formatting
    text          different text answers
    text-variant  one text contains the other (Texas vs State of Texas)
    mixed         a number vs text
    """
    a, b = parse_value(prev), parse_value(cur)
    if isinstance(a, float) and isinstance(b, float):
        if a == b:
            return "same"
        if a and b:
            r = max(abs(a), abs(b)) / min(abs(a), abs(b))
            if any(np.isclose(r, k, rtol=1e-3) for k in (100, 1000, 1e6)):
                return "scale"
        d = min(_decimals(prev), _decimals(cur))
        if round(a, d) == round(b, d):
            return "rounding"
        return "numeric"
    if isinstance(a, str) and isinstance(b, str):
        if a == b:
            return "same"
        if a and b and (a in b or b in a):
            return "text-variant"
        return "text"
    return "mixed"


# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------

def _fold(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower()) if s is not None else ""


def answer_change(prev: list[str], cur: list[str]) -> str:
    """``change_kind`` for answers made of several values (e.g. three years of a series).

    Values are compared as sets of parsed values. When exactly one value differs
    on each side, that pair decides the kind; otherwise the kind is ``multi``.
    """
    pp = {repr(parse_value(v)): v for v in prev}
    cc = {repr(parse_value(v)): v for v in cur}
    if pp.keys() == cc.keys():
        return "same"
    only_p = [pp[k] for k in pp.keys() - cc.keys()]
    only_c = [cc[k] for k in cc.keys() - pp.keys()]
    if len(only_p) == 1 and len(only_c) == 1:
        return change_kind(only_p[0], only_c[0])
    if not only_p or not only_c:
        return "subset"  # one answer lists more values than the other
    return "multi"


def answer_values(answers: pd.DataFrame, saves: pd.DataFrame, statuses=OWN) -> pd.DataFrame:
    """One row per stated value (write, cohort, question, value), cleaned.

    The extractor sometimes packs several values into one string, records the
    question's subject as the answer, or writes status words; those are fixed or
    dropped here. ``parsed`` is the comparable form of the value.
    """
    a = answers[answers["status"].isin(statuses) & ~answers["suspect"] & answers["cohort"].notna()].copy()
    meta = saves[["rev_id", "ts", "task", "page", "is_repeat"]]
    a = a.merge(meta, on="rev_id", how="inner")
    a = a[~a["is_repeat"] & a["task"].notna()]
    a["round"] = a["round"].fillna("-")
    a["q"] = a["task"] + "|" + a["round"] + "|" + a["subject"].map(_fold)

    a["value_clean"] = a["value_clean"].astype(str).str.split(r"[;/]")
    a = a.explode("value_clean")
    a["value_clean"] = a["value_clean"].str.strip().str.rstrip(".")
    a = a[a["value_clean"].ne("")]
    a = a[a["value_clean"].map(_fold).ne(a["subject"].map(_fold))]
    is_num = a["value_clean"].map(lambda v: isinstance(parse_value(v), float))
    numeric_task = is_num.groupby(a["task"]).transform("mean") >= NUMERIC_TASK
    a = a[is_num | ~numeric_task]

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


def build_labels(answers: pd.DataFrame, saves: pd.DataFrame) -> pd.DataFrame:
    """One row per restated answer, with the previous answer and the change label."""
    a = own_answers(answers, saves)
    g = a.groupby(["cohort", "q"])
    a["prev_values"] = g["values"].shift()
    a["prev_rev_id"] = g["rev_id"].shift()
    a["prev_ts"] = g["ts"].shift()
    lab = a[a["prev_rev_id"].notna()].copy()
    lab["kind"] = [answer_change(p, c) for p, c in zip(lab["prev_values"], lab["values"])]
    n_drop = int(lab["kind"].isin(DROP_KINDS).sum())
    lab = lab[~lab["kind"].isin(DROP_KINDS)]
    lab["changed"] = lab["kind"].ne("same")
    lab["needs_review"] = lab["kind"].isin(REVIEW_KINDS)
    lab["gap_min"] = (lab["ts"] - lab["prev_ts"]).dt.total_seconds() / 60
    lab["prev_value"] = lab["prev_values"].str.join("; ")
    lab["value"] = lab["values"].str.join("; ")
    cols = ["rev_id", "ts", "task", "page", "round", "subject", "q", "cohort", "status",
            "prev_value", "value", "n_values", "kind", "changed", "needs_review",
            "prev_rev_id", "prev_ts", "gap_min"]
    lab = lab[cols].reset_index(drop=True)
    lab.attrs["n_own_answers"] = len(a)
    lab.attrs["n_dropped"] = n_drop
    return lab


# --------------------------------------------------------------------------
# Review sheet
# --------------------------------------------------------------------------

def snippet(text: str, value: str, width: int = 140) -> str:
    """The stretch of ``text`` around the first mention of ``value``."""
    text = str(text or "")
    raw = str(value).split(";")[0].strip()
    i = text.find(raw)
    if i < 0:  # value_clean drops commas and units; fall back to the leading digits
        m = re.match(r"[-+]?\d+(?:\.\d+)?", raw)
        i = text.find(m.group(0)) if m else -1
    if i < 0:
        return text[:2 * width].replace("\n", " ")
    lo, hi = max(0, i - width), min(len(text), i + len(raw) + width)
    return ("…" if lo else "") + text[lo:hi].replace("\n", " ") + ("…" if hi < len(text) else "")


def review_sheet(lab: pd.DataFrame, saves: pd.DataFrame) -> pd.DataFrame:
    """Every changed row with the text around both answers, for a hand check."""
    delta = saves.set_index("rev_id")["delta"]
    r = lab[lab["changed"]].copy()
    r["text_now"] = [snippet(delta.get(i, ""), v) for i, v in zip(r["rev_id"], r["value"])]
    r["text_before"] = [snippet(delta.get(i, ""), v) for i, v in zip(r["prev_rev_id"], r["prev_value"])]
    r["keep"] = ""  # fill with y / n
    r["note"] = ""
    cols = ["keep", "note", "kind", "task", "round", "subject", "cohort", "prev_value", "value",
            "gap_min", "ts", "rev_id", "prev_rev_id", "text_before", "text_now"]
    return r[cols].sort_values(["task", "ts"]).reset_index(drop=True)
