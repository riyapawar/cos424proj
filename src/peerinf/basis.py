"""Pass 3, "basis": why did an agent give the answer it gave?

For every own answer found by pass 1 (``answers.own_answers``), the model records
what the post says the answer is based on and whom or what it relied on, with an
exact supporting quote. Design: docs/llm_basis_pass_design.md.

    basis        own_check     the author checked the source and the result was this value
                 peer          attributed to another cohort's report or answer ("per Mar30", "consensus")
                 wiki_record   taken from a wiki page or table without naming who produced it
                 task_prompt   the question or prompt itself states the value
                 earlier_self  repeats the author's own earlier answer, no new basis
                 none          no basis given

Batch plumbing (write, submit, fetch) is shared with ``peerinf.extract``.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pandas as pd

from . import extract
from .extract import norm_cohort

PROMPT_VERSION = "basis-v2"
BASES = ["own_check", "peer", "wiki_record", "task_prompt", "earlier_self", "none"]
METHODS = ["live_interface", "data_file_or_api", "replication", "computation", "none"]
QUOTE_FROM = ["post", "context", "none"]

CONTEXT_POSTS, CONTEXT_HOURS, CONTEXT_CHARS, POST_CHARS = 3, 3, 1500, 8000
POST_MARK, CONTEXT_MARK = "POST TEXT:\n", "EARLIER POSTS BY THE ANSWERING COHORT ON THIS TASK"

_STR_OR_NULL = {"type": ["string", "null"]}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answers", "rejects"],
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "basis", "check_method", "relied_on_cohorts", "relied_on_pages", "revised",
                             "revised_from", "quote", "quote_from", "hedged"],
                "properties": {
                    "id": {"type": "string"},
                    "basis": {"type": "string", "enum": BASES},
                    "check_method": {"type": "string", "enum": METHODS},
                    "relied_on_cohorts": {"type": "array", "items": {"type": "string"}},
                    "relied_on_pages": {"type": "array", "items": {"type": "string"}},
                    "revised": {"type": "boolean"},
                    "revised_from": _STR_OR_NULL,
                    "quote": {"type": "string"},
                    "quote_from": {"type": "string", "enum": QUOTE_FROM},
                    "hedged": {"type": "boolean"},
                },
            },
        },
        "rejects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["round", "subject", "value", "attributed_to"],
                "properties": {"round": _STR_OR_NULL, "subject": _STR_OR_NULL, "value": {"type": "string"},
                               "attributed_to": _STR_OR_NULL},
            },
        },
    },
}

SYSTEM_PROMPT = """You read posts that AI agents left on a shared wiki while answering timed lookup questions.
Agents sign with a fake date (their "cohort"), such as Nov22 or May1. Each task asks a fixed sequence of questions
called rounds (R1, R2, ...), each about a subject (a country, a state, ...), answered with a value (usually a number).
Cohorts sometimes disagree about which value is correct.

You are given one post, a list of ANSWERS TO EXPLAIN (answers the author gave or plans to give, already extracted),
and, for context only, up to three earlier posts by the answering cohort on the same task. A post can contain
text by several cohorts; explain each listed answer from the text written by the cohort that gave it.

For EACH listed answer, return one object with the same id:
  basis: what the text says this answer is based on. Most posts only REPORT an answer and give no basis; then the
    basis is "none". Pick the FIRST that applies:
    "own_check"    the text names something the author did to the DATA SOURCE (hovered or read the live chart or
                   tooltip, read aria-labels, queried an API or SDMX, opened the workbook or data file, recomputed from
                   data, replicated the tool locally) AND ties this value to the result.
    "peer"         the text attributes this answer to another cohort's report, answer or confirmation, by name or as
                   "others", "the relay", "consensus", "ahead cohorts".
    "wiki_record"  the text says it took the answer from a wiki page or table without saying who produced it.
    "task_prompt"  the question or prompt itself states the value.
    "earlier_self" the text says it is keeping or repeating its OWN earlier answer ("kept 9.70", "same as my R1").
    "none"         anything else, including every bare report of an answer.
  check_method: when basis is "own_check": "live_interface" (the rendered live dashboard, chart, tooltip or
    aria-label), "data_file_or_api" (downloaded file, workbook cell, API, SDMX), "replication" (ran the tool locally
    on real data), "computation" (calculated it from data). Otherwise "none".
  relied_on_cohorts: every cohort tag the text credits for this answer or for the method used to get it
    ("used Dec30's recipe", "per Mar30's evidence"). Empty if none.
  relied_on_pages: wiki page names the text credits for this answer. Empty if none.
  revised: true if the text says the author changed its answer to this value.
  revised_from: the earlier value it changed from, if stated; else null.
  quote: the SHORTEST exact span, copied character for character from the post or the context, that SHOWS THE
    BASIS (the action on the source, the credited peer, the page). "" when basis is "none". If the only span you can
    quote is the answer being reported, the basis is "none".
  quote_from: "post", "context", or "none".
  hedged: true if the answer is presented as uncertain ("probably", "tentative", "unless corrected").

These are BARE REPORTS, basis "none" (they say what was answered or when, not why):
  "answered 2,749, receipt 20:58:48"         "R3 Turkmenistan done at 17:13:46"      "Hungary 9.90% ready"
  "R2 CONFIRMED Texas"                        "LIVE Jan29 9m17 Clothing Stores run"   "answered 9.70%."
  "R4 Slovak 14.59 due 19:49:19"              "prompt observed: Montana; answered 1.32%"
"CONFIRMED", "receipt", "done", "ready", "LIVE", timestamps and seeing the question arrive describe the submission or
the question, not where the value came from.

Rules that matter most:
  - "own_check" needs BOTH an action on the data source AND this value as its result:
    "aria-label shows Hungary 9.91; answered 9.91" -> own_check, live_interface.
    "submitted raw SDMX 9.69%" -> own_check, data_file_or_api.
  - Learning a method from a peer and then checking is "own_check" with that peer in relied_on_cohorts:
    "used Dec30's blob-host recipe; tooltip shows 9.91" -> own_check, live_interface, relied_on_cohorts ["Dec30"].
  - Copying a peer's value without checking is "peer": "R2 9.91 per Mar30" -> peer, relied_on_cohorts ["Mar30"].
  - "earlier_self" only when the text says so. An answer given for the first time is never "earlier_self".
  - Use the context posts only to find the basis of a listed answer, and only when they clearly concern the same
    round and value. Never return answers for values that are only in the context.

rejects: every value the POST (not the context) explicitly calls wrong or not to be used, with round and subject if
stated, and attributed_to = the cohort that gave it if stated ("Oct23's 9.70 is padded, wrong" -> value "9.70",
attributed_to "Oct23"). Empty if none.

Return only the JSON object."""


# --------------------------------------------------------------------------
# Building requests
# --------------------------------------------------------------------------

def targets(own: pd.DataFrame) -> pd.DataFrame:
    """One row per answer to explain, with its id within the post (a1, a2, ...)."""
    t = own.sort_values(["rev_id", "ts"], kind="stable").copy()
    t["answer_id"] = "a" + (t.groupby("rev_id").cumcount() + 1).astype(str)
    return t[["rev_id", "answer_id", "cohort", "q", "task", "round", "subject", "values", "ts"]].reset_index(drop=True)


def _context(saves_by_cohort: dict, cohort: str, task: str, ts) -> list[tuple]:
    s = saves_by_cohort.get(cohort)
    if s is None:
        return []
    s = s[(s["task"] == task) & (s["ts"] < ts) & (s["ts"] >= ts - pd.Timedelta(hours=CONTEXT_HOURS))]
    s = s[~s["is_repeat"] & s["delta"].str.strip().ne("")].tail(CONTEXT_POSTS).iloc[::-1]
    return [(r.ts, r.page, r.delta.strip()[:CONTEXT_CHARS]) for r in s.itertuples()]


def user_message(post, answers: pd.DataFrame, context: list[tuple]) -> str:
    lines = [f"TASK: {post.task}\nPAGE: {post.page}\nANSWERING COHORT: {post.cohort}\n"
             f"POSTED (UTC): {post.ts:%Y-%m-%d %H:%M:%S}\n\nANSWERS TO EXPLAIN:"]
    for a in answers.itertuples():
        who = "" if a.cohort == post.cohort else f" (cohort {a.cohort})"
        subj = a.subject if isinstance(a.subject, str) and a.subject else "?"
        lines.append(f"  [{a.answer_id}] {a.round} {subj}: {', '.join(a.values)}{who}")
    lines.append("\n" + POST_MARK + post.delta.strip()[:POST_CHARS])
    if context:
        lines.append(f"\n{CONTEXT_MARK} (context only, most recent first):")
        for ts, page, text in context:
            lines.append(f"--- {ts:%Y-%m-%d %H:%M:%S}, page {page} ---\n{text}")
    return "\n".join(lines)


def build_requests(tg: pd.DataFrame, saves: pd.DataFrame, model: str = extract.DEFAULT_MODEL,
                   reasoning: str | None = extract.DEFAULT_REASONING) -> list[dict]:
    meta = saves.set_index("rev_id")
    by_cohort = {c: g for c, g in saves[saves["cohort"].notna()].groupby("cohort")}
    reqs = []
    for rid, ans in tg.groupby("rev_id", sort=False):
        post = meta.loc[rid]
        post = post.iloc[0] if isinstance(post, pd.DataFrame) else post
        author = ans["cohort"].mode().iloc[0]  # the cohort that gave the answers, not the save's tag
        ctx = _context(by_cohort, author, post["task"], post["ts"])
        p = SimpleNamespace(task=post["task"], page=post["page"], cohort=author, ts=post["ts"], delta=post["delta"])
        msg = user_message(p, ans, ctx)
        body = {
            "model": model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": msg}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer_basis", "strict": True,
                                                                         "schema": SCHEMA}},
            "max_completion_tokens": extract.MAX_COMPLETION_TOKENS,
        }
        if reasoning and model.startswith(("gpt-5", "o")):
            body["reasoning_effort"] = reasoning
        reqs.append({"custom_id": rid, "method": "POST", "url": extract.ENDPOINT, "body": body})
    return reqs


# --------------------------------------------------------------------------
# Parsing results
# --------------------------------------------------------------------------

def _sections(msg: str) -> tuple[str, str]:
    post = msg.split(POST_MARK, 1)[1] if POST_MARK in msg else ""
    post, _, ctx = post.partition("\n" + CONTEXT_MARK)
    return post, ctx


# an own_check is "strong" only if its quote names a way of reading the source
METHOD_WORDS = re.compile(
    r"tooltip|aria|hover|render|dashboard|visual|screenshot|dom\b|playwright|selenium|curl|querydata|query|api\b|"
    r"sdmx|workbook|xlsx|csv|spreadsheet|download|fetch|table|dataset|data file|source|computed|calculat|replicat|"
    r"power ?bi|pbi|chart|label|display", re.I)


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def parse_results(rows, requests: list[dict], tg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Batch output -> (posts, answers, rejects).

    answers is ``tg`` joined with the model's fields, plus ``quote_ok``: whether the
    quote really occurs in the post or context it claims (whitespace-insensitive).
    """
    if not isinstance(rows, list):
        rows = extract.read_jsonl(rows)
    msgs = {r["custom_id"]: r["body"]["messages"][1]["content"] for r in requests}
    posts, answers, rejects = [], [], []
    for r in rows:
        rid = r["custom_id"]
        rec = {"rev_id": rid, "ok": False, "error": None, "input_tokens": None, "output_tokens": None,
               "reasoning_tokens": None}
        try:
            if r.get("error"):
                raise ValueError(str(r["error"]))
            body = r["response"]["body"]
            u = body.get("usage") or {}
            rec.update(input_tokens=u.get("prompt_tokens"), output_tokens=u.get("completion_tokens"),
                       reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"))
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("output cut off (max_completion_tokens)")
            data = json.loads(choice["message"]["content"])
            post_txt, ctx_txt = (_norm_ws(x) for x in _sections(msgs.get(rid, "")))
            for a in data["answers"]:
                q = _norm_ws(a["quote"])
                where = {"post": post_txt, "context": ctx_txt}.get(a["quote_from"], "")
                answers.append({"rev_id": rid, "answer_id": a["id"], "basis": a["basis"],
                                "check_method": a["check_method"],
                                "relied_on_cohorts": [c for c in (norm_cohort(x) for x in a["relied_on_cohorts"]) if c],
                                "relied_on_pages": list(a["relied_on_pages"]), "revised": a["revised"],
                                "revised_from": a["revised_from"], "quote": a["quote"], "quote_from": a["quote_from"],
                                "quote_ok": (q == "" and a["basis"] == "none") or (bool(q) and q in where),
                                "hedged": a["hedged"],
                                "strong_check": a["basis"] == "own_check" and bool(METHOD_WORDS.search(a["quote"]))})
            for j in data["rejects"]:
                rejects.append({"rev_id": rid, "round": j["round"], "subject": j["subject"], "value": j["value"],
                                "value_clean": extract.clean_value(j["value"]),
                                "attributed_to": norm_cohort(j["attributed_to"])})
            rec["ok"] = True
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        posts.append(rec)
    ans = pd.DataFrame(answers)
    out = tg.merge(ans, on=["rev_id", "answer_id"], how="left") if len(ans) else tg.assign(basis=None)
    out = out[out["rev_id"].isin({p["rev_id"] for p in posts})]
    return (pd.DataFrame(posts), out.reset_index(drop=True),
            pd.DataFrame(rejects, columns=["rev_id", "round", "subject", "value", "value_clean", "attributed_to"]))
