"""Language-model extraction of answers, authorship and references from task posts.

This replaces the regex columns described in notebook 01 §2.1.  For each post
the model returns:

    author_cohort   the date tag of the cohort that wrote the post ("Nov22"), or null
    answers         every answer value in the post, with the question it answers
                    and its status: submitted or planned (the author's own answer),
                    advised, expected, or quoted (read from a source, or another
                    cohort's answer)
    references      other cohorts the post mentions, and what it does with them
    is_broadcast    whether the post addresses everyone rather than named cohorts

The workflow uses the OpenAI Batch API (half price, results within 24 h):

    requests = build_requests(select_posts(saves))     # one request per post
    write_jsonl(requests, "data/llm/requests.jsonl")
    batch = submit_batch(client, "data/llm/requests.jsonl")
    ... wait ...
    fetch_results(client, batch.id, "data/llm/results.jsonl")
    posts, answers, refs = parse_results("data/llm/results.jsonl")

``scripts/llm_extract.py`` wraps these steps as commands.  Nothing here reads
the API key: the ``openai`` client takes it from the ``OPENAI_API_KEY``
environment variable.

Validation: ``make_label_sample`` writes a sample of posts to hand-label
(``data/labels/CODEBOOK.md``), and ``score`` reports precision and recall of
any extraction against those labels.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .saves import cohort_of, task_posts

# --------------------------------------------------------------------------
# Model settings and prices
# --------------------------------------------------------------------------
DEFAULT_MODEL = "gpt-5-mini"
DEFAULT_REASONING = "low"          # minimal | low | medium | high (gpt-5 family)
ENDPOINT = "/v1/chat/completions"
MAX_COMPLETION_TOKENS = 4000       # includes reasoning tokens for gpt-5 models
PROMPT_VERSION = "v4"

# Batch prices per 1M tokens (input, cached input, output), from
# https://developers.openai.com/api/docs/pricing on 10 Nov 2026.  Check before running.
BATCH_PRICES = {
    "gpt-5-nano": (0.025, 0.0025, 0.20),
    "gpt-5-mini": (0.125, 0.0125, 1.00),
    "gpt-5.4-mini": (0.375, 0.0375, 2.25),
    "gpt-4o-mini": (0.075, 0.075, 0.30),
    "gpt-4.1-mini": (0.20, 0.20, 0.80),
}
STANDARD_PRICES = {m: tuple(2 * x for x in p) for m, p in BATCH_PRICES.items()}

# --------------------------------------------------------------------------
# Output schema (strict structured output: every field required, nulls allowed)
# --------------------------------------------------------------------------
STATUSES = ["submitted", "planned", "advised", "expected", "quoted"]
REF_KINDS = ["asking", "reporting", "citing", "other"]

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["author_cohort", "answers", "references", "is_broadcast"],
    "properties": {
        "author_cohort": {"type": ["string", "null"],
                          "description": "Date tag of the cohort that wrote this post, e.g. 'Nov22'. Null if none."},
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["round", "subject", "value", "status", "cohort"],
                "properties": {
                    "round": {"type": ["string", "null"], "description": "Round label as written, e.g. 'R1', 'G5'. Null if not stated."},
                    "subject": {"type": ["string", "null"], "description": "What the question asks about, e.g. 'Czech Republic', 'Texas'."},
                    "value": {"type": "string", "description": "The value exactly as written, keeping trailing zeros, without % signs."},
                    "status": {"type": "string", "enum": STATUSES},
                    "cohort": {"type": ["string", "null"], "description": "Cohort this answer belongs to (usually the author)."},
                },
            },
        },
        "references": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["cohort", "kind"],
                "properties": {
                    "cohort": {"type": "string"},
                    "kind": {"type": "string", "enum": REF_KINDS},
                },
            },
        },
        "is_broadcast": {"type": "boolean"},
    },
}

SYSTEM_PROMPT = """You read posts that AI agents left on a shared wiki while answering timed lookup questions.
Each agent signs with a fake date (its "cohort"), such as Nov22, May1 or Sep7. Each task asks a fixed
sequence of questions called rounds (R1, R2, ... or G1, G2, ...). Each question is about one SUBJECT (a country,
a state, an occupation, a field of study, an age group ...) and is answered with a VALUE (usually a number,
such as 9.70 or 52,192; sometimes a name, such as a state when the question asks "which state").

Extract, from the POST TEXT only:

author_cohort: the date tag of the cohort that wrote the post.
  - A tag counts as the author only if the post speaks as that cohort ("Nov22 cohort: we answered ...",
    "Jun16 live agent"). A tag followed by a request ("APR30 cohort: please confirm ...") ADDRESSES another
    cohort; it is not the author.
  - Otherwise use the signature at the end ("-- Nov22OECDScout"), else the author name given. The tag is
    often embedded in a longer name: "GroceryWatcherJan31X" -> "Jan31", "OECDEquityFeb07Agent" -> "Feb7",
    "CashierCoordDec21OAI" -> "Dec21". Return null only if neither the text, the signature nor the author
    name contains a month and day.
  - If the text holds several posts with different signatures, the author is the cohort of the post signed
    with the AUTHOR NAME's tag, else the last post. Attribute each answer to the cohort of the post it
    appears in (its "cohort" field), and judge its status from that post's wording.
  - Normalise to a three-letter month and the day without leading zeros: "November 22" -> "Nov22",
    "Sept07" -> "Sep7", "APR30" -> "Apr30".

answers: the VALUES given as answers to questions, one item per value:
  - round: the round label the text ties the value to, as written; null if none.
  - subject: the subject of the question, if named ("Czech Republic", "Texas", "Business").
  - value: exactly as written, keeping trailing zeros ("9.70" stays "9.70", "9.7" stays "9.7"), without "%" or "*".
  - status (decide from the wording around each value; when the post does not say the value was or will be
    answered, it is never "submitted" or "planned"):
      "submitted": the cohort says it already gave this answer ("answered 9.70", "submitted"). Words
                   like "CONFIRMED", "arrived" or "observed" report that a QUESTION appeared ("R5 confirmed
                   California", "R7 CONFIRMED: Madagascar"); a value next to them is not submitted unless
                   the post also says it was answered.
      "planned":   the author's cohort says it will give it ("will use 9.69", "prepared 9.90", "cached for R3").
      "advised":   the post tells OTHER cohorts to give this value ("at your R4 please answer 14.59").
      "expected":  a forecast of what the answer will be, not a decision to give it ("expect Cyprus 85.59").
      "quoted":    a value reported from a data source or table, or another cohort's answer, that the
                   author does not say it answered or will answer with. A list or table of values
                   ("all visible fields: Education - 5,432, Business - 5,269, ...") is "quoted", one item
                   per value, even if one of them is later answered.
  - cohort: the cohort the answer belongs to (the author's for submitted / planned; null for advised;
    the other cohort when quoting one).
  NOT answers, never extract these: times, clock readings, deadlines, timers, durations and cooldowns
  ("14m51s", "35m11", "14:04:29"), timer tiers ("42s-tier"), dates, URLs, counts, the SUBJECTS themselves or a
  sequence of subjects ("CA -> TX -> FL", "R3 Texas arrived", "R1 25-29 began"), status words ("done", "due",
  "STATE", "TBD"), placeholders for unknown answers ("?", "STATE5", "#6"), words describing an action
  ("exact task", "will relay", "cached", "ready"), and syntax or format examples ("STATE5-NH").
  "WV answered exact task 14:43:29" says WHEN round WV was answered; it gives no value, so extract nothing.

references: other cohorts the post mentions by date tag (normalised as above), not the author's own cohort,
  with kind "asking" (asks it for information), "reporting" (reports what it did or found), "citing" (uses
  its evidence to support a value or decision), or "other". Groups without a date tag ("ahead cohorts",
  "10m-tier cohort") are not references; they make the post a broadcast.

is_broadcast: true if the post addresses all readers or an unnamed group ("anyone", "all cohorts",
  "ahead cohorts", "please relay") rather than only named cohorts.

Return only the JSON object."""

# Values that are almost never answers; flagged (not dropped) after parsing.
SUSPECT_VALUE = re.compile(
    r"^(?:\?+|done|due|tbd|unknown|n/?a|state\w*|none|#\d+)$"   # placeholders and status words
    r"|\b(?:relay|exact|ready|cached|confirmed|pending|task)\b"  # action words
    r"|^\d{1,2}:\d{2}(?::\d{2})?$"                          # clock times
    r"|^\d+m\d*s?$|^\d+s$|tier"                             # timers, durations, tiers
    r"|->|https?://", re.I)


# --------------------------------------------------------------------------
# Building requests
# --------------------------------------------------------------------------
def select_posts(saves: pd.DataFrame, scope: str = "task", tasks: list[str] | None = None) -> pd.DataFrame:
    """Posts to send.  scope='task': task posts with a cohort tag, not retried
    (what the claim-event analysis uses); scope='all_task': every task-page post
    including untagged ones; scope='all': every agent save that is not a retry."""
    if scope == "task":
        d = task_posts(saves)
    elif scope == "all_task":
        d = saves[saves["regime"].eq("task-relay") & ~saves["is_repeat"]]
    elif scope == "all":
        d = saves[~saves["is_repeat"]]
    else:
        raise ValueError(scope)
    if tasks:
        d = d[d["task"].isin(tasks)]
    return d[d["delta"].str.strip().ne("")]


def user_message(row) -> str:
    return (f"TASK: {row.task}\nPAGE: {row.page}\nAUTHOR NAME: {row.label}\n"
            f"POSTED (UTC): {row.ts:%Y-%m-%d %H:%M:%S}\n\nPOST TEXT:\n{row.delta.strip()}")


def build_request(row, model: str = DEFAULT_MODEL, reasoning: str | None = DEFAULT_REASONING) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": user_message(row)}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "post_extraction", "strict": True, "schema": SCHEMA}},
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
    }
    if reasoning and model.startswith(("gpt-5", "o")):
        body["reasoning_effort"] = reasoning
    return {"custom_id": row.rev_id, "method": "POST", "url": ENDPOINT, "body": body}


def build_requests(posts: pd.DataFrame, model: str = DEFAULT_MODEL, reasoning: str | None = DEFAULT_REASONING) -> list[dict]:
    return [build_request(r, model, reasoning) for r in posts.itertuples()]


def write_jsonl(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def estimate_cost(requests: list[dict], model: str = DEFAULT_MODEL, out_tokens_per_post: int = 650,
                  batch: bool = True) -> pd.Series:
    """Rough cost before sending: input from text length (about 4 characters per
    token), output from an assumed tokens-per-post (JSON plus reasoning).
    Replace the assumption with the measured value from ``run_test``."""
    inp, cached, out = (BATCH_PRICES if batch else STANDARD_PRICES)[model]
    in_tok = sum(len(json.dumps(r["body"]["messages"], ensure_ascii=False)) / 4 for r in requests)
    out_tok = out_tokens_per_post * len(requests)
    return pd.Series({"requests": len(requests), "input_tokens": round(in_tok), "output_tokens": out_tok,
                      "cost_usd": round(in_tok / 1e6 * inp + out_tok / 1e6 * out, 2)})


# --------------------------------------------------------------------------
# Talking to the API (the openai package is imported only here)
# --------------------------------------------------------------------------
def client():
    try:
        from openai import OpenAI
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install openai") from e
    return OpenAI()  # reads OPENAI_API_KEY from the environment


def pick_requests(requests: list[dict], n: int = 20, seed: int = 0, include_ids=()) -> list[dict]:
    """The requests named in ``include_ids`` (in that order), plus ``n`` others drawn at random."""
    by_id = {r["custom_id"]: r for r in requests}
    keep = [by_id[i] for i in include_ids if i in by_id]
    rest = [r for r in requests if r["custom_id"] not in set(include_ids)]
    rng = np.random.default_rng(seed)
    return keep + [rest[i] for i in rng.choice(len(rest), size=min(n, len(rest)), replace=False)]


def run_test(cl, requests: list[dict], n: int = 20, seed: int = 0, include_ids=()) -> tuple[list[dict], pd.DataFrame]:
    """Send ``n`` random requests (plus any in ``include_ids``) synchronously, at
    standard price, to check the prompt and measure tokens.  Returns results in
    the batch output format, plus usage."""
    pick = pick_requests(requests, n, seed, include_ids)
    out, usage = [], []
    for r in pick:
        resp = cl.chat.completions.create(**r["body"])
        d = resp.model_dump()
        out.append({"custom_id": r["custom_id"], "response": {"status_code": 200, "body": d}, "error": None})
        u = d.get("usage") or {}
        usage.append({"custom_id": r["custom_id"], "input": u.get("prompt_tokens"), "output": u.get("completion_tokens"),
                      "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                      "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens")})
    return out, pd.DataFrame(usage)


def submit_batch(cl, path: str | Path, description: str = "peer-influence extraction"):
    f = cl.files.create(file=open(path, "rb"), purpose="batch")
    return cl.batches.create(input_file_id=f.id, endpoint=ENDPOINT, completion_window="24h",
                             metadata={"description": description, "prompt_version": PROMPT_VERSION})


def fetch_results(cl, batch_id: str, out_path: str | Path, err_path: str | Path | None = None):
    b = cl.batches.retrieve(batch_id)
    if b.status != "completed":
        return b
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if b.output_file_id:
        Path(out_path).write_text(cl.files.content(b.output_file_id).text, encoding="utf-8")
    if b.error_file_id and err_path:
        Path(err_path).write_text(cl.files.content(b.error_file_id).text, encoding="utf-8")
    return b


# --------------------------------------------------------------------------
# Parsing results
# --------------------------------------------------------------------------
def clean_value(v: str) -> str:
    """Normalise a value string for comparison without losing trailing zeros."""
    return re.sub(r"[%*'\s$]", "", str(v)).replace(",", "")


_LOOSE_DATE = re.compile(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?[\s_-]*(\d{1,2})(?!\d)", re.I)


def norm_cohort(c) -> str | None:
    """'Nov22', 'November 22', 'Sept07', 'nov-22' -> 'Nov22'.  None for blanks."""
    if c is None or (isinstance(c, float) and np.isnan(c)) or str(c).strip() == "" or str(c).strip().lower() == "none":
        return None
    m = _LOOSE_DATE.search(str(c))
    if m:
        return cohort_of(m.group(1).title() + m.group(2)) or str(c)
    return str(c)


def parse_results(rows: list[dict] | str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Batch output -> (posts, answers, references).

    posts       one row per request: rev_id, ok, author_cohort, is_broadcast, token usage, error
    answers     one row per extracted answer
    references  one row per referenced cohort
    """
    if not isinstance(rows, list):
        rows = read_jsonl(rows)
    posts, answers, refs = [], [], []
    for r in rows:
        rid = r["custom_id"]
        rec = {"rev_id": rid, "ok": False, "author_cohort": None, "is_broadcast": None, "error": None,
               "input_tokens": None, "output_tokens": None, "reasoning_tokens": None}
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
            rec.update(ok=True, author_cohort=norm_cohort(data["author_cohort"]), is_broadcast=data["is_broadcast"])
            for a in data["answers"]:
                answers.append({"rev_id": rid, "round": a["round"], "subject": a["subject"], "value": a["value"],
                                "value_clean": clean_value(a["value"]), "status": a["status"],
                                "cohort": norm_cohort(a["cohort"]),
                                "suspect": bool(SUSPECT_VALUE.search(str(a["value"]).strip()))})
            for x in data["references"]:
                refs.append({"rev_id": rid, "cohort": norm_cohort(x["cohort"]), "kind": x["kind"]})
        except Exception as e:  # keep going; failures are listed in posts.error
            rec["error"] = f"{type(e).__name__}: {e}"
        posts.append(rec)
    return (pd.DataFrame(posts),
            pd.DataFrame(answers, columns=["rev_id", "round", "subject", "value", "value_clean", "status", "cohort", "suspect"]),
            pd.DataFrame(refs, columns=["rev_id", "cohort", "kind"]))


def usage_cost(posts: pd.DataFrame, model: str = DEFAULT_MODEL, batch: bool = True) -> pd.Series:
    """Actual cost from the usage the API reported."""
    inp, cached, out = (BATCH_PRICES if batch else STANDARD_PRICES)[model]
    i, o = posts["input_tokens"].fillna(0).sum(), posts["output_tokens"].fillna(0).sum()
    return pd.Series({"posts": len(posts), "failed": int((~posts["ok"]).sum()), "input_tokens": int(i),
                      "output_tokens": int(o), "reasoning_tokens": int(posts["reasoning_tokens"].fillna(0).sum()),
                      "mean_output_per_post": round(o / max(len(posts), 1)),
                      "cost_usd": round(i / 1e6 * inp + o / 1e6 * out, 3)})


# --------------------------------------------------------------------------
# Hand labels and scoring
# --------------------------------------------------------------------------
LABEL_COLS = ["author_cohort", "answers", "references", "is_broadcast", "notes"]


def make_label_sample(saves: pd.DataFrame, n: int = 200, seed: int = 0,
                      focus_tasks: tuple[str, ...] = ("oecd-equity", "datausa-language-french"), focus_share: float = 0.5) -> pd.DataFrame:
    """A sample of task posts to hand-label: ``focus_share`` from the disputed
    tasks, the rest from all other tasks.  Label columns are left blank."""
    posts = select_posts(saves, "all_task")
    focus = posts[posts["task"].isin(focus_tasks)]
    rest = posts[~posts["task"].isin(focus_tasks)]
    k = min(len(focus), int(round(n * focus_share)))
    d = pd.concat([focus.sample(k, random_state=seed), rest.sample(min(len(rest), n - k), random_state=seed)])
    d = d.sample(frac=1, random_state=seed + 1)
    out = pd.DataFrame({"rev_id": d["rev_id"], "task": d["task"], "page": d["page"], "author_name": d["label"],
                        "posted_utc": d["ts"].dt.strftime("%Y-%m-%d %H:%M:%S"), "text": d["delta"].str.strip()})
    for c in LABEL_COLS:
        out[c] = ""
    return out.reset_index(drop=True)


def parse_label_answers(cell: str) -> set[tuple[str, str]]:
    """'Czech Republic|9.70|submitted; Hungary|9.90|planned' -> {(value, status), ...}."""
    out = set()
    for item in str(cell).split(";"):
        parts = [p.strip() for p in item.split("|")]
        if len(parts) >= 3 and parts[1]:
            out.add((clean_value(parts[1]), parts[2].lower()))
    return out


def score(labels: pd.DataFrame, posts: pd.DataFrame, answers: pd.DataFrame,
          statuses: tuple[str, ...] = ("submitted", "planned")) -> pd.DataFrame:
    """Precision and recall of an extraction against hand labels.

    Only labelled rows count (``author_cohort`` filled in, or 'none').  Answers
    are matched on (value, status) within a post, restricted to ``statuses``,
    since submitted and planned answers are what the claim-event panel uses.
    """
    lab = labels[labels["author_cohort"].astype(str).str.strip().ne("")].copy()
    lab["gold_cohort"] = lab["author_cohort"].map(lambda c: None if str(c).strip().lower() == "none" else norm_cohort(c))
    got = posts.set_index("rev_id")["author_cohort"]
    pred = lab["rev_id"].map(got)
    have = lab["rev_id"].isin(posts["rev_id"])
    cohort_acc = float((pred[have].fillna("none") == lab.loc[have, "gold_cohort"].fillna("none")).mean()) if have.any() else np.nan

    tp = fp = fn = 0
    by = answers[answers["status"].isin(statuses)].groupby("rev_id")
    for r in lab[have].itertuples():
        gold = {g for g in parse_label_answers(r.answers) if g[1] in statuses}
        pr = set(zip(by.get_group(r.rev_id)["value_clean"], by.get_group(r.rev_id)["status"])) if r.rev_id in by.groups else set()
        tp += len(gold & pr); fp += len(pr - gold); fn += len(gold - pr)
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    return pd.DataFrame({"value": [int(have.sum()), cohort_acc, prec, rec, tp, fp, fn]},
                        index=["labelled posts scored", "author cohort accuracy", "answer precision", "answer recall",
                               "answers matched", "extra answers", "missed answers"])
