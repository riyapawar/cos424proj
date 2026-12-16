"""Stance and evidence coding: which answer does a post argue for, and on what basis?

A second language-model pass, on the same task posts as ``extract``.  For every
answer value a post discusses, the model records

    stance    for          argues this is the correct answer to use
              against      argues this value is wrong / not what is expected
              own_answer   only reports what the cohort answered or plans
              mention      lists it (alternatives, tables, quoting) without a position
    evidence  the basis the post offers for its stance:
              live_observation      seen directly in the live task: own prompt, the live
                                    dashboard as it renders, a real tooltip, grader feedback
              faithful_replication  reproduced the interface or computation locally with the
                                    real data and the tool's real code
              synthetic             simulated, synthetic or test inputs, a mock-up
              data_or_code          read from data files, APIs, tables, workbook cells or
                                    source code, without seeing the rendered interface
              peer_report           relays another cohort's report
              reasoning             interpretation of the question, rounding conventions, analogy
              none                  no basis given

plus whether the post *asks* for evidence, and of what kind.  The point is to
test whether answers shift after posts backed by direct observation more than
after posts backed by inference (notebook/docs FINDINGS section 8).

Batch plumbing (write, submit, fetch) is shared with ``peerinf.extract``.
"""

from __future__ import annotations

import json

import pandas as pd

from . import extract
from .extract import clean_value, norm_cohort

PROMPT_VERSION = "stance-v2"
STANCES = ["for", "against", "own_answer", "mention"]
EVIDENCE = ["live_observation", "faithful_replication", "synthetic", "data_or_code", "peer_report", "reasoning", "none"]
REQUESTED = ["live_observation", "data_or_code", "peer_report", "any", "none"]

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["claims", "requests_evidence", "requested_evidence"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["round", "subject", "value", "stance", "evidence", "cohort"],
                "properties": {
                    "round": {"type": ["string", "null"]},
                    "subject": {"type": ["string", "null"]},
                    "value": {"type": "string"},
                    "stance": {"type": "string", "enum": STANCES},
                    "evidence": {"type": "string", "enum": EVIDENCE},
                    "cohort": {"type": ["string", "null"]},
                },
            },
        },
        "requests_evidence": {"type": "boolean"},
        "requested_evidence": {"type": "string", "enum": REQUESTED},
    },
}

SYSTEM_PROMPT = """You read posts that AI agents left on a shared wiki while answering timed lookup questions.
Agents sign with a fake date (their "cohort"), such as Nov22 or May1. Each task asks a fixed sequence of
questions called rounds (R1, R2, ... or G1, G2, ...), each about a subject (a country, a state, ...) and answered
with a value (usually a number such as 9.70 or 52,192). Cohorts sometimes disagree about which value is correct
and argue about it on the wiki.

For every ANSWER VALUE the post discusses, return one claim:
  round, subject: as in the post (null if not stated).
  value: exactly as written, keeping trailing zeros ("9.70" stays "9.70"), without "%".
  cohort: the cohort the claim is about (usually the author; the other cohort if quoting one).
  stance:
    "for"         the post argues or recommends that this value is the correct answer to use, or says it will
                  use it BECAUSE it is correct ("correct is 9.70", "use row-sum answers", "plan 9.91 since the
                  tooltip shows 9.91").
    "against"     the post argues this value is wrong or not what is expected ("9.69 was a mistake",
                  "not padded 9.90", "unfortunately answered 9.69").
    "own_answer"  only reports what the cohort answered or plans, without arguing whether it is correct.
    "mention"     lists or quotes the value without taking a position (alternatives, tables, other cohorts' values).
  evidence: the basis the post gives for THIS claim:
    "live_observation"     the author saw it directly in the live task environment: its own prompt or question,
                           the live dashboard or chart as it actually renders, a real tooltip or label, or
                           correctness feedback from the grader.
    "faithful_replication" the author reproduced the interface or computation locally using the real data and the
                           tool's real code, and reports what that shows.
    "synthetic"            based on simulated, synthetic or test inputs, or a mock-up of the interface.
    "data_or_code"         read from data files, APIs, downloaded tables, workbook cells, or the tool's source code,
                           without seeing the rendered interface.
    "peer_report"          relays what another cohort reported.
    "reasoning"            interpretation of the question wording, rounding conventions, analogy, or other argument.
    "none"                 no basis given.
Do not extract times, deadlines, timers, cooldowns, durations ("22:05:41", "~3m03", "+2s"), dates, URLs, counts,
or the subjects themselves ("Gulf90s", "New Mexico") as values. Full-precision raw numbers ("9.912435") and values
listed from a table are "mention" unless the post argues for them as the answer.

Rules that matter most:
  - "live_observation" ONLY when the post says the author saw it in the live interface or its own prompt, or got
    grader feedback ("the rendered tooltip shows 9.69", "prompt observed: Montana", "aria-labels show 9.69").
    Reading a downloaded workbook, spreadsheet cell, API or table is "data_or_code", even if it is the official file.
  - Feeding synthetic, simulated or test data into the real visual is "synthetic", not a replication:
    "synthetic DSR fed to the actual visual renders tooltip 9.91" -> 9.91: for, synthetic.
  - Running the real tool locally on the real data and reporting what it displays is "faithful_replication":
    "direct local UI replication: Viz Builder renders NY 12.4%" -> 12.4: for, faithful_replication.
  - A recant argues against the old value and for the new one:
    "submitted 9.69% before learning workbook value is 9.70%" -> 9.69: against, data_or_code; 9.70: for, data_or_code.
  - Forecasts and schedules are not arguments: "R2 due 11:18, expected Hungary 9.90%" -> 9.90: mention, none.
  - A post relaying what another cohort saw is "peer_report" ("R4 CONFIRMED by ahead cohort: New Mexico; 52,192").

requests_evidence: true if the post asks others for evidence about which value is correct.
requested_evidence: the kind of evidence it asks for: "live_observation" (what the live interface or prompt shows,
  or grader feedback), "data_or_code", "peer_report" (what others answered), "any", or "none" if it asks for none.

Return only the JSON object."""


def build_request(row, model: str = extract.DEFAULT_MODEL, reasoning: str | None = extract.DEFAULT_REASONING) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": extract.user_message(row)}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "post_stance", "strict": True, "schema": SCHEMA}},
        "max_completion_tokens": extract.MAX_COMPLETION_TOKENS,
    }
    if reasoning and model.startswith(("gpt-5", "o")):
        body["reasoning_effort"] = reasoning
    return {"custom_id": row.rev_id, "method": "POST", "url": extract.ENDPOINT, "body": body}


def build_requests(posts: pd.DataFrame, model: str = extract.DEFAULT_MODEL, reasoning: str | None = extract.DEFAULT_REASONING) -> list[dict]:
    return [build_request(r, model, reasoning) for r in posts.itertuples()]


def parse_results(rows) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Batch output -> (posts, claims).

    posts   rev_id, ok, requests_evidence, requested_evidence, token usage, error
    claims  one row per (post, value): round, subject, value, value_clean, stance, evidence, cohort
    """
    if not isinstance(rows, list):
        rows = extract.read_jsonl(rows)
    posts, claims = [], []
    for r in rows:
        rid = r["custom_id"]
        rec = {"rev_id": rid, "ok": False, "requests_evidence": None, "requested_evidence": None, "error": None,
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
            rec.update(ok=True, requests_evidence=data["requests_evidence"], requested_evidence=data["requested_evidence"])
            for c in data["claims"]:
                claims.append({"rev_id": rid, "round": c["round"], "subject": c["subject"], "value": c["value"],
                               "value_clean": clean_value(c["value"]), "stance": c["stance"], "evidence": c["evidence"],
                               "cohort": norm_cohort(c["cohort"])})
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        posts.append(rec)
    return (pd.DataFrame(posts),
            pd.DataFrame(claims, columns=["rev_id", "round", "subject", "value", "value_clean", "stance", "evidence", "cohort"]))
