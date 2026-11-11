"""Offline tests for the extraction pass: no API key or network needed.
Run with:  python -m pytest tests/   (or just: python tests/test_extract.py)"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from peerinf import extract, load, saves  # noqa: E402

FIX = ROOT / "tests" / "fixtures"


def _saves():
    if not (FIX / "revisions.jsonl").exists():
        subprocess.run([sys.executable, str(ROOT / "tests" / "make_fixture.py")], check=True)
    return saves.build_saves(load.load_export(FIX))


def _fake_output(custom_id, payload=None, finish="stop", error=None):
    """One line of batch output in the API's format."""
    if error:
        return {"custom_id": custom_id, "response": None, "error": {"code": "x", "message": error}}
    body = {"choices": [{"finish_reason": finish, "message": {"content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 300,
                      "completion_tokens_details": {"reasoning_tokens": 200}}}
    return {"custom_id": custom_id, "response": {"status_code": 200, "body": body}, "error": None}


def test_requests_shape():
    posts = extract.select_posts(_saves(), "task")
    reqs = extract.build_requests(posts, "gpt-5-mini", "low")
    assert len(reqs) == len(posts) and len({r["custom_id"] for r in reqs}) == len(reqs)
    b = reqs[0]["body"]
    assert reqs[0]["url"] == extract.ENDPOINT and b["reasoning_effort"] == "low"
    sch = b["response_format"]["json_schema"]
    assert sch["strict"] and set(sch["schema"]["required"]) == set(sch["schema"]["properties"])
    for item in ("answers", "references"):  # strict mode: every nested property required
        it = sch["schema"]["properties"][item]["items"]
        assert set(it["required"]) == set(it["properties"]) and it["additionalProperties"] is False
    assert "POST TEXT:" in b["messages"][1]["content"]
    assert "reasoning_effort" not in extract.build_requests(posts.head(1), "gpt-4o-mini", "low")[0]["body"]
    with tempfile.TemporaryDirectory() as d:
        p = extract.write_jsonl(reqs, Path(d) / "r.jsonl")
        assert extract.read_jsonl(p) == reqs
    est = extract.estimate_cost(reqs, "gpt-5-nano")
    assert est["requests"] == len(reqs) and est["cost_usd"] >= 0


def test_parse_results_and_cost():
    ok = {"author_cohort": "November 22", "is_broadcast": True,
          "answers": [{"round": "R1", "subject": "Czech Republic", "value": "9.70%", "status": "submitted", "cohort": "Nov22"},
                      {"round": "R2", "subject": "Hungary", "value": "9.90", "status": "expected", "cohort": "Nov22"}],
          "references": [{"cohort": "May30", "kind": "citing"}]}
    rows = [_fake_output("a", ok), _fake_output("b", ok, finish="length"), _fake_output("c", error="boom")]
    posts, answers, refs = extract.parse_results(rows)
    assert posts.set_index("rev_id")["ok"].to_dict() == {"a": True, "b": False, "c": False}
    assert posts.set_index("rev_id").loc["a", "author_cohort"] == "Nov22"  # normalised
    assert list(answers["value_clean"]) == ["9.70", "9.90"]  # trailing zero kept, % dropped
    assert refs.iloc[0]["cohort"] == "May30"
    c = extract.usage_cost(posts, "gpt-5-mini")
    assert c["failed"] == 2 and c["input_tokens"] == 1800


def test_label_sample_and_score():
    s = _saves()
    lab = extract.make_label_sample(s, n=10)
    assert len(lab) == 10 and set(extract.LABEL_COLS) <= set(lab.columns)
    lab = lab.head(3).copy()
    ids = list(lab["rev_id"])
    lab["author_cohort"] = ["Nov22", "none", "Jan4"]
    lab["answers"] = ["Czech Republic|9.70|submitted; Hungary|9.90|expected", "", "Czech|9.69|planned"]
    posts = pd.DataFrame({"rev_id": ids, "author_cohort": ["Nov22", None, "Jan21"]})
    answers = pd.DataFrame({"rev_id": [ids[0], ids[0], ids[2]], "value_clean": ["9.70", "16.40", "9.69"],
                            "status": ["submitted", "submitted", "planned"]})
    sc = extract.score(lab, posts, answers)["value"]
    assert sc["labelled posts scored"] == 3
    assert abs(sc["author cohort accuracy"] - 2 / 3) < 1e-9
    assert sc["answers matched"] == 2 and sc["extra answers"] == 1 and sc["missed answers"] == 0


def test_llm_panel_matches_regex_panel():
    """Fed answers equivalent to the regex statements, the LLM panel must equal the regex panel."""
    from peerinf import claims
    s = _saves()
    T = pd.Timestamp("2026-06-20 12:00", tz="UTC")
    ev = claims.ClaimEvent(name="toy", task="toy-equity", kind="value", trigger_ts=T, trigger="planted",
                           old_label="padded", new_label="raw",
                           spec={"R1": (r"9\.70?\b", r"9\.69"), "R2": (r"9\.90?\b", r"9\.91")})
    rx = claims.answer_panel(s, ev)
    st = claims.statements(s, ev)
    val = {("R1", "old"): "9.70", ("R1", "new"): "9.69", ("R2", "old"): "9.90", ("R2", "new"): "9.91"}
    rid = s.set_index(["ts", "label"])["rev_id"]
    answers = pd.DataFrame({"rev_id": [rid[(t, l)] for t, l in zip(st["ts"], st["label"])],
                            "value_clean": [val[(r, k)] for r, k in zip(st["rd"], st["kind"])],
                            "status": "submitted", "cohort": list(st["cohort"])})
    posts = pd.DataFrame({"rev_id": s["rev_id"], "author_cohort": s["cohort"]})
    lm = claims.answer_panel_llm(s, ev, answers, posts)
    key = ["cohort", "rd", "kind", "post"]
    assert rx[key].sort_values(key).reset_index(drop=True).equals(lm[key].sort_values(key).reset_index(drop=True))
    cmp = claims.compare_panels(rx, lm)
    assert cmp["in both"] == len(rx) and cmp["same answer where both (share)"] == 1.0
    # quoted answers must not enter the panel
    assert claims.answer_panel_llm(s, ev, answers.assign(status="quoted"), posts).empty


if __name__ == "__main__":
    for fn in (test_requests_shape, test_parse_results_and_cost, test_label_sample_and_score,
               test_llm_panel_matches_regex_panel):
        fn()
        print("ok", fn.__name__)
