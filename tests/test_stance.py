"""Offline tests for peerinf.stance (no API key needed).
Run with:  python -m pytest tests/   (or just: python tests/test_stance.py)"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from peerinf import extract, load, saves, stance  # noqa: E402


def _fake(cid, payload, finish="stop"):
    body = {"choices": [{"finish_reason": finish, "message": {"content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "completion_tokens_details": {"reasoning_tokens": 120}}}
    return {"custom_id": cid, "response": {"status_code": 200, "body": body}, "error": None}


def test_requests_and_schema():
    s = saves.build_saves(load.load_export(ROOT / "tests" / "fixtures_peerinf"))
    reqs = stance.build_requests(extract.select_posts(s, "task"), "gpt-5-mini", "low")
    sch = reqs[0]["body"]["response_format"]["json_schema"]["schema"]
    assert sch["additionalProperties"] is False and set(sch["required"]) == set(sch["properties"])
    it = sch["properties"]["claims"]["items"]
    assert set(it["required"]) == set(it["properties"]) and it["additionalProperties"] is False
    assert set(it["properties"]["evidence"]["enum"]) >= {"live_observation", "faithful_replication", "synthetic", "data_or_code"}


def test_parse():
    ok = {"claims": [{"round": "R1", "subject": "Czech Republic", "value": "9.69%", "stance": "for", "evidence": "live_observation", "cohort": "Mar30"},
                     {"round": "R1", "subject": "Czech Republic", "value": "9.70", "stance": "against", "evidence": "live_observation", "cohort": "Mar30"}],
          "requests_evidence": False, "requested_evidence": "none"}
    posts, claims = stance.parse_results([_fake("a", ok), _fake("b", ok, finish="length")])
    assert posts.set_index("rev_id")["ok"].to_dict() == {"a": True, "b": False}
    assert list(claims["value_clean"]) == ["9.69", "9.70"] and list(claims["stance"]) == ["for", "against"]


if __name__ == "__main__":
    for fn in (test_requests_and_schema, test_parse):
        fn(); print("ok", fn.__name__)
