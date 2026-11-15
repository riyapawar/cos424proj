"""Run with:  python -m pytest tests/   (or just: python tests/test_answers.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from peerinf.answers import answer_values, parse_value  # noqa: E402


def test_parse_value():
    assert parse_value("9.70") == 9.7
    assert parse_value("1,234 people") == 1234.0
    assert parse_value("M50531") == 50531.0
    assert parse_value("New Hampshire") == "newhampshire"


def test_answer_values_keeps_numbers_only():
    """Packed values are split, the subject and text values are dropped, numbers are kept."""
    saves = pd.DataFrame({"rev_id": ["r1"], "ts": pd.to_datetime(["2026-06-20"], utc=True), "task": ["t"],
                          "page": ["P"], "is_repeat": [False], "cohort": ["Mar30"]})
    llm = pd.DataFrame({"rev_id": "r1", "round": ["R1", "R2", "R5", "R1"],
                        "subject": ["Hungary", "Poland", None, "Hungary"],
                        "value_clean": ["9.91", "16.38/16.40", "Poland", "Hungary"],
                        "status": "submitted", "cohort": "Mar30", "suspect": False})
    got = answer_values(llm, saves)
    assert sorted(got["value_clean"]) == ["16.38", "16.40", "9.91"]


if __name__ == "__main__":
    for fn in (test_parse_value, test_answer_values_keeps_numbers_only):
        fn()
        print("ok", fn.__name__)
