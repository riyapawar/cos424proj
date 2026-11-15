"""Run with:  python -m pytest tests/   (or just: python tests/test_answers.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from peerinf.answers import parse_value  # noqa: E402


def test_parse_value():
    assert parse_value("9.70") == 9.7
    assert parse_value("1,234 people") == 1234.0
    assert parse_value("M50531") == 50531.0
    assert parse_value("New Hampshire") == "newhampshire"


if __name__ == "__main__":
    test_parse_value()
    print("ok test_parse_value")
