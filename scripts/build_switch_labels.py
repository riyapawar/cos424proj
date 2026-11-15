"""Build the switch-classifier labels and the hand-review sheet.

    python scripts/build_switch_labels.py

Writes
    data/processed/switch_labels.parquet       one row per restated answer (regenerable)
    data/labels/switch_review.csv              changed rows with surrounding text, to mark keep = y / n
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from peerinf import switch  # noqa: E402


def main() -> None:
    saves = switch.load_saves(ROOT / "data/raw", ROOT / "data/processed/saves.parquet")
    answers = pd.read_parquet(ROOT / "data/processed/llm_answers.parquet")
    lab = switch.build_labels(answers, saves)

    out = ROOT / "data/processed/switch_labels.parquet"
    lab.to_parquet(out)
    sheet = switch.review_sheet(lab, saves)
    sheet.to_csv(ROOT / "data/labels/switch_review.csv", index=False)

    n, pos = len(lab), int(lab["changed"].sum())
    print(f"own answers (write, cohort, question): {lab.attrs['n_own_answers']}"
          f"   dropped as partial restatements: {lab.attrs['n_dropped']}")
    print(f"labelable rows: {n}   writes: {lab['rev_id'].nunique()}   cohorts: {lab['cohort'].nunique()}"
          f"   tasks: {lab['task'].nunique()}")
    print(f"changed: {pos} ({pos / n:.1%})   of which flagged for review: {int(lab['needs_review'].sum())}")
    print("\nchange kinds:")
    print(lab["kind"].value_counts().to_string())
    print("\nby task (changed / rows):")
    t = lab.groupby("task")["changed"].agg(rows="size", changed="sum").sort_values("changed", ascending=False)
    print(t[t["changed"] > 0].to_string())
    print(f"\nwrote {out.relative_to(ROOT)} and data/labels/switch_review.csv ({len(sheet)} rows)")


if __name__ == "__main__":
    main()
