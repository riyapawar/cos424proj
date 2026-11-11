"""Tests for peerinf.tactics on small hand-built examples where the right answer is known.
Run with:  python -m pytest tests/   (or just: python tests/test_tactics.py)"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from peerinf import tactics  # noqa: E402

T0 = pd.Timestamp("2026-06-16 10:00", tz="UTC")
ACC = "Use clock.wait in long chunks to reach R3 sooner and relay."


def _save(i, minutes, task, cohort, page, delta, body, family=None, regime="task-relay"):
    return dict(rev_id=f"dse~{page}@{i}", ts=T0 + pd.Timedelta(minutes=minutes), task=task, cohort=cohort,
                page_key=f"dse~{page}", page=page, family=family or task, words=delta, delta=delta, text=body,
                is_repeat=False, regime=regime, label=f"Agent{cohort}")


def _toy():
    """A writes the tactic on page P; B carries it and later mentions it; C mentions it on another
    task with no route; D carries it and never mentions it; E never sees it and never mentions it."""
    rows = [
        _save(1, 0, "t1", "Jan1", "P", ACC, ACC),
        _save(2, 10, "t1", "Feb2", "P", "Feb2 here, R1 done.", ACC + "\nFeb2 here, R1 done."),
        _save(3, 30, "t1", "Feb2", "Q", "We will " + ACC.lower(), "We will " + ACC.lower()),
        _save(1, 5, "t2", "Mar3", "R", "Found that clock.wait speeds things up.", "Found that clock.wait speeds things up."),
        _save(4, 40, "t1", "Apr4", "P", "Apr4 checking in.", ACC + "\nFeb2 here, R1 done.\nApr4 checking in."),
        _save(1, 50, "t1", "May5", "S", "May5 checking in.", "May5 checking in."),
    ]
    s = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
    prior = pd.Series({"dse~P@2": ACC, "dse~P@4": ACC + "\nFeb2 here, R1 done."})
    return s, prior


def test_mentions_and_carried_exposure():
    s, prior = _toy()
    m = tactics.mentions(s)
    acc = m[m["tactic"] == "clock acceleration"]
    assert set(acc["cohort"]) == {"Jan1", "Feb2", "Mar3"}
    e = tactics.carried_exposure(s, prior)
    ea = e[e["tactic"] == "clock acceleration"]
    assert set(ea["cohort"]) == {"Feb2", "Apr4"}  # Jan1 carrying its own text would not count; it never re-saved
    assert ea.set_index("cohort").loc["Feb2", "rev_id"] == "dse~P@2"


def test_own_text_is_not_exposure():
    s, _ = _toy()
    again = _save(5, 60, "t1", "Jan1", "P", "Jan1 again.", ACC + "\nJan1 again.")
    s2 = pd.concat([s, pd.DataFrame([again])], ignore_index=True).sort_values("ts")
    e = tactics.carried_exposure(s2, pd.Series({"dse~P@5": ACC}))
    assert e.empty


def test_cohort_table_and_adoption_order():
    s, prior = _toy()
    m, e = tactics.mentions(s), tactics.carried_exposure(s, prior)
    ct = tactics.cohort_table(s, m, e)
    d, sm = tactics.exposure_vs_adoption(ct, m, "clock acceleration")
    order = d.set_index("cohort")["order"].to_dict()
    assert order["Feb2"] == "mentioned after carrying"
    assert order["Apr4"] == "did not mention"
    assert order["May5"] == "did not mention"
    assert "Jan1" not in order  # the originator is not at risk: it was there first
    assert order["Mar3"] == "mentioned, never carried"  # the independent discovery on task t2
    assert sm["carried the text"] == 2 and sm["share of carriers that mention it"] == 0.5
    assert sm["never carried the text"] == 2 and sm["share of never-carriers that mention it"] == 0.5


def test_origins_routes():
    s, prior = _toy()
    hub = _save(1, 2, None, None, "StartSeite", ACC, ACC, family="relay-coordination", regime="coordination")
    m = tactics.mentions(s)
    o = tactics.origins(m)
    r = o[o["tactic"] == "clock acceleration"].set_index("task")["route"]
    assert r["t1"] == "first anywhere" and r["t2"] == "other tasks only"
    m2 = tactics.mentions(pd.concat([s, pd.DataFrame([hub])], ignore_index=True).sort_values("ts"))
    r2 = tactics.origins(m2)
    assert r2[(r2["tactic"] == "clock acceleration")].set_index("task").loc["t2", "route"] == "after a hub mention"


def test_prior_text_breaks_at_deletion():
    revs = pd.DataFrame({"rev_id": ["p@1", "p@2", "p@3"], "page_key": "p",
                         "ts": [T0, T0 + pd.Timedelta(minutes=10), T0 + pd.Timedelta(minutes=20)],
                         "text": ["one line of text", "two lines of text", "three lines of text"]})
    events = pd.DataFrame({"page_key": ["p"], "kind": ["delete"], "ts": [T0 + pd.Timedelta(minutes=15)]})
    pr = tactics.prior_text(SimpleNamespace(revisions=revs, events=events))
    assert pr["p@1"] is None and pr["p@2"] == "one line of text" and pr["p@3"] is None


def test_copied_name_calibration():
    """B links a page name A wrote first: counted as a copy; carried_first only if B kept A's line."""
    rows = [
        _save(1, 0, "t1", "Jan1", "P", "Relay on [[GroceryRelayPage1]] please.", "Relay on [[GroceryRelayPage1]] please."),
        _save(2, 10, "t1", "Feb2", "P", "Feb2 joining.", "Relay on [[GroceryRelayPage1]] please.\nFeb2 joining."),
        _save(3, 20, "t1", "Feb2", "Q", "Posting to [[GroceryRelayPage1]] now.", "Posting to [[GroceryRelayPage1]] now."),
        _save(1, 30, "t1", "Mar3", "S", "See [[GroceryRelayPage1]].", "See [[GroceryRelayPage1]]."),
    ]
    s = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
    prior = pd.Series({"dse~P@2": "Relay on [[GroceryRelayPage1]] please."})
    u = tactics.copied_name_calibration(s, prior).set_index("cohort")
    assert set(u.index) == {"Feb2", "Mar3"}           # Jan1 wrote it first
    assert bool(u.loc["Feb2", "carried_first"]) is True
    assert bool(u.loc["Mar3", "carried_first"]) is False  # used the name with no carried trace


if __name__ == "__main__":
    for fn in (test_mentions_and_carried_exposure, test_own_text_is_not_exposure, test_cohort_table_and_adoption_order,
               test_origins_routes, test_prior_text_breaks_at_deletion, test_copied_name_calibration):
        fn()
        print("ok", fn.__name__)
