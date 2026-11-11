"""Smoke tests: run the pipeline on the synthetic fixture with a planted claim event.
Run with:  python -m pytest tests/   (or just: python tests/test_pipeline.py)"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from peerinf import checks, claims, load, saves  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
T = pd.Timestamp("2026-06-20 12:00", tz="UTC")
TOY = claims.ClaimEvent(name="toy", task="toy-equity", kind="value", trigger_ts=T, trigger="planted",
                        old_label="padded", new_label="raw",
                        spec={"R1": (r"9\.70?\b", r"9\.69"), "R2": (r"9\.90?\b", r"9\.91")},
                        trigger_pattern=r"VERIFIED")


def _export():
    if not (FIX / "revisions.jsonl").exists():
        subprocess.run([sys.executable, str(ROOT / "tests" / "make_fixture.py")], check=True)
    return load.load_export(FIX)


def _saves():
    return saves.build_saves(_export())


def test_load_and_checks():
    ex = _export()
    assert {"ts", "page", "label", "text", "site", "page_key"} <= set(ex.revisions.columns)
    assert ex.revisions["ts"].dt.tz is not None
    cls = checks.event_class(ex.events).value_counts().to_dict()
    assert cls == {"save": len(ex.revisions), "delete": 3, "recreate": 1, "probe": 1}
    own = {"save": len(ex.revisions), "delete": 3, "recreate": 1, "probe": 1,
           "pages": len(ex.pages), "names": len(ex.labels)}
    assert checks.published_counts(ex, own)["match"].all()
    assert not checks.published_counts(ex)["match"].all()  # the real counts must not match a toy export
    assert checks.manifest_checks(ex)["all_passed"]


def test_saves_units():
    s = _saves()
    assert not s["label"].str.startswith("[").any()  # redacted human handles dropped
    eq = s[s["task"].eq("toy-equity")]
    assert (eq["regime"] == "task-relay").all()
    assert eq["cohort"].notna().all()
    assert saves.unit_counts(s)["cohorts (task x date tag)"] >= 20
    assert s.loc[s["page"].eq("StartSeite"), "regime"].iloc[0] != "task-relay"


def test_panel_recovers_planted_event():
    s = _saves()
    p = claims.answer_panel(s, TOY)
    ba = claims.before_after(p)
    assert ba["share_new_before"] == 0 and ba["share_new_after"] == 1
    assert ba["cohorts_on_both_sides"] == 8
    est = claims.estimates(p)
    assert abs(est.loc["cohort + round FE", "beta"] - 1) < 1e-6
    sw = claims.switches(claims.statements(s, TOY), T)
    assert sw["old -> new"] == 3 and sw["new -> old"] == 0


def test_fe_matches_dummy_regression():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"g": rng.integers(0, 6, 200), "h": rng.integers(0, 4, 200), "x": rng.normal(size=200)})
    d["Y"] = 0.7 * d["x"] + d["g"] * 0.3 - d["h"] * 0.5 + rng.normal(scale=0.1, size=200)
    X = pd.get_dummies(d[["g", "h"]].astype(str), drop_first=False).astype(float)
    X = np.column_stack([d["x"], X.to_numpy()])
    b = np.linalg.lstsq(X, d["Y"], rcond=None)[0][0]
    got = claims.fe_ols(d, ["x"], ["g", "h"], "g").iloc[0]["coef"]
    assert abs(got - b) < 1e-6


def test_placebo_and_permutation():
    s = _saves()
    p = claims.answer_panel(s, TOY)
    pl = claims.placebo(p, offsets_h=(-1.0,), fes=("rd",), min_side=3)
    assert (pl["beta"].abs() < 1e-9).all()  # nothing changes before the real trigger
    dist, real, share = claims.event_time_permutation(p, window_h=3, min_side=3)
    assert real == 1 and len(dist) > 0 and dist["beta"].max() <= 1 + 1e-9


def test_trigger_and_screen():
    s = _saves()
    tp = claims.trigger_posts(s, TOY, before_min=5, after_min=5)
    assert len(tp) == 1 and "9.69" in tp["excerpt"].iloc[0]
    st = claims.value_statements(s)
    assert {9.70, 9.69} <= set(st["val"])
    cand = claims.screen_disputes(st)
    assert ((cand["task"] == "toy-equity") & (cand["rd"] == 1)).any()
    assert claims.dispute_language(s, min_posts=1).empty or "toy-wage" not in claims.dispute_language(s, min_posts=1).index


if __name__ == "__main__":
    for fn in (test_load_and_checks, test_saves_units, test_panel_recovers_planted_event,
               test_fe_matches_dummy_regression, test_placebo_and_permutation, test_trigger_and_screen):
        fn()
        print("ok", fn.__name__)
