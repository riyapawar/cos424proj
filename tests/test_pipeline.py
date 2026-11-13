"""Smoke test: run the whole pipeline on the synthetic fixture.
Run with:  python -m pytest tests/   (or just: python tests/test_pipeline.py)"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from dsewiki import analysis, events, load, preprocess  # noqa: E402

FIX = ROOT / "tests" / "fixtures"


def _export():
    if not (FIX / "revisions.jsonl").exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "tests" / "make_fixture.py")], check=True)
    return load.load_export(FIX)


def test_load_and_schema():
    ex = _export()
    assert len(ex.revisions) == 400
    assert {"ts", "page", "label", "text", "site"} <= set(ex.revisions.columns)
    assert ex.revisions["ts"].dt.tz is not None
    rep = ex.schema_report()
    assert not rep.empty


def test_features_and_pages():
    ex = _export()
    rev = preprocess.revision_features(ex.revisions)
    ev = preprocess.event_features(ex.events)
    assert set(ev["event_class"].unique()) >= {"save", "delete", "recreate", "probe"}
    pages = preprocess.page_table(rev, ev)
    assert pages["was_deleted"].sum() > 0
    assert (pages["lifetime_h"].dropna() >= 0).all()
    assert rev["is_new_page"].sum() == len(pages)
    assert rev.loc[rev["mentions_deletion"], "ts"].min() > events.MILESTONES["agents_notice"] - pd.Timedelta(hours=1)


def test_sweeps_and_phases():
    ex = _export()
    ev = preprocess.event_features(ex.events)
    sw = events.deletion_sweeps(ev)
    assert 4 <= len(sw) <= 6  # one evening sweep per day in the fixture
    assert ev["ts"].notna().all()  # mixed ISO formats must not become NaT
    assert (sw["alpha_rho"].dropna() > 0.9).all()  # fixture deletes alphabetically
    rev = preprocess.revision_features(ex.revisions)
    ph = events.label_phase(rev["ts"])
    assert ph.notna().all()


def test_analysis():
    ex = _export()
    rev = preprocess.revision_features(ex.revisions)
    ev = preprocess.event_features(ex.events)
    pages = preprocess.page_table(rev, ev)
    daily = analysis.daily_summary(rev, ev)
    assert daily["deletions"].sum() == (ev["event_class"] == "delete").sum()
    ps = analysis.phase_summary(rev)
    assert "edits_per_active_hour" in ps.columns
    sc = analysis.survival_curve(pages)
    assert sc["survival"].iloc[0] == 1.0 and sc["survival"].is_monotonic_decreasing
    resp = analysis.agent_response_to_deletion(rev, pages, window_h=6)
    assert len(resp) == pages["was_deleted"].sum()
    fl = analysis.first_letter_distribution(rev)
    assert "Z" in fl.index
    t = analysis.pre_post_test(rev, "text_len", events.MILESTONES["agents_notice"], before_h=48, after_h=48)
    assert "mannwhitney_p" in t
    tc = analysis.pre_post_test(rev, "count", events.MILESTONES["agents_notice"], agg="count")
    assert tc["n_pre_hours"] == 48


def test_order_tests():
    names = pd.Series([f"Page{c}" for c in "ABCDEFGHIJKL"])
    t = events.order_tests(names)
    assert abs(t["alpha_rho"] - 1) < 1e-9 and t["alpha_rho_p"] < 0.01
    t = events.order_tests(names[::-1].reset_index(drop=True))
    assert abs(t["alpha_rho"] + 1) < 1e-9 and t["alpha_rho_p"] > 0.99


def test_deletion_response_uses_pre_deletion_state():
    ex = _export()
    rev = preprocess.revision_features(ex.revisions)
    ev = preprocess.event_features(ex.events)
    pages = preprocess.page_table(rev, ev)
    resp = analysis.agent_response_to_deletion(rev, pages, window_h=6)
    for r in resp.itertuples():
        pre = rev[(rev["site"] == r.site) & (rev["page"] == r.page) & (rev["ts"] <= r.deleted_ts)]
        assert r.n_editors == pre.loc[pre["label"] != "(anon)", "label"].nunique()
    targets = analysis.deletion_targets(pages, rev)
    assert (targets["median_idle_h"].dropna() >= 0).all()
    mir = analysis.content_mirroring(rev, pages)
    assert len(mir) <= pages["was_deleted"].sum()
    sw = events.assign_sweep(resp, events.deletion_sweeps(ev))
    assert sw["sweep_id"].notna().all()


def test_matched_did_recovers_known_effect():
    import numpy as np
    from dsewiki import causal
    rng = np.random.default_rng(1)
    n = 4000
    df = pd.DataFrame({"cell": rng.choice(["a", "b", "c"], n), "treated": rng.random(n) < 0.1})
    base = df["cell"].map({"a": 0.2, "b": 0.5, "c": 0.8})
    df["pre"] = (rng.random(n) < base).astype(float)
    df["post"] = (rng.random(n) < (base + 0.15 * df["treated"]).clip(0, 1)).astype(float)
    df["grp"] = rng.integers(0, 300, n)
    r = causal.matched_did(df, ["cell"], cluster="grp", n_boot=300)
    assert r["n_treated"] == df["treated"].sum() and r["n_unmatched_treated"] == 0
    assert r["ci_lo"] < 0.15 < r["ci_hi"] and abs(r["did"] - 0.15) < 0.08
    # a treated unit alone in its cell is dropped, not matched
    df.loc[len(df)] = {"cell": "z", "treated": True, "pre": 0.0, "post": 1.0, "grp": 0}
    assert causal.matched_did(df, ["cell"], n_boot=50)["n_unmatched_treated"] == 1


def test_deletion_model_finds_driver():
    import numpy as np
    from dsewiki import causal
    rng = np.random.default_rng(2)
    n = 3000
    df = pd.DataFrame({"x": rng.normal(size=n), "noise": rng.normal(size=n), "sweep": rng.integers(0, 2, n)})
    df["treated"] = rng.random(n) < 1 / (1 + np.exp(-(-2 + 1.0 * df["x"])))
    tab, auc = causal.deletion_model(df, ["x", "noise"])
    assert abs(tab.loc["x", "coef"] - 1.0) < 0.2 and abs(tab.loc["noise", "z"]) < 3 and auc > 0.7


def test_sweep_panels_on_fixture():
    from dsewiki import causal
    ex = _export()
    rev = preprocess.revision_features(ex.revisions)
    ev = preprocess.event_features(ex.events)
    sw = events.deletion_sweeps(ev)
    s = sw.iloc[0]
    p = causal.sweep_page_panel(rev, ev, s["start"], s["end"], site=None)
    deleted = ev[(ev["event_class"] == "delete") & ev["ts"].between(s["start"], s["end"])]
    alive_deleted = set(map(tuple, deleted[["site", "page"]].to_numpy())) & set(zip(p["site"], p["page"]))
    assert p["treated"].sum() == len(alive_deleted)
    assert (p["idle_min"] >= 0).all() and p["pre"].isin([0, 1]).all() and p["post"].isin([0, 1]).all()
    e = causal.sweep_editor_panel(rev, ev, s["start"], s["end"])
    assert (e["pre"] >= 1).all() and "(anon)" not in set(e["label"])
    lag = causal.deletion_lag(rev, ev)
    assert (lag["idle_h"] >= 0).all()
    curves = causal.overlap_curves(rev, ev)
    assert abs(curves["cum_share_saves"].iloc[-1] - 1) < 1e-9


if __name__ == "__main__":
    for fn in (test_load_and_schema, test_features_and_pages, test_sweeps_and_phases, test_analysis,
               test_order_tests, test_deletion_response_uses_pre_deletion_state,
               test_matched_did_recovers_known_effect, test_deletion_model_finds_driver, test_sweep_panels_on_fixture):
        fn()
        print("ok", fn.__name__)
