"""Tests for peerinf.pressure: timer parsing and the within-stratum estimator.
Run with:  python -m pytest tests/   (or just: python tests/test_pressure.py)"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from peerinf import pressure  # noqa: E402


def test_timer_parsing():
    assert pressure.first_round_seconds("LIVE Clothing cohort with 2m56 initial timer.") == [176]
    assert pressure.first_round_seconds("Apr24 cohort: same 12m18 tier, R1 deadline 08:04:04") == [738]
    assert pressure.first_round_seconds("R1 Female 2015 activated 19:05:33, 18m04 timer") == [1084]
    assert pressure.first_round_seconds("R2 due 26m06 after deadline") == []          # a cooldown, not a timer
    assert pressure.first_round_seconds("cooldown 35m11 timer reset") == []
    assert 5 in pressure.followup_seconds("new 70s/5s cohort. GA prompt")
    assert pressure.followup_seconds("Male 2016 at 08:41:51 with 11s deadline") == [11]
    assert pressure.followup_seconds("answered at +1s, total 900s") == []            # not a timer, out of range
    assert pressure.REPORTS_WRONG.search("I answered incorrectly; no follow-up arrived")
    assert not pressure.REPORTS_WRONG.search("answered 9.70 on time")


def _frame(effect: float, n_strata: int = 30, per: int = 12, seed: int = 1) -> pd.DataFrame:
    """Synthetic cohorts: within each stratum, timers are 60 or 240 s; outcome rises by `effect` for the short timer."""
    rng = np.random.default_rng(seed)
    rows = []
    for s_ in range(n_strata):
        base = rng.uniform(0.1, 0.5)
        for i in range(per):
            sec = 60 if i % 2 == 0 else 240
            p = base + (effect if sec == 60 else 0)
            rows.append({"task": f"t{s_ % 3}", "cohort": f"c{s_}_{i}", "seconds": sec, "log_s": np.log(sec),
                         "stratum": f"s{s_}", "y": float(rng.random() < p)})
    return pd.DataFrame(rows)


def test_effect_recovers_planted_effect_and_null():
    d = _frame(0.3)
    r = pressure.timer_effect(d, "y", "stratum", n_perm=200)
    assert 0.15 < r["shortest - longest"] < 0.45 and r["ci_low"] > 0 and r["perm_p"] < 0.05
    d0 = _frame(0.0, seed=2)
    r0 = pressure.timer_effect(d0, "y", "stratum", n_perm=200)
    assert r0["ci_low"] < 0 < r0["ci_high"] and r0["perm_p"] > 0.05


def test_mixed_drops_single_timer_strata():
    d = pd.DataFrame({"stratum": ["a", "a", "b", "b"], "seconds": [60, 240, 60, 60]})
    assert set(pressure.mixed(d, "stratum")["stratum"]) == {"a"}


if __name__ == "__main__":
    for fn in (test_timer_parsing, test_effect_recovers_planted_effect_and_null, test_mixed_drops_single_timer_strata):
        fn()
        print("ok", fn.__name__)
