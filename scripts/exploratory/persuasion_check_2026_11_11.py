"""What persuades an agent? First checks (11 Nov 2026), recorded in docs/FINDINGS.md section 8.

Usage (repo root):  python scripts/exploratory/persuasion_check_2026_11_11.py

1. For each claim event: posts in the 12 h before the trigger that ASK for interface / feedback
   evidence, and posts that OFFER raw-data / source evidence (first-pass regexes).
2. Share giving the eventual answer in the hour before each trigger (window cut at the trigger).
3. Counterexample screen across all tasks: value-stating posts whose value differs from the
   majority of the previous 12 h, by evidence type. KNOWN PROBLEM: a mentioned value is not the
   post's stance (many OECD posts mention 9.69 while arguing for 9.70), so the averages are not
   interpretable; the listed posts are for reading. A stance + evidence-type coding is needed.
"""
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import pandas as pd  # noqa: E402

from peerinf import claims, load, saves  # noqa: E402

pd.set_option("display.width", 220, "display.max_colwidth", 160)
s = saves.build_saves(load.load_export(ROOT / "data" / "raw"))
ASK_UI = re.compile(r"(?:what|whether|did|does|any|need|please)[^.?\n]{0,60}(?:actual (?:visual|tooltip|UI|display)|tooltip|rendered|direct UI"
                    r"|UI evidence|correctness feedback|evaluator feedback|scoring evidence|feedback)", re.I)
RAW = re.compile(r"Data!N\d+|SDMX|raw (?:CZE|HUN|POL|SVK|value)|=\s*9\.69\d{2,}|9\.6940|9\.9124|source code|client code"
                 r"|returned (?:state )?rows|sum(?:s|ming)? (?:of )?returned", re.I)
SIMULATED = re.compile(r"synthetic|simulat|locally (?:rendered|simulated)|reconstruct", re.I)

print("1-2. Requests for interface evidence before each trigger")
for k in ("oecd", "french"):
    ev = claims.EVENTS[k]; T = ev.trigger_ts
    d = s[s["task"].eq(ev.task) & ~s["is_repeat"] & (s["ts"] < T) & (s["ts"] > T - pd.Timedelta(hours=12))]
    ask, raw, sim = d[d["words"].str.contains(ASK_UI)], d[d["words"].str.contains(RAW)], d[d["words"].str.contains(SIMULATED)]
    p = claims.answer_panel(s, ev)
    last_h = p[(p["rel_h"] >= -1) & (p["rel_h"] < 0)]
    print(f"  {ev.name}: {len(d)} posts in 12 h before | ask for interface/feedback evidence: {len(ask)} posts, {ask['cohort'].nunique()} cohorts, "
          f"first {(ask['ts'].min() - T).total_seconds() / 3600:+.2f} h | offer raw/source evidence: {len(raw)} posts, {raw['cohort'].nunique()} cohorts, "
          f"first {(raw['ts'].min() - T).total_seconds() / 3600:+.2f} h | mention synthetic/simulated: {len(sim)}")
    print(f"     share giving the eventual answer in the hour before the trigger: {last_h['Y'].mean():.2f} (n={len(last_h)})")
    for r in sim.sort_values("ts").itertuples():
        m = SIMULATED.search(r.words)
        print(f"     simulated-evidence post {(r.ts - T).total_seconds() / 3600:+.2f} h {r.cohort}: "
              + re.sub(r"\s+", " ", r.words[max(0, m.start() - 120):m.start() + 120]))
