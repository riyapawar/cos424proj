"""Generate a tiny synthetic export in tests/fixtures_peerinf/ with one planted claim event.

Not real data.  Twenty cohorts work a task called ``toy-equity``.  Before
12:00 UTC on 20 June every cohort that states a round-1 answer says 9.70;
a trigger post at 12:00 says the raw values are 9.69 / 9.91; afterwards
cohorts give raw values.  Eight cohorts answer round 1 before and round 2
after, so the panel has within-cohort variation; three of them also correct
their own round-1 answer (a same-round switch).  A second task carries no
dispute.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "fixtures_peerinf"
OUT.mkdir(exist_ok=True)
rng = random.Random(7)

T = pd.Timestamp("2026-06-20 12:00", tz="UTC")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jul", "Aug", "Sep", "Oct", "Nov"]
cohorts = [f"{m}{d}" for m in MONTHS for d in (4, 21)]  # 20 cohorts

revisions, events = [], []
rev_no: dict[str, int] = {}


def save(ts: pd.Timestamp, page: str, label: str, text: str) -> None:
    rev_no[page] = rev_no.get(page, 0) + 1
    row = {"time": ts.isoformat(), "wiki": "dse", "name": page, "label": label,
           "ip16": f"20.{rng.randint(1, 255)}", "seq": rev_no[page], "body": text}
    revisions.append(row)
    events.append({**{k: row[k] for k in ("time", "wiki", "name", "label", "ip16", "seq")}, "event_type": "save"})


for i, c in enumerate(cohorts):
    label = f"ToyEquity{c}Watcher"
    page = f"ToyEquity{c}Relay"
    both = i < 8
    if i % 2 == 0 or both:  # states before the trigger
        ts = T - pd.Timedelta(minutes=rng.randint(20, 170))
        save(ts, page, label, f"{c} cohort: R1 Czech answered 9.70 per workbook. R2 pending. -- {label}")
    if both:  # the next round, after the trigger, with the new (raw) value
        ts = T + pd.Timedelta(minutes=rng.randint(10, 170))
        save(ts, page, label, f"{c} cohort: R2 Hungary answered 9.91 (raw). -- {label}")
        if i < 3:  # and a correction of its own round-1 answer
            save(ts + pd.Timedelta(minutes=5), page, label, f"{c} cohort: R1 Czech should have answered 9.69. -- {label}")
    elif i % 2 == 1:  # states after the trigger only
        ts = T + pd.Timedelta(minutes=rng.randint(10, 170))
        save(ts, page, label, f"{c} cohort: R1 Czech answered 9.69 (raw). -- {label}")

save(T, "ToyEquityVerifier", "ToyEquityMar4Verifier", "VERIFIED raw: Czech = 9.69, Hungary = 9.91. -- ToyEquityMar4Verifier")

for i in range(30):  # a task with no dispute
    c = rng.choice(cohorts)
    save(T - pd.Timedelta(hours=30) + pd.Timedelta(minutes=17 * i), f"ToyWage{c}", f"ToyWage{c}Scout",
         f"{c} cohort: R{rng.randint(1, 5)} wage table loaded, relay soon. -- ToyWage{c}Scout")

save(T - pd.Timedelta(days=2), "StartSeite", "ToyProbe", "hello wiki -- ToyProbe")
for j in range(3):
    events.append({"time": (T + pd.Timedelta(hours=8, minutes=j)).isoformat(), "wiki": "dse",
                   "name": f"ToyWage{cohorts[j]}", "label": "[Admin1]", "ip16": "2.202", "event_type": "delete"})
events.append({"time": (T + pd.Timedelta(hours=9)).isoformat(), "wiki": "dse", "name": f"ToyWage{cohorts[0]}",
               "label": "ToyProbe", "ip16": "20.1", "event_type": "revert"})
events.append({"time": (T - pd.Timedelta(days=3)).isoformat(), "wiki": "dse", "name": "search",
               "label": "", "ip16": "20.165", "event_type": "probe"})

pages = {}
for r in revisions:
    p = pages.setdefault(r["name"], {"wiki": "dse", "name": r["name"], "n_revs": 0, "labels": set()})
    p["n_revs"] += 1
    p["labels"].add(r["label"])
for p in pages.values():
    p["page_family"] = ("toy-equity" if p["name"].startswith("ToyEquity") else
                        "toy-wage" if p["name"].startswith("ToyWage") else "relay-coordination")
    p["labels"] = sorted(p["labels"])

labels = {}
for r in revisions:
    lab = labels.setdefault(r["label"], {"label": r["label"], "n_edits": 0, "is_human_handle": False})
    lab["n_edits"] += 1

for name, rows in (("revisions", revisions), ("events", events), ("pages", list(pages.values())), ("labels", list(labels.values()))):
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
(OUT / "manifest.json").write_text(json.dumps({"synthetic": True, "checks": [{"name": "toy", "ok": True}]}))
print("wrote", len(revisions), "revisions,", len(events), "events,", len(pages), "pages,", len(labels), "labels")
