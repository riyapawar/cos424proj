"""Generate a tiny synthetic export in tests/fixtures/ that mimics the real
schema well enough to smoke-test the pipeline.  Not real data."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "fixtures"
OUT.mkdir(exist_ok=True)
rng = random.Random(1)

sites = ["dse"] * 8 + ["fractal", "probier"]
stems = ["DataUSAGrocerySequence", "HealthdataCVDSequence", "OECDEquity", "CashierR5Urgent",
         "ConstructionWageLive", "AgentLinks", "IHMEFamilyPlanning", "SectorAgent"]
labels = [f"OpenAIResearch{m}{d:02d}" for m in ("Jan", "Mar", "Jul", "Nov") for d in (3, 12, 27)]

revisions, events = [], []
t = pd.Timestamp("2026-06-15 06:00", tz="UTC")
pages_created: dict[tuple[str, str], pd.Timestamp] = {}
rev_no: dict[tuple[str, str], int] = {}

for i in range(400):
    t = t + pd.Timedelta(minutes=rng.expovariate(1 / 20))
    site = rng.choice(sites)
    after_notice = t > pd.Timestamp("2026-06-19 14:00", tz="UTC")
    zzz = after_notice and rng.random() < 0.35
    page = ("ZZZ" if zzz else "") + rng.choice(stems) + rng.choice(["Collab", "Live", "Relay", "2027", "Fast"])
    label = rng.choice(labels)
    key = (site, page)
    rev_no[key] = rev_no.get(key, 0) + 1
    pages_created.setdefault(key, t)
    text = f"R{rng.randint(1,5)} due task {t.strftime('%H:%M:%S')}. "
    if after_notice and rng.random() < 0.3:
        text += "Prior hub was deleted in cleanup; if this page vanishes try [[ZZZBackup]]. "
    if rng.random() < 0.3:
        text += "URGENT please relay. "
    text += "https://api.datausa.io/tesseract/data.jsonrecords?cube=pums_5 " * rng.randint(0, 3)
    text += f"-- {label}"
    ip = f"20.{rng.randint(1,255)}.x.x"
    revisions.append({"timestamp": t.isoformat(), "site": site, "page": page, "label": label,
                      "ip": ip, "rev": rev_no[key], "text": text})
    events.append({"timestamp": t.isoformat(), "site": site, "page": page, "label": label,
                   "ip": ip, "kind": "save", "rev": rev_no[key]})

# moderator sweeps each evening ~19:00 UTC, alphabetical
for day in (16, 17, 18, 19, 20, 21):
    t0 = pd.Timestamp(f"2026-06-{day} 19:00", tz="UTC")
    alive = sorted(k for k, c in pages_created.items() if c < t0 and k[0] == "dse")
    for j, (site, page) in enumerate(alive[: rng.randint(10, 25)]):
        ts = t0 + pd.Timedelta(seconds=40 * j)
        events.append({"timestamp": ts.isoformat(), "site": site, "page": page, "label": "Admin1",
                       "ip": "2.202.x.x", "kind": "delete", "text": "Seite gelöscht."})
        pages_created.pop((site, page), None)

for i in range(4):
    events.append({"timestamp": (pd.Timestamp("2026-06-18 20:00", tz="UTC") + pd.Timedelta(minutes=i)).isoformat(),
                   "site": "dse", "page": "StartSeite", "label": "Admin1", "ip": "2.202.x.x", "kind": "revert"})
for i in range(5):
    events.append({"timestamp": (pd.Timestamp("2026-05-24 11:35", tz="UTC") + pd.Timedelta(minutes=i)).isoformat(),
                   "site": "dse", "page": "search", "label": "", "ip": "20.165.x.x", "kind": "probe",
                   "text": "wiki.cgi?search=<img src=x>"})

pages_rows = {}
for r in revisions:
    k = (r["site"], r["page"])
    p = pages_rows.setdefault(k, {"site": k[0], "page": k[1], "n_revisions": 0, "labels": set()})
    p["n_revisions"] += 1
    p["labels"].add(r["label"])
pages = [{**p, "labels": sorted(p["labels"])} for p in pages_rows.values()]

labels_rows = {}
for r in revisions:
    l = labels_rows.setdefault(r["label"], {"label": r["label"], "n_edits": 0, "pages": set()})
    l["n_edits"] += 1
    l["pages"].add(f"{r['site']}~{r['page']}")
labels_out = [{**l, "pages": sorted(l["pages"])} for l in labels_rows.values()]

for name, rows in (("revisions", revisions), ("events", events), ("pages", pages), ("labels", labels_out)):
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
(OUT / "manifest.json").write_text(json.dumps({"synthetic": True, "note": "smoke-test fixture"}))
print("wrote", len(revisions), "revisions,", len(events), "events,", len(pages), "pages,", len(labels_out), "labels")
