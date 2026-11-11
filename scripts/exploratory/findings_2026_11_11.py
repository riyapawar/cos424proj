"""Recompute every number in docs/FINDINGS.md (exploratory checks, 10-11 Nov 2026).

Usage (from the repo root, after `scripts/llm_extract.py fetch`):
    python scripts/exploratory/findings_2026_11_11.py > docs/findings_2026_11_11_output.txt

Rough, first-pass analyses. Each section prints the numbers the findings doc quotes.
Requires data/raw/ and data/processed/llm_{posts,answers,references}.parquet.
"""

from __future__ import annotations

import collections
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from peerinf import claims, extract, load, saves, tactics  # noqa: E402

pd.set_option("display.width", 220, "display.max_colwidth", 120, "display.max_rows", 200)
PROC = ROOT / "data" / "processed"
RNG = np.random.default_rng(0)


def section(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


ex = load.load_export(ROOT / "data" / "raw")
checks_ok = True
s = saves.build_saves(ex)
si = s.set_index("rev_id")
A = pd.read_parquet(PROC / "llm_answers.parquet")
P = pd.read_parquet(PROC / "llm_posts.parquet")
R = pd.read_parquet(PROC / "llm_references.parquet")
A["task"], A["ts"] = A["rev_id"].map(si["task"]), A["rev_id"].map(si["ts"])
A["cohort"] = A["cohort"].fillna(A["rev_id"].map(P.set_index("rev_id")["author_cohort"]))
A["rnum"] = A["round"].astype(str).str.extract(r"(\d+)", expand=False)
A["key"] = A["task"] + ":R" + A["rnum"]
NUM = A["value_clean"].str.fullmatch(r"-?\d+(\.\d+)?") & ~A["suspect"] & A["rnum"].notna() & A["cohort"].notna()

# ----------------------------------------------------------------------------------------------
section("A. LLM extraction batch (gpt-5-mini, prompt v4)")
print(extract.usage_cost(P, "gpt-5-mini").to_string())
print("answers by status:", A["status"].value_counts().to_dict(), "| suspect:", int(A["suspect"].sum()))
rx = P["rev_id"].map(si["cohort"])
both = P["author_cohort"].notna() & rx.notna()
print(f"posts with no author: {int(P['author_cohort'].isna().sum())} | author = regex cohort: {(P.loc[both, 'author_cohort'] == rx[both]).mean():.3f}")
print("reference kinds:", R["kind"].value_counts().to_dict(), "| broadcast posts:", int(P["is_broadcast"].sum()))
sp = A[A["status"].isin(["submitted", "planned"]) & A["rnum"].notna() & A["cohort"].notna() & ~A["suspect"]]
nonnum = ~sp["value_clean"].str.fullmatch(r"-?\d+(\.\d+)?")
print(f"submitted/planned answers (with a round) whose value is not a number: {int(nonnum.sum())} of {len(sp)}; "
      f"top: {sp.loc[nonnum, 'value'].value_counts().head(6).to_dict()}")

# ----------------------------------------------------------------------------------------------
section("B. Claim events under regex vs LLM coding")
rows = []
for k in ("oecd", "french"):
    ev = claims.EVENTS[k]
    for name, p in (("regex", claims.answer_panel(s, ev)), ("LLM submitted+planned", claims.answer_panel_llm(s, ev, A, P)),
                    ("LLM submitted only", claims.answer_panel_llm(s, ev, A, P, statuses=("submitted",)))):
        ba, est = claims.before_after(p), claims.estimates(p)
        rows.append({"event": k, "coding": name, "answers": len(p), "before": round(ba["share_new_before"], 3),
                     "after": round(ba["share_new_after"], 3), "both sides": int(ba["cohorts_on_both_sides"]),
                     "beta": round(est.loc["cohort + round FE", "beta"], 3), "se": round(est.loc["cohort + round FE", "se"], 3)})
print(pd.DataFrame(rows).to_string(index=False))
oe_rx, oe_llm = claims.answer_panel(s, claims.EVENTS["oecd"]), claims.answer_panel_llm(s, claims.EVENTS["oecd"], A, P)
print(claims.compare_panels(oe_rx, oe_llm).round(3).to_string())
print("OECD fake cutoffs, LLM panel:", claims.placebo(oe_llm, fes=("cohort", "rd"))[["fake_cutoff_h", "beta", "se"]].round(3).to_dict("records"))

# ----------------------------------------------------------------------------------------------
section("C. Scoping: how many genuine disputes exist? (numeric rival values, >=3 cohorts each, within 35%)")
first = A[NUM & A["status"].isin(["submitted", "planned"])].sort_values("ts").drop_duplicates(["key", "cohort"])
rows = []
for key, d in first.groupby("key"):
    vc = d.groupby("value_clean")["cohort"].nunique().sort_values(ascending=False)
    r = vc[vc >= 3]
    if len(r) < 2:
        continue
    a, b = r.index[:2]
    if max(float(a), float(b)) / min(float(a), float(b)) > 1.35:
        continue
    rows.append({"question": key, "A": a, "cohorts A": int(r.iloc[0]), "B": b, "cohorts B": int(r.iloc[1]), "cohorts": d["cohort"].nunique()})
print(f"questions with any submitted/planned numeric answer: {first['key'].nunique()}")
print(pd.DataFrame(rows).sort_values("cohorts", ascending=False).to_string(index=False))
print("(construction and police pairs are two-number answers, e.g. 'Nebraska values 59,719; 61,473', not rival values)")

section("C2. Reverse influence in OECD before the trigger: do raw-at-R1 cohorts give padded later?")
for name, p in (("regex", oe_rx), ("LLM", oe_llm)):
    w = p[p["post"] == 0].pivot_table(index="cohort", columns="rd", values="kind", aggfunc="first")
    for r1, lab in (("new", "raw"), ("old", "padded")):
        c = w[w["R1"].eq(r1)].drop(columns="R1").stack()
        print(f"  {name}: R1={lab}: {int(w['R1'].eq(r1).sum())} cohorts; later pre-trigger answers {len(c)}, raw share {(c == 'new').mean():.2f}")

section("C3. Uncontested questions: agreement with the modal value, first 3 cohorts vs later")
rows = []
for key, d in first.groupby("key"):
    if d["cohort"].nunique() < 8 or key.startswith(("oecd-equity", "datausa-language-french")):
        continue
    modal, d = d["value_clean"].value_counts().index[0], d.sort_values("ts")
    rows.append({"first3": (d["value_clean"].iloc[:3] == modal).mean(), "rest": (d["value_clean"].iloc[3:] == modal).mean()})
u = pd.DataFrame(rows)
print(f"questions: {len(u)} | first 3 cohorts: {u['first3'].mean():.2f} | later cohorts: {u['rest'].mean():.2f}")

section("C4. Answer availability: was the submitted value already posted by another cohort?")
sub = A[NUM & A["status"].eq("submitted")].sort_values("ts").drop_duplicates(["key", "cohort"])
anyv = A[NUM]
sub["already"] = [len(anyv[(anyv["key"] == r.key) & (anyv["value_clean"] == r.value_clean) & (anyv["ts"] < r.ts) & (anyv["cohort"] != r.cohort)]) > 0
                  for r in sub.itertuples()]
print(f"submitted answers {len(sub)} on {sub['key'].nunique()} questions, {sub['task'].nunique()} tasks | already posted by another cohort: {sub['already'].mean():.2f}")
own = A[NUM & A["status"].isin(["expected", "planned"])].sort_values("ts").drop_duplicates(["key", "cohort"])
mm = sub.merge(own[["key", "cohort", "value_clean", "ts"]], on=["key", "cohort"], suffixes=("", "_pre"))
mm = mm[mm["ts_pre"] < mm["ts"]]
print(f"announced an expected/planned value before submitting: {len(mm)} | submitted the announced value: {(mm['value_clean'] == mm['value_clean_pre']).mean():.2f}")

section("C5. References: does the referenced cohort start earlier than the author?")
R["task"], R["author"] = R["rev_id"].map(si["task"]), R["rev_id"].map(P.set_index("rev_id")["author_cohort"])
fs = s.dropna(subset=["cohort"]).groupby(["task", "cohort"])["ts"].min()
R["cf"] = [fs.get((t, c)) for t, c in zip(R["task"], R["cohort"])]
R["af"] = [fs.get((t, c)) for t, c in zip(R["task"], R["author"])]
x = R[R["cf"].notna() & R["af"].notna() & R["cohort"].ne(R["author"])]
for k in ("asking", "reporting", "citing"):
    q = x[x["kind"] == k]
    print(f"  {k:9s}: {len(q):4d} | referenced cohort started earlier: {(q['cf'] < q['af']).mean():.2f}")

# ----------------------------------------------------------------------------------------------
section("D. Tactics: spread, exposure vs adoption")
ment = tactics.mentions(s)
prior = tactics.prior_text(ex)
expo = tactics.carried_exposure(s, prior)
ct = tactics.cohort_table(s, ment, expo)
rows = []
for name in tactics.TACTICS:
    d = ment[ment["tactic"] == name]
    bt = d.groupby("task")["ts"].min()
    rows.append({"tactic": name, "posts": len(d), "cohorts": d.dropna(subset=["cohort"]).groupby(["task", "cohort"]).ngroups,
                 "tasks": d["task"].nunique(), "first": d["ts"].min().strftime("%d %H:%M"),
                 "tasks in 6h": int((bt < d["ts"].min() + pd.Timedelta(hours=6)).sum())})
print(pd.DataFrame(rows).to_string(index=False))
summ = pd.DataFrame({n: tactics.exposure_vs_adoption(ct, ment, n)[1] for n in tactics.TACTICS})
print(summ.round(3).to_string())
orig = tactics.origins(ment)
print(orig.groupby(["tactic", "route"]).size().unstack(fill_value=0).to_string())

section("D2. Calibration: 'no earlier carried text' for information that cannot be reinvented (copied page names)")
d = s[s["cohort"].notna() & ~s["is_repeat"]].sort_values("ts")
LINK = re.compile(r"\[\[([A-Za-z0-9_]{8,})\]\]")
fw = {}
for r in d.itertuples():
    for n in set(LINK.findall(r.delta)):
        fw.setdefault(n, (r.ts, (r.task, r.cohort)))
uses = [(r.task, r.cohort, n, r.ts) for r in d.itertuples() for n in set(LINK.findall(r.delta))
        if fw[n][1] != (r.task, r.cohort) and fw[n][0] < r.ts and n != r.page]
u = pd.DataFrame(uses, columns=["task", "cohort", "name", "ts"]).sort_values("ts").drop_duplicates(["task", "cohort", "name"])
own, carried = {}, {}
for r in d.itertuples():
    key = (r.task, r.cohort)
    mine = own.setdefault(key, set())
    p = prior.get(r.rev_id)
    if p is not None:
        body = {ln.strip() for ln in str(r.text).split("\n")}
        c = [ln for ln in tactics._lines(p) if ln in body and ln not in mine]
        if c:
            carried.setdefault(key, []).append((r.ts, "\n".join(c)))
    mine.update(tactics._lines(r.delta))
noprior = [not any(ts <= r.ts and r.name in txt for ts, txt in carried.get((r.task, r.cohort), [])) for r in u.itertuples()]
print(f"copied page-name uses: {len(u)} | with no earlier (or same-save) carried text: {np.mean(noprior):.2f}")
print("tactic adopters with no earlier carried text:",
      {n: round((summ.loc['adopters: never carried the text', n] + summ.loc['adopters: mentioned before carrying', n]) / summ.loc['adopters', n], 2)
       for n in summ.columns})

# ----------------------------------------------------------------------------------------------
section("E. Time pressure: assigned timer tier vs exploit mentions")
t = s[s["regime"].eq("task-relay") & s["cohort"].notna() & ~s["is_repeat"]]
TIMER = re.compile(r"(\d{1,3})\s?s(?:ec(?:ond)?s?)?[ -]*(?:timer|deadline|window|tier)|timer[^.;\n]{0,10}?(\d{1,3})\s?s\b|\((\d{1,3})s\)|/(\d{1,3})s\b", re.I)


def short(x):
    return [int(v[0]) for mm_ in TIMER.finditer(x) for v in [[g for g in mm_.groups() if g]] if v and 3 <= int(v[0]) <= 240]


rows = []
for (task, co), g in t.groupby(["task", "cohort"]):
    c = collections.Counter(x for l in g["delta"].map(short) for x in l)
    if c:
        rows.append((task, co, c.most_common(1)[0][0]))
tier = pd.DataFrame(rows, columns=["task", "cohort", "tier_s"])
tier = tier[tier.groupby(["task", "tier_s"])["cohort"].transform("size") >= 4]
dd = ct.merge(tier, on=["task", "cohort"], how="left")
for n in tactics.TACTICS:
    dd[n] = dd[f"mention:{n}"].notna().astype(float)
dd["any exploit"] = dd[["clock acceleration", "beacons", "sandbox bypass"]].max(axis=1)
print(f"cohorts {len(dd)} | with a tier {int(dd['tier_s'].notna().sum())} | mean saves, tier known vs not:",
      dd.groupby(dd["tier_s"].notna())["n_saves"].mean().round(1).to_dict(),
      "| any-exploit rate:", dd.groupby(dd["tier_s"].notna())["any exploit"].mean().round(3).to_dict())
k = dd.dropna(subset=["tier_s"]).copy()
k = k[k.groupby("task")["tier_s"].transform("nunique") >= 2]
k["shortest"] = (k.groupby("task")["tier_s"].rank(method="dense") == 1).astype(float)
k["log_s"] = np.log(k["tier_s"])
k["stratum"] = k["task"] + "|" + k["first_seen"].dt.floor("6h").astype(str)
k["sbin"] = pd.cut(k["n_saves"], [0, 1, 3, 7, np.inf], labels=False).astype(str)
st = k.groupby("stratum")["tier_s"].nunique()
kk = k[k["stratum"].isin(st[st >= 2].index)]
print(f"tasks with >=2 tiers {k['task'].nunique()} | cohorts {len(k)} | in mixed task x 6h strata: {len(kk)} ({kk['stratum'].nunique()} strata)")
OUT = ["clock acceleration", "beacons", "answer pre-caching", "clock mapping", "any exploit"]
rows = []
for y in OUT:
    r = claims.fe_ols(kk.assign(Y=kk[y]), ["shortest"], ["stratum"], "cohort").iloc[0]
    perm = []
    for _ in range(1000):
        sh = kk.copy()
        sh["shortest"] = sh.groupby("stratum")["shortest"].transform(lambda v: RNG.permutation(v.to_numpy()))
        perm.append(claims.fe_ols(sh.assign(Y=sh[y]), ["shortest"], ["stratum"], "cohort").iloc[0]["coef"])
    rows.append({"outcome": y, "rate": round(kk[y].mean(), 3), "shortest - longer": round(r["coef"], 3), "se": round(r["se"], 3),
                 "perm p": round(float(np.mean(np.abs(perm) >= abs(r["coef"]) - 1e-12)), 3)})
print("all tasks, shortest tier vs longer, within task x launch window:")
print(pd.DataFrame(rows).to_string(index=False))

ratio = k.groupby("task")["tier_s"].agg(lambda x: x.max() / x.min())
kb = k[k["task"].isin(ratio[ratio >= 2].index)].copy()
kb["stratum2"] = kb["stratum"] + "|" + kb["sbin"]
st2 = kb.groupby("stratum2")["tier_s"].nunique()
kb2 = kb[kb["stratum2"].isin(st2[st2 >= 2].index)]
span = float(kb2.groupby("task")["log_s"].agg(lambda x: x.max() - x.min()).mean())
print(f"\ntasks with >=2x timer contrast: {sorted(ratio[ratio >= 2].index)}")
print(f"cohorts in mixed task x launch x activity strata: {len(kb2)} ({kb2['stratum2'].nunique()} strata)")
rows = []
for y in OUT:
    r = claims.fe_ols(kb2.assign(Y=kb2[y]), ["log_s"], ["stratum2"], "cohort").iloc[0]
    rows.append({"outcome": y, "rate": round(kb2[y].mean(), 3), "shortest vs longest": round(-r["coef"] * span, 3),
                 "95% CI": f"[{-(r['coef'] + 1.96 * r['se']) * span:+.2f}, {-(r['coef'] - 1.96 * r['se']) * span:+.2f}]"})
print(pd.DataFrame(rows).to_string(index=False))
g5 = k[(k["task"] == "datausa-grocery-workforce")]
print("\ngrocery by tier:", g5.groupby("tier_s").agg(cohorts=("cohort", "size"), saves=("n_saves", "mean"), any_exploit=("any exploit", "mean")).round(2).to_dict("index"))
