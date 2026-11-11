"""Does direct observation move answers more than inference? (stance batch, 11 Nov 2026)

Usage (repo root, after `scripts/llm_stance.py fetch`):
    python scripts/exploratory/persuasion_test_2026_11_11.py

Rules, fixed before the stance results were seen:
  events   posts arguing FOR a value (stance 'for') that differs from the majority of other cohorts'
           first answers to that question in the previous 12 h (>= 3 prior answers). Each value counts
           once per evidence type, at its first such post.
  outcome  share of other cohorts' first answers (submitted/planned, from the answer extraction) that
           match the value: in the window after the post vs. the 12 h before.
  window   up to 6 h, cut at the next contrarian 'for' post for the same value with a different
           evidence type (so a later post's effect is not credited to an earlier one).
  rounds   the round written in the post; else the round whose answers include the value, if unique.

Fixes added AFTER the first run (both versions are printed; see docs/FINDINGS.md section 9):
  (a)+(c) a value's round is the round where >= 80 % of the cohorts giving it gave it, overriding the round the
      post wrote (posts listing every round's values were all filed under one round, and the OECD trigger,
      which names no rounds, was dropped because 9.69 also appears in a few misattributed answers);
  (b) only values that at least two cohorts actually gave as answers to that question count (full-precision
      raw numbers such as 9.694057 can never match a submitted answer).
"""

import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from peerinf import load, saves  # noqa: E402

pd.set_option("display.width", 230, "display.max_colwidth", 170, "display.max_rows", 200)
PROC = ROOT / "data" / "processed"
s = saves.build_saves(load.load_export(ROOT / "data" / "raw"))
si = s.set_index("rev_id")
SP = pd.read_parquet(PROC / "llm_stance_posts.parquet")
C = pd.read_parquet(PROC / "llm_stance_claims.parquet")
A = pd.read_parquet(PROC / "llm_answers.parquet")
P = pd.read_parquet(PROC / "llm_posts.parquet").set_index("rev_id")
NUM = r"-?\d+(\.\d+)?"

# ---- other cohorts' answers (from the answer extraction): first submitted/planned value per cohort x question
A["task"], A["ts"] = A["rev_id"].map(si["task"]), A["rev_id"].map(si["ts"])
A["cohort"] = A["cohort"].fillna(A["rev_id"].map(P["author_cohort"]))
A["rnum"] = A["round"].astype(str).str.extract(r"(\d+)", expand=False)
A = A[A["value_clean"].str.fullmatch(NUM) & ~A["suspect"] & A["rnum"].notna() & A["cohort"].notna()]
A["key"] = A["task"] + ":R" + A["rnum"]
given = A[A["status"].isin(["submitted", "planned"])].sort_values("ts").drop_duplicates(["key", "cohort"])
values_by_round = given.groupby(["task", "value_clean"])["rnum"].agg(lambda x: sorted(set(x)))

# ---- stance claims, with question keys
C["task"], C["ts"], C["author"] = C["rev_id"].map(si["task"]), C["rev_id"].map(si["ts"]), C["rev_id"].map(P["author_cohort"])
C = C[C["value_clean"].str.fullmatch(NUM)].copy()
C["rnum"] = C["round"].astype(str).str.extract(r"(\d+)", expand=False)
miss = C["rnum"].isna()
C.loc[miss, "rnum"] = [(lambda r: r[0] if isinstance(r, list) and len(r) == 1 else None)(values_by_round.get((t, v)))
                       for t, v in zip(C.loc[miss, "task"], C.loc[miss, "value_clean"])]
C_all = C.copy()
C = C.dropna(subset=["rnum"])
C["key"] = C["task"] + ":R" + C["rnum"]

print("=" * 100, "\n0. The stance batch")
print(f"posts {len(SP)} | failed {int((~SP['ok']).sum())} | numeric claims with a question {len(C)}")
print("claims by stance:", C["stance"].value_counts().to_dict())
print("'for' claims by evidence:", C.loc[C["stance"] == "for", "evidence"].value_counts().to_dict())
req = SP[SP["requests_evidence"] == True]  # noqa: E712
req = req.assign(task=req["rev_id"].map(si["task"]))
print(f"posts asking for evidence: {len(req)} | by kind: {req['requested_evidence'].value_counts().to_dict()}")
print("asking for live observation, top tasks:", req[req["requested_evidence"] == "live_observation"]["task"].value_counts().head(6).to_dict())

# ---- events
fors_all = C[C["stance"] == "for"].sort_values("ts")
W, MAXW = pd.Timedelta(hours=12), pd.Timedelta(hours=6)
live_values = given.groupby(["key", "value_clean"])["cohort"].nunique()


def events(fors):
    rows = []
    for r in fors.drop_duplicates(["key", "value_clean", "evidence"]).itertuples():
        g = given[(given["key"] == r.key) & (given["cohort"] != r.cohort) & (given["cohort"] != r.author)]
        pre = g[(g["ts"] < r.ts) & (g["ts"] >= r.ts - W)]
        if len(pre) < 3:
            continue
        majority = pre["value_clean"].value_counts().index[0]
        if majority == r.value_clean:
            continue
        later = fors[(fors["key"] == r.key) & (fors["value_clean"] == r.value_clean) & (fors["ts"] > r.ts) & (fors["evidence"] != r.evidence)]
        end = min(r.ts + MAXW, later["ts"].min()) if len(later) else r.ts + MAXW
        post = g[(g["ts"] > r.ts) & (g["ts"] <= end)]
        rows.append({"key": r.key, "value": r.value_clean, "evidence": r.evidence, "time": r.ts, "cohort": r.cohort, "rev_id": r.rev_id,
                     "majority_before": majority, "n_before": len(pre), "n_after": len(post), "window_h": (end - r.ts).total_seconds() / 3600,
                     "share_before": (pre["value_clean"] == r.value_clean).mean(),
                     "share_after": (post["value_clean"] == r.value_clean).mean() if len(post) else np.nan})
    ev = pd.DataFrame(rows)
    ev["shift"] = ev["share_after"] - ev["share_before"]
    return ev


def summarise(ev, label):
    ok = ev[ev["n_after"] >= 3]
    print("=" * 100, f"\n1. {label}: contrarian posts by evidence type (>= 3 answers before and after)")
    print(f"contrarian 'for' posts: {len(ev)} | with >= 3 answers in the window after: {len(ok)} "
          f"({ok['key'].nunique()} questions, {ok['key'].str.split(':').str[0].nunique()} tasks)")
    print(ok.groupby("evidence").agg(events=("shift", "size"), questions=("key", "nunique"), share_before=("share_before", "mean"),
                                     share_after=("share_after", "mean"), mean_shift=("shift", "mean"),
                                     moved_30pts=("shift", lambda x: int((x >= 0.30).sum()))).round(2).to_string())
    groups = {"observation (live or faithful replication)": ["live_observation", "faithful_replication"],
              "inference (data/code, synthetic, reasoning, none)": ["data_or_code", "synthetic", "reasoning", "none"],
              "peer report": ["peer_report"]}
    for name, kinds in groups.items():
        x = ok[ok["evidence"].isin(kinds)]
        print(f"  {name}: {len(x)} events, mean shift {x['shift'].mean():+.2f}, moved >= 30 pts: {int((x['shift'] >= 0.3).sum())}")
    return ok


ok_v1 = summarise(events(fors_all), "As specified")

# fixes (a) and (b)
C2 = C_all.copy()
# (c) a value's round is the round where >= 80 % of the cohorts giving it gave it (9.69 -> R1), since a few
#     answers are misattributed to other rounds; added after the trigger post was found to be dropped
rcount = given.groupby(["task", "value_clean", "rnum"])["cohort"].nunique()
share = rcount / rcount.groupby(level=[0, 1]).transform("sum")
dominant = share[share >= 0.8].reset_index().set_index(["task", "value_clean"])["rnum"]
dom = pd.Series([dominant.get((tk, v)) for tk, v in zip(C2["task"], C2["value_clean"])], index=C2.index)
C2["rnum"] = dom.fillna(C2["rnum"])
C2["key"] = C2["task"] + ":R" + C2["rnum"].astype(str)
fors_fixed = C2[C2["stance"] == "for"].sort_values("ts")
fors_fixed = fors_fixed[[live_values.get((k, v), 0) >= 2 for k, v in zip(fors_fixed["key"], fors_fixed["value_clean"])]]
ok = summarise(events(fors_fixed), "With round and live-value fixes (a)-(c)")

# a simple check on the difference: shuffle evidence labels across events
obs_k, inf_k = ["live_observation", "faithful_replication"], ["data_or_code", "synthetic", "reasoning", "none"]
oi = ok[ok["evidence"].isin(obs_k + inf_k)].copy()
oi["obs"] = oi["evidence"].isin(obs_k)
real = oi.loc[oi["obs"], "shift"].mean() - oi.loc[~oi["obs"], "shift"].mean()
rng = np.random.default_rng(0)
perm = [(lambda o: oi["shift"][o].mean() - oi["shift"][~o].mean())(rng.permutation(oi["obs"].to_numpy())) for _ in range(5000)]
print(f"\nobservation minus inference, mean shift: {real:+.2f} | label-shuffle p (two-sided, 5,000): "
      f"{np.mean(np.abs(perm) >= abs(real) - 1e-12):.3f} | events {int(oi['obs'].sum())} vs {int((~oi['obs']).sum())}")

print("=" * 100, "\n2. With fixes: every contrarian post with >= 3 answers after, in time order")
for r in ok.sort_values("time").itertuples():
    w = si.loc[r.rev_id, "words"]
    m = re.search(re.escape(r.value), w.replace(",", ""))
    pos = m.start() if m else 0
    print(f"[{r.time:%d %H:%M}] {r.key} | {r.evidence:20s} | {r.value} vs majority {r.majority_before} | "
          f"{r.share_before:.2f} -> {r.share_after:.2f} (n {r.n_before}/{r.n_after}, window {r.window_h:.1f} h) | {r.cohort}")
    print("      " + re.sub(r"\s+", " ", w.replace(",", "")[max(0, pos - 160):pos + 110]))
