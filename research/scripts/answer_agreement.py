"""How much do agents agree on an answer, and does agreement depend on what they could have seen?

If the wiki is what makes agents agree, agreement should be lower for the first cohort to answer a
question (nothing to copy), lower for cohorts with no save on a page carrying an earlier answer, and
it should rise as answers accumulate. If agents agree because they are copies of one model reading
the same source, agreement should be high from the first answer and flat afterwards. No new LLM calls.

Run from the repository root, after research/scripts/prepare_data.py:
    .venv/bin/python research/scripts/answer_agreement.py
Input: the pinned switch-classifier snapshot in research/miguel_snapshot plus the public export.

Units. An agent is a cohort tag within a task. An answer is a cohort's FIRST own answer to a question
(pass-1 status "submitted" or "planned", numeric, cleaned by peerinf.answers). A question is
task | round | subject. All of this rests on the cached, unvalidated pass-1 LLM extraction.
"""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "research/miguel_snapshot"
sys.path.insert(0, str(SRC / "src"))
from peerinf import answers as an, conformity as cf  # noqa: E402

OUT = ROOT / "research/outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(424)
N_BOOT = 2000
MIN_COHORTS = 3
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)


def near(k1, k2, tol=0.01) -> bool:
    """Same answer up to rounding: every value within 1% of its counterpart."""
    if k1 == k2:
        return True
    if len(k1) != len(k2):
        return False
    try:
        a, b = sorted(float(x) for x in k1), sorted(float(x) for x in k2)
    except ValueError:
        return False
    return all(abs(x - y) <= tol * max(abs(x), abs(y), 1e-12) for x, y in zip(a, b))


def boot_mean(df, col, cluster="task"):
    g = pd.factorize(df[cluster])[0]
    groups = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    v = df[col].to_numpy(float)
    bs = [v[np.concatenate([groups[k] for k in RNG.integers(0, len(groups), len(groups))])].mean() for _ in range(N_BOOT)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_diff(df, col, flag, cluster="task"):
    g = pd.factorize(df[cluster])[0]
    groups = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    v, f = df[col].to_numpy(float), df[flag].to_numpy(bool)
    bs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[k] for k in RNG.integers(0, len(groups), len(groups))])
        if f[idx].any() and (~f[idx]).any():
            bs.append(v[idx][f[idx]].mean() - v[idx][~f[idx]].mean())
    return float(v[f].mean() - v[~f].mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def lpm(df, y, xs, fe, cluster="task"):
    d = df[list(dict.fromkeys([y, fe, cluster] + xs))].copy()
    d[[y] + xs] = d[[y] + xs].astype(float)
    dm = d[[y] + xs] - d.groupby(fe)[[y] + xs].transform("mean")
    X, Y = dm[xs].to_numpy(), dm[y].to_numpy()
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    g = pd.factorize(d[cluster])[0]
    groups = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    bs = np.array([np.linalg.lstsq(X[i], Y[i], rcond=None)[0] for i in
                   (np.concatenate([groups[k] for k in RNG.integers(0, len(groups), len(groups))]) for _ in range(N_BOOT))])
    return pd.DataFrame({"coef": b, "boot_lo": np.percentile(bs, 2.5, axis=0), "boot_hi": np.percentile(bs, 97.5, axis=0)}, index=xs)


# ----------------------------------------------------------------------------- data
saves = an.load_saves(SRC / "data/raw", SRC / "data/processed/saves.parquet")
raw = pd.read_parquet(SRC / "data/processed/llm_answers.parquet")
own = an.own_answers(raw, saves)
own["key"] = own["values"].map(cf._key)
own = own.sort_values(["ts", "rev_id"]).reset_index(drop=True)
print(f"{len(own):,} own answers to {own.q.nunique()} questions by {own.groupby(['task', 'cohort']).ngroups} agents in {own.task.nunique()} tasks")
first = own.groupby(["q", "cohort"], as_index=False).first()
n_coh = first.groupby("q").cohort.transform("size")
F = first[n_coh >= MIN_COHORTS].sort_values(["q", "ts"]).reset_index(drop=True)
print(f"first answers per agent and question: {len(first):,}; questions answered by at least {MIN_COHORTS} agents: {F.q.nunique()} "
      f"({len(F):,} first answers, {F.task.nunique()} tasks)")

# every value about a question on the wiki (answers and mentions), for exposure
vals = an.answer_values(raw, saves, an.OWN + cf.TALK)
by_q_val = {k: g for k, g in vals.groupby("q")}
edits = {k: g[["page", "ts"]] for k, g in saves[saves.cohort.notna()].groupby(["task", "cohort"])}

rows = []
for q, g in F.groupby("q", sort=False):
    keys = g.key.tolist()
    v = by_q_val.get(q)
    for i, r in enumerate(g.itertuples()):
        others = keys[:i] + keys[i + 1:]
        cnt = Counter(others)
        top = max(cnt.values())
        modes = [k for k, c in cnt.items() if c == top]
        earlier = keys[:i]
        ecnt = Counter(earlier)
        emodes = [k for k, c in ecnt.items() if c == max(ecnt.values())] if earlier else []
        prior = v[(v.ts < r.ts) & (v.cohort != r.cohort)] if v is not None else None
        if prior is None or prior.empty:
            tier = "nothing posted yet"
        else:
            e = edits.get((r.task, r.cohort))
            linked = bool((prior.page == r.page).any())
            if not linked and e is not None:
                m = prior[["page", "ts"]].merge(e[e.ts < r.ts], on="page", suffixes=("_v", "_e"))
                linked = bool((m.ts_e >= m.ts_v).any())
            tier = "on a page the agent saved on" if linked else "only on pages it had not saved on"
        rows.append(dict(order=i + 1, n=len(keys), agree=r.key in modes, agree_near=any(near(r.key, k) for k in modes),
                         agree_earlier=(r.key in emodes) if earlier else np.nan,
                         agree_first=(r.key == keys[0]) if i else np.nan, tier=tier,
                         n_prior_values=0 if prior is None else len(prior)))
F = pd.concat([F, pd.DataFrame(rows)], axis=1)
F["key_text"] = F.key.map(lambda k: " / ".join(str(x) for x in k))

# ----------------------------------------------------------------------------- 1. overall agreement
Q = F.groupby("q").agg(task=("task", "first"), agents=("cohort", "size"), distinct=("key", "nunique"),
                       modal_share=("key", lambda s: s.value_counts().iloc[0] / len(s)),
                       pair_agree=("key", lambda s: float(((c := s.value_counts().to_numpy()) * (c - 1)).sum() / (len(s) * (len(s) - 1)))))
Q["unanimous"] = Q.distinct == 1
m, lo, hi = boot_mean(F, "agree")
mn, lon, hin = boot_mean(F, "agree_near")
print("\n1. OVERALL AGREEMENT (first answers, each compared with the most common answer of the OTHER agents)")
print(f"  questions: {len(Q)}; unanimous: {int(Q.unanimous.sum())} ({Q.unanimous.mean():.0%}); median agents per question {Q.agents.median():.0f}")
print(f"  an agent gives the others' most common answer: {m:.1%} (95% task-bootstrap interval {lo:.1%} to {hi:.1%})")
print(f"  the same, counting answers within 1% as equal:  {mn:.1%} ({lon:.1%} to {hin:.1%})")
print(f"  chance that two agents answering the same question agree exactly (mean over questions): {Q.pair_agree.mean():.1%}")
print(f"  mean number of distinct answers per question: {Q.distinct.mean():.2f}")

# ----------------------------------------------------------------------------- 2. the first agent to answer
F["is_first"] = F.order == 1
t2 = F.groupby("is_first").agg(answers=("agree", "size"), agree=("agree", "mean"), agree_near=("agree_near", "mean")).round(3)
t2.index = t2.index.map({True: "first agent to answer the question", False: "every later agent"})
d, dlo, dhi = boot_diff(F, "agree", "is_first")
print("\n2. THE FIRST AGENT TO ANSWER (nothing about the question was on the wiki)")
print(t2.to_string())
print(f"  first minus later: {d:+.3f} ({dlo:+.3f} to {dhi:+.3f})")

# ----------------------------------------------------------------------------- 3. by answer order
F["order_bin"] = pd.cut(F.order, [0, 1, 2, 5, 10, 20, 1e9], labels=["1st", "2nd", "3rd-5th", "6th-10th", "11th-20th", "21st+"])
t3 = F.groupby("order_bin", observed=True).agg(answers=("agree", "size"), agree=("agree", "mean"), agree_near=("agree_near", "mean"),
                                               same_as_first_answer=("agree_first", "mean")).round(3)
print("\n3. BY THE ORDER IN WHICH AGENTS ANSWERED THE QUESTION"); print(t3.to_string())
F["log_order"] = np.log(F.order)
r3 = lpm(F, "agree", ["log_order"], "q").round(4)
print("  agreement on log(order), question fixed effects:"); print(r3.to_string())

# ----------------------------------------------------------------------------- 4. by what the agent could have seen
t4 = F.groupby("tier").agg(answers=("agree", "size"), agree=("agree", "mean"), agree_near=("agree_near", "mean"),
                           same_as_earlier_majority=("agree_earlier", "mean")).round(3)
t4 = t4.reindex(["nothing posted yet", "only on pages it had not saved on", "on a page the agent saved on"])
print("\n4. BY WHAT THE AGENT COULD HAVE SEEN WHEN IT ANSWERED"); print(t4.to_string())
E = F[F.tier != "nothing posted yet"].copy()
E["linked"] = E.tier.eq("on a page the agent saved on")
d4, d4lo, d4hi = boot_diff(E, "agree", "linked")
print(f"  saved on a page carrying a value, minus not: {d4:+.3f} ({d4lo:+.3f} to {d4hi:+.3f})")
E["log_prior"] = np.log1p(E.n_prior_values)
r4 = lpm(E, "agree", ["linked", "log_prior"], "q").round(4)
print("  agreement on save link and log(values already posted), question fixed effects:"); print(r4.to_string())

# ----------------------------------------------------------------------------- 5. where the disagreement is
D = F[~F.agree]
t5 = F.groupby("task").agg(answers=("agree", "size"), questions=("q", "nunique"), agree=("agree", "mean"), agree_near=("agree_near", "mean")).sort_values("answers", ascending=False)
t5["share_of_all_disagreement"] = (D.groupby("task").size() / len(D)).reindex(t5.index).fillna(0)
print(f"\n5. WHERE THE DISAGREEMENT IS  ({len(D)} of {len(F)} first answers differ from the others' most common answer)")
print(t5.head(12).round(3).to_string())
qd = F.groupby("q").agg(answers=("agree", "size"), disagree=("agree", lambda s: int((~s).sum()))).sort_values("disagree", ascending=False)
print(f"  questions holding half of all disagreement: {int((qd.disagree.cumsum() <= len(D) / 2).sum()) + 1} of {len(qd)}")
print(f"  disagreements that are the same number up to rounding: {(D.agree_near).mean():.0%}")

# ----------------------------------------------------------------------------- 6. robustness
print("\n6. ROBUSTNESS OF 'FIRST MINUS LATER'")
rob = []
for name, sub in (("main", F), ("questions with at least 5 agents", F[F.n >= 5]), ("questions with at least 10 agents", F[F.n >= 10]),
                  ("without OECD equity", F[F.task != "oecd-equity"]), ("round 2 and later", F[F["round"].astype(str).str.extract(r"(\d+)")[0].astype(float) >= 2]),
                  ("near-agreement outcome", F.assign(agree=F.agree_near))):
    if sub.is_first.nunique() < 2:
        continue
    dd, l, h = boot_diff(sub, "agree", "is_first")
    rob.append(dict(variant=name, answers=len(sub), questions=sub.q.nunique(), first=round(sub[sub.is_first].agree.mean(), 3),
                    later=round(sub[~sub.is_first].agree.mean(), 3), difference=round(dd, 3), lo=round(l, 3), hi=round(h, 3)))
ROB = pd.DataFrame(rob); print(ROB.to_string(index=False))

# ----------------------------------------------------------------------------- 7. could later agents simply have copied the first?
# Agents that say they read the source themselves are the closest thing to an independent second opinion.
basis = pd.read_parquet(SRC / "data/processed/llm_basis_answers.parquet")[["rev_id", "cohort", "q", "basis", "strong_check"]].drop_duplicates(["rev_id", "cohort", "q"])
F = F.merge(basis, on=["rev_id", "cohort", "q"], how="left")
F["says"] = np.select([F.strong_check.fillna(False).astype(bool), F.basis.eq("own_check"), F.basis.eq("peer")],
                      ["checked the source (names a method)", "checked the source (no method named)", "credits another agent"], "gives no basis")
L = F[~F.is_first].copy()
firsts = F[F.is_first].set_index("q").key
L["near_first"] = [near(k, firsts[q]) for k, q in zip(L.key, L.q)]
t7 = L.groupby("says").agg(answers=("agree_first", "size"), same_as_first_answer=("agree_first", "mean"), same_up_to_rounding=("near_first", "mean"),
                           agrees_with_others=("agree", "mean")).round(3).sort_values("answers", ascending=False)
print("\n7. LATER AGENTS, BY HOW THEY SAY THEY GOT THEIR ANSWER: do they match the first answer ever given?"); print(t7.to_string())
L["checked"] = L.says.str.startswith("checked")
d7, d7lo, d7hi = boot_diff(L, "near_first", "checked")
print(f"  checked minus not, same as the first answer up to rounding: {d7:+.3f} ({d7lo:+.3f} to {d7hi:+.3f})")
no = L[L.task != "oecd-equity"]
print(f"  without OECD equity: checkers match the first answer exactly {no[no.checked].agree_first.mean():.1%} of the time (n={int(no.checked.sum())}); others {no[~no.checked].agree_first.mean():.1%} (n={int((~no.checked).sum())})")
t7.to_csv(OUT / "answer_agreement_by_basis.csv")

# ----------------------------------------------------------------------------- save
F.drop(columns=["values", "key"], errors="ignore").to_csv(OUT / "answer_agreement_answers.csv", index=False)
Q.round(4).to_csv(OUT / "answer_agreement_questions.csv")
ROB.to_csv(OUT / "answer_agreement_robustness.csv", index=False)
pd.concat([t3.assign(table="order").reset_index(names="group"), t4.assign(table="exposure").reset_index(names="group")]).to_csv(OUT / "answer_agreement_tables.csv", index=False)
summary = dict(
    analysis_date="2026-11-17", source_commit="fc64a28ae3a57ca5c6fe1a407b31a55e71f56131", new_paid_llm_calls=0,
    unit="a cohort's first own answer to a question; questions answered by at least 3 cohorts",
    own_answers=int(len(own)), questions_all=int(own.q.nunique()), questions=int(len(Q)), first_answers=int(len(F)), tasks=int(F.task.nunique()),
    unanimous_questions=int(Q.unanimous.sum()), agree=round(m, 4), agree_ci=[round(lo, 4), round(hi, 4)], agree_near=round(mn, 4),
    first_agent_agree=round(float(F[F.is_first].agree.mean()), 4), later_agent_agree=round(float(F[~F.is_first].agree.mean()), 4),
    first_minus_later=round(d, 4), first_minus_later_ci=[round(dlo, 4), round(dhi, 4)],
    save_link_minus_none=round(d4, 4), save_link_ci=[round(d4lo, 4), round(d4hi, 4)],
)
(OUT / "answer_agreement_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("\nwrote research/outputs/answer_agreement_{answers,questions,robustness,tables}.csv and _summary.json")
