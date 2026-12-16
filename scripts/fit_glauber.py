"""Majority-vs-minority picks as a Glauber / Ising update rule, following El et al. (2026), "Physics of Agents".

    python scripts/fit_glauber.py | tee docs/glauber_2026_11_15_output.txt

Models (all logistic; field block standardised and lightly penalised, couplings raw and unpenalised):
    persistence          A's previous answer to the question (no fit)
    interaction-free     field only: q_age, agent_writes, prev_own
    mean-field           field + beta * mean neighbour spin (all holders)
    one coupling         field + beta * sum of neighbour spins
    checked split        field + beta_checked * sum over checked holders + beta_unchecked * sum over unchecked
each with all holders as neighbours, and again with only holders A could have seen.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from peerinf import conformity as cf, glauber as gl, answers as an  # noqa: E402

RNG = np.random.default_rng(424)
F = gl.FIELD
MODELS = {
    "interaction-free":              (F, []),
    "mean-field (all holders)":      (F, ["mean_all"]),
    "one coupling (all holders)":    (F, ["sum_all"]),
    "checked split (all holders)":   (F, ["sum_all_chk", "sum_all_unchk"]),
    "one coupling (seen holders)":   (F, ["sum_seen"]),
    "checked split (seen holders)":  (F, ["sum_seen_chk", "sum_seen_unchk"]),
    "checked split + precision":     (F + ["min_more_precise"], ["sum_all_chk", "sum_all_unchk"]),
    "precision only":                (F + ["min_more_precise"], []),
}


def oof(d, y, groups, field, coup):
    p = np.full(len(y), np.nan)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        p[te] = gl.Glauber(field, coup).fit(d[tr], y[tr]).predict(d[te])
    return p


def kfold_by(d, y, groups, field, coup, k=5):
    uniq = RNG.permutation(np.unique(groups))
    fold = {g: i % k for i, g in enumerate(uniq)}
    return oof(d, y, np.array([fold[g] for g in groups]), field, coup)


def report(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p), balanced_accuracy_score(y, p > 0.5)


def main() -> None:
    P = ROOT / "data/processed"
    saves = an.load_saves(ROOT / "data/raw", P / "saves.parquet")
    answers = pd.read_parquet(P / "llm_answers.parquet")
    basis = pd.read_parquet(P / "llm_basis_answers.parquet")
    stance = pd.read_parquet(P / "llm_stance_claims.parquet")
    rejects = pd.read_parquet(P / "llm_basis_rejects.parquet")
    raw = cf.examples(answers, saves)
    ex = cf.add_features(raw, answers, saves, stance, basis, rejects)
    d = pd.concat([ex, gl.spins(ex, answers, saves, basis, raw[["rev_id", "cohort", "q", "maj_key", "min_key", "key"]])],
                  axis=1)
    d.drop(columns=["key", "maj_key", "min_key"]).to_parquet(P / "glauber_examples.parquet")
    y, task = d["y"].to_numpy(), d["task"].to_numpy()
    oecd = task == "oecd-equity"

    print("=" * 84)
    print(f"{len(d)} examples, {y.sum()} minority picks. Neighbours per example: all holders {d.n_all.mean():.1f} "
          f"on average, holders A could have seen {d.n_seen.mean():.1f} ({(d.n_seen == 0).mean():.0%} have none)")

    print("\n" + "=" * 84)
    print("HELD-OUT PREDICTION")
    print(f"{'model':<34}{'leave one task out':>28}{'OECD, folds by agent':>24}")
    print(f"{'':<34}{'AUC':>8}{'PR-AUC':>9}{'bal.acc':>9}{'AUC':>12}{'bal.acc':>10}")
    pers = np.where(d["prev_own"] < 0, 1.0, np.where(d["prev_own"] > 0, 0.0, 0.5))
    a, ap, ba = report(y, pers)
    ao, _, bo = report(y[oecd], pers[oecd])
    print(f"{'persistence (no fit)':<34}{a:>8.2f}{ap:>9.2f}{ba:>9.2f}{ao:>12.2f}{bo:>10.2f}")
    for name, (field, coup) in MODELS.items():
        a, ap, ba = report(y, oof(d, y, task, field, coup))
        po = kfold_by(d[oecd].reset_index(drop=True), y[oecd], d.loc[oecd, "cohort"].to_numpy(), field, coup)
        ao, _, bo = report(y[oecd], po)
        print(f"{name:<34}{a:>8.2f}{ap:>9.2f}{ba:>9.2f}{ao:>12.2f}{bo:>10.2f}")

    print("\n" + "=" * 84)
    print("COUPLINGS (fit on all examples; per neighbour, on the logit scale)")
    print("90% interval from 500 bootstrap resamples of agents. A positive coupling means a neighbour")
    print("holding the minority pushes A toward the minority (and one holding the majority, toward the majority).")
    cohorts = d["cohort"].to_numpy()
    uniq = np.unique(cohorts)
    idx_of = {c: np.where(cohorts == c)[0] for c in uniq}
    for name in ("one coupling (all holders)", "checked split (all holders)", "checked split + precision",
                 "checked split (seen holders)"):
        field, coup = MODELS[name]
        est = gl.Glauber(field, coup).fit(d, y).coef()[coup]
        boots = []
        for _ in range(500):
            idx = np.concatenate([idx_of[c] for c in RNG.choice(uniq, len(uniq))])
            if len(np.unique(y[idx])) == 2:
                boots.append(gl.Glauber(field, coup).fit(d.iloc[idx], y[idx]).coef()[coup].to_numpy())
        boots = np.array(boots)
        lo, hi = np.quantile(boots, [.05, .95], axis=0)
        print(f"\n  {name}")
        for i, c in enumerate(coup):
            print(f"    {c:<18} {est[c]:+.3f}   [{lo[i]:+.3f}, {hi[i]:+.3f}]")
        if len(coup) == 2:
            diff = boots[:, 0] - boots[:, 1]
            print(f"    checked - unchecked  {est.iloc[0] - est.iloc[1]:+.3f}   [{np.quantile(diff, .05):+.3f}, "
                  f"{np.quantile(diff, .95):+.3f}]   share of resamples > 0: {(diff > 0).mean():.0%}")

    print("\n" + "=" * 84)
    print("LABEL-BIAS CHECK (paper appendix C.2): is the checked side just the more precise one?")
    print("min_more_precise = +1 when the minority answer has more decimals than the majority (after parsing,")
    print("so 9.69 vs 9.7), -1 when fewer, 0 when equal.")
    print(pd.crosstab(d["min_more_precise"], d["y"].map({0: "picked majority", 1: "picked minority"})).to_string())
    sub = d[d["min_more_precise"] == 1]
    net = sub["n_chk_min"] - sub["n_chk_maj"]
    print(f"\n  within examples where the minority is the more precise answer (n = {len(sub)}, "
          f"{int(sub.y.sum())} minority picks):")
    print(f"    AUC of (checked minority holders - checked majority holders): {roc_auc_score(sub.y, net):.2f}")
    print(sub.assign(net=pd.cut(net, [-99, -1, 0, 2, 99], labels=["<0", "0", "1-2", ">2"]))
          .groupby("net", observed=True)["y"].agg(examples="size", picked_minority="mean").round(2).to_string())
    print(f"  tasks in this subset: {sub.task.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
