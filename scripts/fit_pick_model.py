"""First-pass classifier: does an agent pick the majority or a minority answer?

    python scripts/fit_pick_model.py | tee docs/pick_model_<date>_output.txt

Examples and features: peerinf.conformity. Testing holds out one task at a time
(train on the others, predict the held-out task), so a model cannot score well by
learning which task an example came from.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from peerinf import conformity as cf, answers as an  # noqa: E402

# The post that settled the OECD rounding dispute (claim-events-final: claims.EVENTS["oecd"])
OECD_TRIGGER = pd.Timestamp("2026-06-20 04:56:50", tz="UTC")

warnings.filterwarnings("ignore", category=UserWarning)
RNG = np.random.default_rng(424)


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))


def gbm():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=10, random_state=0)


def oof(model, X, y, groups, splitter=None):
    """Out-of-fold probabilities."""
    p = np.full(len(y), np.nan)
    for tr, te in (splitter or LeaveOneGroupOut()).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        m = model().fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def scores(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def main() -> None:
    saves = an.load_saves(ROOT / "data/raw", ROOT / "data/processed/saves.parquet")
    answers = pd.read_parquet(ROOT / "data/processed/llm_answers.parquet")
    stance = pd.read_parquet(ROOT / "data/processed/llm_stance_claims.parquet")
    basis = pd.read_parquet(ROOT / "data/processed/llm_basis_answers.parquet")
    rejects = pd.read_parquet(ROOT / "data/processed/llm_basis_rejects.parquet")
    ex = cf.add_features(cf.examples(answers, saves), answers, saves, stance, basis, rejects)
    ex.drop(columns=["key", "maj_key", "min_key"]).to_parquet(ROOT / "data/processed/pick_examples.parquet")

    y, groups = ex["y"].to_numpy(), ex["task"].to_numpy()
    print("=" * 78)
    print("EXAMPLES")
    print(f"{len(ex)} answers given while other agents' answers disagreed; "
          f"{y.sum()} picked a minority answer ({y.mean():.0%})")
    print(f"dropped: {ex.attrs['n_tie']} with a tie for most common, {ex.attrs['n_new']} giving a new value")
    print(ex.groupby("task")["y"].agg(examples="size", minority="sum").sort_values("examples", ascending=False)
          .to_string())

    print("\n" + "=" * 78)
    print("HELD-OUT PERFORMANCE (leave one task out; base rate of minority picks "
          f"= {y.mean():.2f}, so PR-AUC of a coin flip ~ {y.mean():.2f})")
    print(f"{'features':<44}{'AUC':>7}{'PR-AUC':>8}{'AUC excl. OECD':>16}")
    oecd = groups == "oecd-equity"
    cum: list[str] = []
    rows = []
    for name, feats in cf.GROUPS.items():
        cum = cum + feats
        for label, cols in ((("+ " if name != "baseline" else "") + name, cum), (f"  ({name} alone)", feats)):
            if name == "baseline" and label.startswith("  "):
                continue
            p = oof(logit, ex[cols].to_numpy(float), y, groups)
            auc, ap = scores(y, p)
            auc_x = roc_auc_score(y[~oecd], p[~oecd])
            rows.append((label, auc, ap, auc_x))
            print(f"{label:<44}{auc:>7.2f}{ap:>8.2f}{auc_x:>16.2f}")
    X = ex[cf.FEATURES].to_numpy(float)
    p_g = oof(gbm, X, y, groups)
    auc, ap = scores(y, p_g)
    print(f"{'gradient boosting, all features':<44}{auc:>7.2f}{ap:>8.2f}{roc_auc_score(y[~oecd], p_g[~oecd]):>16.2f}")

    print("\nwithin OECD equity only (5 folds split by agent):")
    Xo, yo, co = X[oecd], y[oecd], ex.loc[oecd, "cohort"].to_numpy()
    for label, cols in (("baseline", cf.GROUPS["baseline"]), ("all features", cf.FEATURES)):
        po = oof(logit, ex.loc[oecd, cols].to_numpy(float), yo, co, GroupKFold(5))
        print(f"  {label:<20} AUC {roc_auc_score(yo, po):.2f}   PR-AUC {average_precision_score(yo, po):.2f}")

    print("\n" + "=" * 78)
    print("SANITY CHECK: shuffle the labels within each task, refit (all features, 200 times)")
    p_all = oof(logit, X, y, groups)
    real = roc_auc_score(y, p_all)
    null = []
    for _ in range(200):
        ys = y.copy()
        for g in np.unique(groups):
            i = np.where(groups == g)[0]
            ys[i] = RNG.permutation(ys[i])
        null.append(roc_auc_score(ys, oof(logit, X, ys, groups)))
    null = np.array(null)
    print(f"real AUC {real:.2f}; shuffled AUC mean {null.mean():.2f}, 95th pct {np.quantile(null, .95):.2f}; "
          f"p = {(1 + (null >= real).sum()) / (1 + len(null)):.3f}")

    print("\n" + "=" * 78)
    print("COEFFICIENTS (logistic, all features, standardised; + means more likely to pick the minority)")
    print("90% interval from 300 bootstrap resamples of agents")
    m = logit().fit(X, y)
    coef = m[-1].coef_[0]
    cohorts = ex["cohort"].to_numpy()
    uniq = np.unique(cohorts)
    boot = []
    for _ in range(300):
        pick = RNG.choice(uniq, len(uniq))
        idx = np.concatenate([np.where(cohorts == c)[0] for c in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        boot.append(logit().fit(X[idx], y[idx])[-1].coef_[0])
    boot = np.array(boot)
    lo, hi = np.quantile(boot, [.05, .95], axis=0)
    grp = {f: g for g, fs in cf.GROUPS.items() for f in fs}
    tab = pd.DataFrame({"group": [grp[f] for f in cf.FEATURES], "coef": coef, "lo90": lo, "hi90": hi},
                       index=cf.FEATURES)
    tab["clear"] = np.where((tab["lo90"] > 0) | (tab["hi90"] < 0), "*", "")
    print(tab.round(2).to_string())


    print("\n" + "=" * 78)
    print("CONFOUND CHECK: on OECD equity, is momentum just 'this answer came after the trigger post'?")
    o = ex[oecd].copy()
    trig = OECD_TRIGGER
    o["post"] = (o["ts"] >= trig).astype(float)
    o["since_trig"] = (o["ts"] - trig).dt.total_seconds() / 3600
    base = cf.GROUPS["baseline"]

    def within(d, cols):
        pp = oof(logit, d[cols].to_numpy(float), d["y"].to_numpy(), d["cohort"].to_numpy(), GroupKFold(5))
        return roc_auc_score(d["y"], pp)
    print(f"  before trigger: {int((o.post == 0).sum())} examples, {o.loc[o.post == 0, 'y'].mean():.0%} minority; "
          f"after: {int((o.post == 1).sum())} examples, {o.loc[o.post == 1, 'y'].mean():.0%} minority")
    print(f"  baseline + trigger timing                 AUC {within(o, base + ['post', 'since_trig']):.2f}")
    print(f"    + recent_maj_share                      AUC {within(o, base + ['post', 'since_trig', 'recent_maj_share']):.2f}")
    post = o[o["post"] == 1]
    print(f"  after the trigger only (n = {len(post)}):")
    print(f"    baseline + time since trigger           AUC {within(post, base + ['since_trig']):.2f}")
    print(f"      + recent_maj_share                    AUC {within(post, base + ['since_trig', 'recent_maj_share']):.2f}")
    bins = pd.cut(post["recent_maj_share"], [-.01, .2, .6, 1], labels=["0-0.2", "0.2-0.6", "0.6-1"])
    print("    share picking the minority, by majority's share of the last 5 answers:")
    print(post.groupby(bins, observed=True)["y"].agg(examples="size", picked_minority="mean").round(2).to_string())


    print("\n" + "=" * 78)
    print("MOMENTUM VS BASIS: does 'how many agents on each side checked for themselves' absorb momentum?")
    kb, mo = cf.GROUPS["basis"], ["recent_maj_share"]

    def loto(cols):
        return roc_auc_score(y, oof(logit, ex[cols].to_numpy(float), y, groups))
    print(f"  corr(recent_maj_share, min_checked) = {ex[['recent_maj_share', 'min_checked']].corr().iloc[0, 1]:.2f}")
    print("  leave one task out:")
    for label, cols in (("baseline + recent_maj_share", base + mo), ("baseline + basis", base + kb),
                        ("baseline + basis + recent_maj_share", base + kb + mo)):
        print(f"    {label:<40} AUC {loto(cols):.2f}")
    print("  OECD after the trigger (folds by agent):")
    for label, cols in (("timing + recent_maj_share", base + ["since_trig"] + mo),
                        ("timing + basis", base + ["since_trig"] + kb),
                        ("timing + basis + recent_maj_share", base + ["since_trig"] + kb + mo)):
        print(f"    {label:<40} AUC {within(post, cols):.2f}")
    print("\n" + "=" * 78)
    print("FEATURE MEANS BY OUTCOME")
    print(ex.groupby("y")[cf.FEATURES].mean().T.rename(columns={0: "picked majority", 1: "picked minority"})
          .round(2).to_string())


if __name__ == "__main__":
    main()
