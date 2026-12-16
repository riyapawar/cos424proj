"""Fitting and testing the pick models, moved out of notebooks 04 and 05 unchanged.

``conformity`` builds the examples and features and ``glauber`` defines the pull model.
This module holds the steps the notebooks ran on top of them: held-out prediction, the
feature-group ladder, the shuffle test, the weights with resampled ranges, and the pull
tables.

All ranges are from resampling agents (cohort tags) with replacement. The default is the
middle 90%, as in the original notebooks; pass ``level=0.95`` for a 95% range.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import conformity, glauber

SEED = 424
TRIGGER_TS = pd.Timestamp("2026-06-20 04:56:50", tz="UTC")   # the OECD trigger post


def _quantiles(level: float) -> list[float]:
    return [(1 - level) / 2, 1 - (1 - level) / 2]


# --------------------------------------------------------------------------
# Logistic regression (notebook 04)
# --------------------------------------------------------------------------

def logit():
    """Standardise the features, then fit a lightly penalised logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))


def held_out_predictions(model, X, y, groups, splitter=None):
    """Each example's predicted probability, from a model trained without its group (task, by default)."""
    p = np.full(len(y), np.nan)
    for train, test in (splitter or LeaveOneGroupOut()).split(X, y, groups):
        if len(np.unique(y[train])) < 2:          # only one class to learn from: predict the base rate
            p[test] = y[train].mean()
            continue
        p[test] = model().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return p


def score(ex: pd.DataFrame, cols: list[str], model=logit) -> tuple[float, float]:
    """AUC and PR-AUC with one task held out at a time."""
    y, task = ex["y"].to_numpy(), ex["task"].to_numpy()
    p = held_out_predictions(model, ex[cols].to_numpy(float), y, task)
    return roc_auc_score(y, p), average_precision_score(y, p)


def within(d: pd.DataFrame, cols: list[str]) -> float:
    """AUC within one set of examples, holding out agents (5 groups)."""
    p = held_out_predictions(logit, d[cols].to_numpy(float), d["y"].to_numpy(), d["cohort"].to_numpy(), GroupKFold(5))
    return roc_auc_score(d["y"], p)


def feature_ladder(ex: pd.DataFrame) -> pd.DataFrame:
    """Held-out AUC as feature groups are added in order, and for each group alone."""
    rows, cum = [], []
    for name, feats in conformity.GROUPS.items():
        cum = cum + feats
        auc, ap = score(ex, cum)
        rows.append({"group": name, "AUC (cumulative)": auc, "PR-AUC (cumulative)": ap,
                     "AUC (group alone)": score(ex, feats)[0]})
    return pd.DataFrame(rows).set_index("group")


def momentum_vs_basis(ex: pd.DataFrame) -> pd.DataFrame:
    """Held-out AUC for momentum, basis and both, across tasks and inside OECD after the trigger post."""
    base, kb, mo = conformity.GROUPS["baseline"], conformity.GROUPS["basis"], ["recent_maj_share"]
    after = ex[(ex["task"] == "oecd-equity") & (ex["ts"] >= TRIGGER_TS)].copy()
    after["since_trig"] = (after["ts"] - TRIGGER_TS).dt.total_seconds() / 3600
    rows = []
    for label, cols in [("momentum", mo), ("basis", kb), ("basis + momentum", kb + mo)]:
        rows.append({"features (plus baseline)": label, "held-out tasks": score(ex, base + cols)[0],
                     "OECD after trigger, held-out agents": within(after, base + ["since_trig"] + cols)})
    return pd.DataFrame(rows).set_index("features (plus baseline)")


def shuffle_test(ex: pd.DataFrame, cols: list[str] | None = None, n: int = 200, seed: int = SEED) -> dict:
    """Real held-out AUC against the AUC with labels shuffled within each task."""
    cols = cols or conformity.FEATURES
    rng = np.random.default_rng(seed)
    X, y, task = ex[cols].to_numpy(float), ex["y"].to_numpy(), ex["task"].to_numpy()
    real = roc_auc_score(y, held_out_predictions(logit, X, y, task))
    shuffled = []
    for _ in range(n):
        ys = y.copy()
        for t in np.unique(task):
            i = np.where(task == t)[0]
            ys[i] = rng.permutation(ys[i])
        shuffled.append(roc_auc_score(ys, held_out_predictions(logit, X, ys, task)))
    shuffled = np.array(shuffled)
    return {"real": real, "shuffled": shuffled, "p": (1 + (shuffled >= real).sum()) / (1 + n)}


def weights(ex: pd.DataFrame, n_boot: int = 300, level: float = 0.90, seed: int = SEED) -> pd.DataFrame:
    """Standardised weights on all features, with ranges from resampling agents."""
    rng = np.random.default_rng(seed)
    X, y = ex[conformity.FEATURES].to_numpy(float), ex["y"].to_numpy()
    coef = logit().fit(X, y)[-1].coef_[0]
    cohorts = ex["cohort"].to_numpy()
    agents = np.unique(cohorts)
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate([np.where(cohorts == c)[0] for c in rng.choice(agents, len(agents))])
        if len(np.unique(y[idx])) == 2:
            boot.append(logit().fit(X[idx], y[idx])[-1].coef_[0])
    lo, hi = np.quantile(np.array(boot), _quantiles(level), axis=0)
    out = pd.DataFrame({"group": [g for g, fs in conformity.GROUPS.items() for _ in fs],
                        "weight": coef, "low": lo, "high": hi}, index=conformity.FEATURES)
    out["range excludes 0"] = (lo > 0) | (hi < 0)
    return out


# --------------------------------------------------------------------------
# Pull model (notebook 05)
# --------------------------------------------------------------------------

F = glauber.FIELD
MODELS = {
    "no pull":                    (F, []),
    "average pull":               (F, ["mean_all"]),
    "one pull":                   (F, ["sum_all"]),
    "split pull":                 (F, ["sum_all_chk", "sum_all_unchk"]),
    "one pull (seen holders)":    (F, ["sum_seen"]),
    "split pull (seen holders)":  (F, ["sum_seen_chk", "sum_seen_unchk"]),
    "split pull + precision":     (F + ["min_more_precise"], ["sum_all_chk", "sum_all_unchk"]),
    "precision only":             (F + ["min_more_precise"], []),
}
SPLIT = ["sum_all_chk", "sum_all_unchk"]


def pull_data(llm_answers, saves, stance, basis, rejects) -> pd.DataFrame:
    """Examples with features, the pull sums, and what the picking agent said about its own answer."""
    raw = conformity.examples(llm_answers, saves)
    ex = conformity.add_features(raw, llm_answers, saves, stance, basis, rejects)
    keys = raw[["rev_id", "cohort", "q", "maj_key", "min_key", "key"]]
    d = pd.concat([ex, glauber.spins(ex, llm_answers, saves, basis, keys)], axis=1)
    focal = basis.drop_duplicates(["rev_id", "cohort", "q"])[["rev_id", "cohort", "q", "basis", "strong_check"]]
    d = d.merge(focal, on=["rev_id", "cohort", "q"], how="left")
    d["focal_checked"] = d["strong_check"].astype("boolean").fillna(False).astype(bool)
    d["focal_claims_check"] = d["basis"].eq("own_check")
    d["hours_since_trigger"] = (d["ts"] - TRIGGER_TS).dt.total_seconds() / 3600
    return d


def _held_out(data, y, groups, field, pulls):
    p = np.full(len(y), np.nan)
    for g in np.unique(groups):
        test = groups == g
        if len(np.unique(y[~test])) < 2:
            p[test] = y[~test].mean()
            continue
        p[test] = glauber.Glauber(field, pulls).fit(data[~test], y[~test]).predict(data[test])
    return p


def _scores(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p), balanced_accuracy_score(y, p > 0.5)


def pull_scores(d: pd.DataFrame, seed: int = SEED, k: int = 5) -> pd.DataFrame:
    """Held-out scores of each pull model: tasks held out, and agents held out inside OECD."""
    rng = np.random.default_rng(seed)
    y, task = d["y"].to_numpy(), d["task"].to_numpy()
    oecd = task == "oecd-equity"
    d_oecd = d[oecd].reset_index(drop=True)
    agents = d_oecd["cohort"].to_numpy()
    repeat = np.where(d["prev_own"] < 0, 1.0, np.where(d["prev_own"] > 0, 0.0, 0.5))
    rows = [("repeat yourself", *_scores(y, repeat), np.nan, *_scores(y[oecd], repeat[oecd])[::2])]
    for name, (field, pulls) in MODELS.items():
        order = rng.permutation(np.unique(agents))
        fold = {a: i % k for i, a in enumerate(order)}
        p_task = _held_out(d, y, task, field, pulls)
        p_oecd = _held_out(d_oecd, y[oecd], np.array([fold[a] for a in agents]), field, pulls)
        unseen = roc_auc_score(y[oecd], p_task[oecd])      # OECD scored by the model trained on the other tasks
        rows.append((name, *_scores(y, p_task), unseen, *_scores(y[oecd], p_oecd)[::2]))
    cols = ["model", "AUC", "PR-AUC", "balanced acc.", "OECD unseen in training: AUC", "OECD: AUC", "OECD: balanced acc."]
    return pd.DataFrame(rows, columns=cols).set_index("model")


def pull_table(data: pd.DataFrame, field: list[str] = F, pulls: list[str] = SPLIT, n_boot: int = 500,
               level: float = 0.90, seed: int = SEED) -> pd.DataFrame:
    """Pull of one agent of each kind (log-odds), with a range from resampling agents."""
    rng = np.random.default_rng(seed)
    data = data.reset_index(drop=True)
    y = data["y"].to_numpy()
    est = glauber.Glauber(field, pulls).fit(data, y).coef()[pulls]
    agent_of = data["cohort"].to_numpy()
    rows_of = {a: np.where(agent_of == a)[0] for a in np.unique(agent_of)}
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[a] for a in rng.choice(list(rows_of), len(rows_of))])
        if len(np.unique(y[idx])) == 2:
            boots.append(glauber.Glauber(field, pulls).fit(data.iloc[idx], y[idx]).coef()[pulls].to_numpy())
    boots = np.array(boots)
    lo, hi = np.quantile(boots, _quantiles(level), axis=0)
    out = pd.DataFrame({"pull": est.to_numpy(), "low": lo, "high": hi, "odds multiplier": np.exp(est.to_numpy())}, index=pulls)
    if len(pulls) > 1:
        out.attrs["first_beats_second"] = float((boots[:, 0] > boots[:, 1]).mean())
    return out


def pull_by_picker(d: pd.DataFrame, level: float = 0.90, n_boot: int = 500) -> pd.DataFrame:
    """The split pull, re-estimated on picking agents that did not themselves say they checked."""
    groups = {"everyone": d, "did not make a strong check": d[~d["focal_checked"]],
              "did not claim any check": d[~d["focal_claims_check"]]}
    rows = []
    for name, sub in groups.items():
        t = pull_table(sub, level=level, n_boot=n_boot)
        rows.append({"picking agents": name, "examples": len(sub), "minority picks": int(sub["y"].sum()),
                     "checked": t.loc["sum_all_chk", "pull"], "checked low": t.loc["sum_all_chk", "low"],
                     "checked high": t.loc["sum_all_chk", "high"], "not checked": t.loc["sum_all_unchk", "pull"],
                     "not checked low": t.loc["sum_all_unchk", "low"], "not checked high": t.loc["sum_all_unchk", "high"]})
    return pd.DataFrame(rows).set_index("picking agents")


def checked_within_precision(d: pd.DataFrame) -> pd.DataFrame:
    """Where the minority answer is the more precise one: minority picks by the net number of checked agents."""
    sub = d[d["min_more_precise"] == 1]
    net = sub["n_chk_min"] - sub["n_chk_maj"]
    bins = pd.cut(net, [-99, -1, 0, 2, 99], labels=["fewer on the minority side", "equal",
                                                    "1 or 2 more on the minority side", "3+ more on the minority side"])
    out = sub.groupby(bins, observed=True)["y"].agg(examples="size", share_picking_minority="mean")
    out.attrs.update({"examples": len(sub), "auc": float(roc_auc_score(sub["y"], net)),
                      "tasks": sub["task"].value_counts().to_dict()})
    return out


def picks_by_precision(d: pd.DataFrame) -> pd.DataFrame:
    """Majority and minority picks by whether the minority answer has more, equal or fewer decimals."""
    side = d["min_more_precise"].map({-1.0: "minority less precise", 0.0: "equal precision", 1.0: "minority more precise"})
    return pd.crosstab(side, d["y"].map({0: "picked majority", 1: "picked minority"}))


# The report's names for the pull models.
REPORT_NAMES = {
    "repeat yourself": "Own previous answer (no fitting)",
    "no pull": "Individual covariates only",
    "average pull": "+ majority share",
    "one pull": "+ unweighted conformity",
    "split pull": "+ verification-weighted influence",
    "one pull (seen holders)": "+ unweighted conformity, exposed peers",
    "split pull (seen holders)": "+ verification-weighted influence, exposed peers",
    "split pull + precision": "+ verification-weighted influence + precision",
    "precision only": "+ precision only",
}


def _coef_row(name: str, sub: pd.DataFrame, field: list[str], level: float, n_boot: int, seed: int) -> dict:
    t = pull_table(sub, field=field, level=level, n_boot=n_boot, seed=seed)
    c, u = t.loc["sum_all_chk"], t.loc["sum_all_unchk"]
    return {"sample": name, "examples": len(sub), "minority picks": int(sub["y"].sum()),
            "beta_V": c["pull"], "beta_V low": c["low"], "beta_V high": c["high"],
            "beta_U": u["pull"], "beta_U low": u["low"], "beta_U high": u["high"]}


def pull_robustness(d: pd.DataFrame, level: float = 0.95, n_boot: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """The two peer-influence coefficients re-estimated on subsamples (the report's robustness table).

    The last two rows keep OECD answers after the trigger post and add hours since the trigger
    post and one indicator per question to the individual covariates.
    """
    after = d[(d["task"] == "oecd-equity") & (d["ts"] >= TRIGGER_TS)].copy()
    q = pd.get_dummies(after["q"], prefix="q", drop_first=True).astype(float)
    after = pd.concat([after, q], axis=1)
    controls = F + ["hours_since_trigger"] + list(q.columns)
    samples = [
        ("All examples", d, F),
        ("Precision added as a covariate", d, F + ["min_more_precise"]),
        ("Agent did not report verification", d[~d["focal_checked"]], F),
        ("Agent claimed no check of any kind", d[~d["focal_claims_check"]], F),
        ("OECD after trigger, time and question controls", after, controls),
        ("same, agent did not report verification", after[~after["focal_checked"]], controls),
    ]
    return pd.DataFrame([_coef_row(n, sub, field, level, n_boot, seed) for n, sub, field in samples]).set_index("sample")


def pull_by_exposure(d: pd.DataFrame, level: float = 0.95, n_boot: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """Verifying and non-verifying peers each split by exposure.

    A peer is *exposed* when its answer was posted on a page the agent later edited (or the page
    the agent is saving). ``attrs`` holds the share of resamples where the exposed verifying
    coefficient is the larger of the two verifying ones, and how many examples have an exposed
    verifying peer.
    """
    d = d.copy()
    d["sum_unseen_chk"] = d["sum_all_chk"] - d["sum_seen_chk"]
    d["sum_unseen_unchk"] = d["sum_all_unchk"] - d["sum_seen_unchk"]
    pulls = ["sum_seen_chk", "sum_unseen_chk", "sum_seen_unchk", "sum_unseen_unchk"]
    t = pull_table(d, pulls=pulls, level=level, n_boot=n_boot, seed=seed)
    t.index = ["verifying, exposed", "verifying, not exposed", "non-verifying, exposed", "non-verifying, not exposed"]
    t.attrs["examples_with_exposed_verifying_peer"] = int((d["sum_seen_chk"] != 0).sum())
    return t


def gradient_boosting_score(ex: pd.DataFrame) -> tuple[float, float]:
    """Held-out AUC and PR-AUC of gradient boosting on all 17 features (the comparison in notebook 04)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    return score(ex, conformity.FEATURES, model=lambda: HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=10, random_state=0))


def first_minority_pick(d: pd.DataFrame, q: str = "oecd-equity|R2|hungary") -> pd.Series:
    """The first minority pick on one question: how many peers held each side and how many had verified."""
    r = d[(d["q"] == q) & (d["y"] == 1)].sort_values("ts").iloc[0]
    n_min = (r["n_all"] + r["sum_all"]) / 2
    return pd.Series({
        "time": r["ts"], "agent": r["cohort"], "peers holding an answer": int(r["n_all"]),
        "peers holding the majority": int(r["n_all"] - n_min), "of which verifying": int(r["n_chk_maj"]),
        "peers holding the minority": int(n_min), "of which verifying ": int(r["n_chk_min"]),
        "agent's previous answer": {1.0: "majority", -1.0: "minority", 0.0: "none"}[float(r["prev_own"])]})


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def plot_ladder(steps: pd.DataFrame):
    import matplotlib.pyplot as plt
    from . import viz
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = np.arange(len(steps))
    ax.plot(x, steps["AUC (cumulative)"], marker="o", ms=7, color=viz.MAJ, label="adding groups in order")
    ax.scatter(x, steps["AUC (group alone)"], s=40, color=viz.MIN, zorder=3, label="group alone")
    ax.axhline(0.5, color=viz.GREY, ls="--", lw=1)
    ax.text(len(steps) - 0.5, 0.51, "coin flip", color=viz.MUTED, ha="right", va="bottom")
    ax.set_xticks(x, ["baseline"] + [f"+ {g}" for g in steps.index[1:]], rotation=20)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUC (held-out tasks)")
    ax.set_title("What each group of features adds")
    ax.legend(loc="lower right")
    return fig


def plot_weights(w: pd.DataFrame, level: float = 0.90):
    import matplotlib.pyplot as plt
    from . import viz
    fig, ax = plt.subplots(figsize=(8, 5))
    yy = np.arange(len(w))[::-1]
    color = np.where(w["range excludes 0"], viz.MAJ, viz.GREY)
    ax.hlines(yy, w["low"], w["high"], color=color, lw=2)
    ax.scatter(w["weight"], yy, color=color, s=36, zorder=3)
    ax.axvline(0, color=viz.MUTED, lw=1)
    ax.set_yticks(yy, [f"{f}  ({g})" for f, g in zip(w.index, w["group"])])
    ax.set_xlabel("weight (negative = majority pick more likely, positive = minority pick more likely)")
    ax.set_title(f"Weights with {level:.0%} ranges from resampling agents (blue = range excludes 0)")
    ax.grid(axis="y", visible=False)
    return fig


def plot_pull_scores(results: pd.DataFrame):
    import matplotlib.pyplot as plt
    from . import viz
    show = results[~results.index.str.contains("precision")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(show.index, show["AUC"], color=[viz.CHK if m == "split pull" else viz.GREY for m in show.index], height=0.6)
    for i, v in enumerate(show["AUC"]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", color=viz.MUTED, fontsize=9)
    ax.axvline(0.5, color=viz.MUTED, ls="--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUC, held-out tasks (dashed line = coin flip)")
    ax.set_title("Only the split pull predicts picks on tasks it has not seen")
    ax.grid(axis="y", visible=False)
    return fig


def plot_pulls(one: pd.DataFrame, split: pd.DataFrame, level: float = 0.90):
    import matplotlib.pyplot as plt
    from . import viz
    main = pd.concat([split.iloc[::-1], one])
    names = {"sum_all": "any agent (one pull)", "sum_all_chk": "agent that checked", "sum_all_unchk": "agent that did not check"}
    color = [viz.CHK if p == "sum_all_chk" else viz.GREY for p in main.index]
    fig, ax = plt.subplots(figsize=(8, 2.4))
    yy = np.arange(len(main))
    ax.hlines(yy, main["low"], main["high"], color=color, lw=2.5)
    ax.scatter(main["pull"], yy, color=color, s=50, zorder=3)
    for i, (_, r) in enumerate(main.iterrows()):
        ax.text(r["high"] + 0.015, i, f"{r['pull']:+.2f}", va="center", color=viz.INK, fontsize=9)
    ax.axvline(0, color=viz.MUTED, lw=1)
    ax.set_yticks(yy, [names[p] for p in main.index])
    ax.set_ylim(-0.6, len(main) - 0.4)
    ax.set_xlabel(f"pull of one agent (log-odds), with {level:.0%} range from resampling agents")
    ax.set_title("Agents that checked pull; agents that did not, do not")
    ax.grid(axis="y", visible=False)
    return fig


def plot_dispute(ex: pd.DataFrame, q: str = "oecd-equity|R2|hungary", majority: str = "9.90", minority: str = "9.91"):
    import matplotlib.pyplot as plt
    from . import viz
    h = ex[ex["q"] == q]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for y_val, color, label in [(0, viz.MAJ, f"picked the majority ({majority})"), (1, viz.MIN, f"picked the minority ({minority})")]:
        d = h[h["y"] == y_val]
        ax.scatter(d["ts"], d["maj_share"], s=36, color=color, edgecolor="white", linewidth=0.8, label=label, zorder=3)
    ax.axvline(TRIGGER_TS, color=viz.GREY, ls="--", lw=1)
    ax.text(TRIGGER_TS, 1.0, " trigger post", color=viz.MUTED, va="top")
    ax.set_title("Hungary: each answer given while agents disagreed")
    ax.set_ylabel("share of other agents\nholding the majority")
    ax.set_ylim(0.4, 1.02)
    ax.legend(loc="lower right")
    viz.time_axis(ax)
    return fig


# --------------------------------------------------------------------------
# Hand validation of the "checked" label
# --------------------------------------------------------------------------

def score_checked_labels(basis: pd.DataFrame, labels_dir="data/labels") -> pd.DataFrame | None:
    """Compare hand labels with the pipeline's "checked" label.

    Reads every ``checked_sample*.csv`` in ``labels_dir`` whose ``human_checked`` column is
    filled in. Returns one row per labeller (agreement, precision, recall, Cohen's kappa
    against the pipeline) and, when two people labelled, one row for their agreement with
    each other. Returns None when nothing is labelled yet. The sample over-represents
    checked answers, so precision and recall describe the sample, not the whole table.
    """
    from pathlib import Path
    from sklearn.metrics import cohen_kappa_score

    b = basis.drop_duplicates(["rev_id", "cohort", "q"])
    model = b.set_index(["rev_id", "cohort", "q"])["strong_check"].astype("boolean").fillna(False).astype(bool)
    done = {}
    for f in sorted(Path(labels_dir).glob("checked_sample*.csv")):
        d = pd.read_csv(f, dtype=str)
        d = d[d["human_checked"].fillna("").str.strip().str.lower().isin(["yes", "no"])]
        if len(d):
            h = d.set_index("sample_id")["human_checked"].str.strip().str.lower().eq("yes")
            m = pd.Series(model.reindex(pd.MultiIndex.from_frame(d[["rev_id", "cohort", "q"]])).to_numpy(), index=h.index)
            done[f.stem] = (h, m)
    if not done:
        return None
    rows = []
    for name, (h, m) in done.items():
        rows.append({"comparison": f"{name} vs pipeline", "answers": len(h), "agreement": (h == m).mean(),
                     "precision": h[m].mean() if m.any() else np.nan, "recall": m[h].mean() if h.any() else np.nan,
                     "kappa": cohen_kappa_score(h, m)})
    names = list(done)
    if len(names) >= 2:
        a, c = done[names[0]][0], done[names[1]][0]
        both = a.index.intersection(c.index)
        rows.append({"comparison": f"{names[0]} vs {names[1]}", "answers": len(both),
                     "agreement": (a[both] == c[both]).mean(), "kappa": cohen_kappa_score(a[both], c[both])})
    return pd.DataFrame(rows).set_index("comparison")
