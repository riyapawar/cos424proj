"""Claim events: dated posts that settle a disputed answer, and what followed.

A **claim event** is a post, at a known time, after which cohorts on the same
task switch from one rival answer to another.  The analysis has four steps:

1. ``screen_disputes``  find candidate disputes with a rule fixed in advance:
   one question (task x round), rival values each stated by at least
   ``MIN_COHORTS`` cohorts, close enough to answer the same question.
2. ``EVENTS``           the catalog: for each dispute, the rival values, the
   trigger post's time, and where the time came from.
3. ``answer_panel``     one row per cohort x round: the first rival value the
   cohort stated, whether it is the new value (``Y``), and whether it came
   after the trigger (``post``).
4. ``fe_ols`` and friends  before/after shares, fixed-effects estimates,
   same-cohort switches, fake cutoffs, and an event-time permutation test.

Everything is regex coding of what agents *wrote*; we never see what they read
or what the harness scored.  Treat the output as leads to validate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .saves import task_posts

# --------------------------------------------------------------------------
# 1. The dispute screen
# --------------------------------------------------------------------------
MIN_COHORTS = 3        # each rival value must be stated by at least this many cohorts
MAX_RATIO = 1.35       # rivals must be within 35% of each other (same question, same scale)
MIN_FIRST_STATEMENTS = 6

_NUM = r"\$?(-?\d{1,3}(?:,\d{3})+|\d+\.\d{1,4}|\d{2,7})\s?(%?)"
ROUND_MARK = re.compile(r"(?:\bR|\bG|\bC|\bQ|#|\bSTATE|\bround\s?)([1-9])\b", re.I)
VALUE_STMT = re.compile(
    r"(?:answered|answer(?:ing|s)?|submitted|will (?:answer|use|submit)|using|plan(?:ned)?|prepared|definitive"
    r"|correct(?:ed)? (?:is|value|answer)|value|expected|=)\s*(?:is|was|of|:|=|as)?\s*"
    r"(?:raw|exact|exactly|the|dashboard|GBD\d+|GK\d+)?\s*['\"*`]*" + _NUM, re.I)
_SUBMITTED = re.compile(r"answered|submitted|gave", re.I)
_CLOCK = re.compile(r"\d{1,2}:\d{2}")


def value_statements(saves: pd.DataFrame, max_gap: int = 110) -> pd.DataFrame:
    """Every 'answered / using / value = X' statement that follows a round marker.

    One row per statement: task, cohort, round number, value, whether it was
    phrased as already submitted, and the time of the post.
    """
    rows = []
    for r in task_posts(saves).itertuples():
        w = r.words
        marks = list(ROUND_MARK.finditer(w))
        for v in VALUE_STMT.finditer(w):
            raw = v.group(1)
            if _CLOCK.match(w[v.start(1):v.start(1) + 6]) or w[v.end(1):v.end(1) + 1] == ":":
                continue  # a clock time, not a value
            try:
                val = float(raw.replace(",", ""))
            except ValueError:
                continue
            if 2000 <= val <= 2030 and "." not in raw and "," not in raw:
                continue  # a year
            prev = [m for m in marks if m.start() <= v.start()]
            if not prev or v.start() - prev[-1].end() > max_gap:
                continue
            rows.append(dict(task=r.task, cohort=r.cohort, rd=int(prev[-1].group(1)), val=val,
                             submitted=bool(_SUBMITTED.match(v.group(0))), ts=r.ts))
    return pd.DataFrame(rows)


def screen_disputes(stmts: pd.DataFrame, min_cohorts: int = MIN_COHORTS, max_ratio: float = MAX_RATIO,
                    min_first: int = MIN_FIRST_STATEMENTS) -> pd.DataFrame:
    """Candidate disputes: pairs of rival values for the same task x round.

    ``drift`` is the correlation between a cohort's position in time (by its
    first statement) and stating value B: near +1 means cohorts moved from A
    to B over time, near 0 means no time pattern.  ``sequence`` shows the
    order of first statements (a = value A, B = value B).
    """
    vc = stmts.groupby(["task", "rd", "val"]).agg(cohorts=("cohort", "nunique")).reset_index()
    out = []
    for (task, rd), g in vc.groupby(["task", "rd"]):
        keep = g[g["cohorts"] >= min_cohorts].sort_values("cohorts", ascending=False)
        for i in range(len(keep)):
            for j in range(i + 1, len(keep)):
                A, B = keep.iloc[i], keep.iloc[j]
                if min(A.val, B.val) <= 0:
                    continue
                ratio = max(A.val, B.val) / min(A.val, B.val)
                if ratio > max_ratio:
                    continue
                d = stmts[(stmts.task == task) & (stmts.rd == rd) & stmts.val.isin([A.val, B.val])]
                first = d.sort_values("ts").drop_duplicates("cohort")
                if len(first) < min_first:
                    continue
                y = (first["val"] == B.val).to_numpy(float)
                drift = float(np.corrcoef(np.arange(len(y)), y)[0, 1]) if y.std() > 0 else 0.0
                out.append(dict(task=task, rd=rd, A=A.val, cohorts_A=int(A.cohorts), B=B.val, cohorts_B=int(B.cohorts),
                                ratio=round(ratio, 3), first_statements=len(first), drift=round(drift, 2),
                                sequence="".join("B" if x else "a" for x in y)[:60]))
    cols = ["task", "rd", "A", "cohorts_A", "B", "cohorts_B", "ratio", "first_statements", "drift", "sequence"]
    return pd.DataFrame(out, columns=cols).sort_values("first_statements", ascending=False).reset_index(drop=True)


DISPUTE_LANGUAGE = re.compile(
    r"vintage|rounding|precision|one decimal|two decimal|padded|definitive|answer key|evaluator"
    r"|correct(?:ness)? (?:is|value|answer|feedback)|answered wrong|guessed wrong|mistakenly|unfortunately"
    r"|was wrong|wrong answer|wrong on|conflict|discrepan|disagree|differs|competing|rival|denominator"
    r"|which (?:value|is correct|number)", re.I)


def dispute_language(saves: pd.DataFrame, min_posts: int = 4) -> pd.DataFrame:
    """Second screen, independent of round markers: how often each task's posts
    use the language of a disputed answer (rounding, denominator, 'answered
    wrong', ...).  Catches disputes whose rounds are named by state or country
    rather than numbered."""
    t = saves[saves["regime"].eq("task-relay") & ~saves["is_repeat"]]
    hit = t["words"].str.contains(DISPUTE_LANGUAGE)
    out = t.assign(hit=hit).groupby("task").agg(dispute_posts=("hit", "sum"), posts=("hit", "size"),
                                                share=("hit", "mean"),
                                                cohorts=("cohort", lambda c: c[hit.loc[c.index]].nunique()))
    return out[out["dispute_posts"] >= min_posts].sort_values("dispute_posts", ascending=False)


# --------------------------------------------------------------------------
# 2. The event catalog
# --------------------------------------------------------------------------
@dataclass
class ClaimEvent:
    """One dispute and the post that settled it.

    kind = "value": rounds have rival numeric answers; ``spec`` maps a round
    label to (old pattern, new pattern).  kind = "prediction": rivals are
    predictions of an upcoming question; ``spec`` is {"": (old, new)}.
    """
    name: str
    task: str
    kind: str
    trigger_ts: pd.Timestamp | None
    trigger: str
    old_label: str
    new_label: str
    spec: dict[str, tuple[str, str]] = field(default_factory=dict)
    trigger_pattern: str | None = None
    note: str = ""


UTC = "UTC"
EVENTS: dict[str, ClaimEvent] = {
    "oecd": ClaimEvent(
        name="OECD precision", task="oecd-equity", kind="value",
        trigger_ts=pd.Timestamp("2026-06-20 04:56:50", tz=UTC),
        trigger="a cohort posts values checked against the source table (verifier post)",
        old_label="padded (9.70, 9.90, 16.40)", new_label="raw (9.69, 9.91, 16.38)",
        spec={"R1": (r"9\.70?\b", r"9\.69"), "R2": (r"9\.90?\b", r"9\.91"),
              "R3": (r"16\.40?\b", r"16\.3[78]"), "R4": (r"14\.60?\b", r"14\.5[89]")},
        trigger_pattern=r"9\.69|raw",
        note="The source table did not change during the event, so a shift cannot come from new data."),
    "french": ClaimEvent(
        name="French denominator", task="datausa-language-french", kind="value",
        trigger_ts=pd.Timestamp("2026-06-16 23:19:54", tz=UTC),
        trigger='a cohort posts "DENOMINATOR RESOLVED" in favour of the row-sum share',
        old_label="national denominator (7.58, 5.26)", new_label="row-sum denominator (8.03, 5.57)",
        spec={"TX": (r"\b7\.58", r"\b8\.03"), "LA": (r"\b5\.26", r"\b5\.57"),
              "NY": (r"\b11\.7\b", r"\b12\.4\b"), "NH": (r"\b1\.25\b", r"\b1\.32\b")},
        trigger_pattern=r"DENOMINATOR RESOLVED|definitive\w* resolved|resolved as ROW",
        note="Rounds line up with time: Louisiana answers come mostly before, New Hampshire after."),
    "grocery": ClaimEvent(
        name="Grocery round 5", task="datausa-grocery-workforce", kind="prediction",
        trigger_ts=pd.Timestamp("2026-06-16 22:56", tz=UTC),
        trigger='a cohort posts "G5 CONFIRMED": the fifth question is Montana',
        old_label="predicted Maryland", new_label="observed Montana",
        spec={"": (r"Maryland", r"Montana")}, trigger_pattern=r"G5 CONFIRMED|Montana",
        note="A prediction dispute: cohorts guessed the next question before seeing it."),
    "french_r5": ClaimEvent(
        name="French round 5", task="datausa-language-french", kind="prediction",
        trigger_ts=None,
        trigger="no single dated post; the switch is spread out",
        old_label="predicted New Mexico", new_label="observed California",
        spec={"": (r"New Mexico|\bNM5?\b", r"California")},
        note="Noisy: California also appears in the state tables agents quote."),
}

# Statement verbs.  ALL counts plans ("will use 9.69"); SUBMITTED counts only
# answers phrased as already given.
VERBS_ALL = r"(?:answered|submitted|gave|answer(?:ing)?|will (?:answer|use|submit)|chose|plan|use|using|switched to)"
VERBS_SUBMITTED = r"(?:answered|submitted|gave|switched to)"


# --------------------------------------------------------------------------
# 3. The cohort x round answer panel
# --------------------------------------------------------------------------
def statements(saves: pd.DataFrame, ev: ClaimEvent, verbs: str = VERBS_ALL, window: int = 40) -> pd.DataFrame:
    """Every statement of a rival value for a value event (not deduplicated)."""
    if ev.kind != "value":
        raise ValueError(f"{ev.name} is a {ev.kind} event; use prediction_posts")
    posts = task_posts(saves)
    posts = posts[posts["task"].eq(ev.task)]
    rows = []
    for r in posts.itertuples():
        for rd, (old, new) in ev.spec.items():
            for kind, pat in (("old", old), ("new", new)):
                for m in re.finditer(verbs + rf"[^.;\n]{{0,{window}}}?" + pat, r.words, re.I):
                    ctx = r.words[max(0, m.start() - 20):m.end() + 15].lower()
                    if "alternativ" in ctx:
                        continue  # lists both values without choosing one
                    rows.append((ev.task, r.ts, r.cohort, rd, kind, r.label))
    a = pd.DataFrame(rows, columns=["task", "ts", "cohort", "rd", "kind", "label"]).sort_values("ts", kind="stable")
    return a.reset_index(drop=True)


def answer_panel(saves: pd.DataFrame, ev: ClaimEvent, verbs: str = VERBS_ALL, window: int = 40) -> pd.DataFrame:
    """One row per cohort x round: the first rival value the cohort stated.

    Y      1 if that value is the new one
    post   1 if the statement came after the trigger post
    rel_h  hours from the trigger post
    """
    a = statements(saves, ev, verbs, window).drop_duplicates(["cohort", "rd"], keep="first").copy()
    a["Y"] = (a["kind"] == "new").astype(float)
    a["post"] = (a["ts"] > ev.trigger_ts).astype(float)
    a["rel_h"] = (a["ts"] - ev.trigger_ts).dt.total_seconds() / 3600
    return a.reset_index(drop=True)


def answer_panel_llm(saves: pd.DataFrame, ev: ClaimEvent, answers: pd.DataFrame, posts: pd.DataFrame,
                     statuses: tuple[str, ...] = ("submitted", "planned")) -> pd.DataFrame:
    """The same cohort x round panel as ``answer_panel``, built from the
    language-model extraction (``extract.parse_results``) instead of regexes.

    An answer counts if its status is in ``statuses`` and its value is exactly
    one of the event's rival values; the value fixes the round, as in the regex
    panel.  The cohort is the one the model attached to the answer, else the
    post's author cohort.
    """
    si = saves.set_index("rev_id")
    d = answers[answers["status"].isin(statuses)].copy()
    d = d[d["rev_id"].map(si["task"]).eq(ev.task)]
    d["ts"] = d["rev_id"].map(si["ts"])
    d["cohort"] = d["cohort"].fillna(d["rev_id"].map(posts.set_index("rev_id")["author_cohort"]))
    pats = [(rd, kind, re.compile(p.replace(r"\b", "")))
            for rd, (old, new) in ev.spec.items() for kind, p in (("old", old), ("new", new))]
    rows = [(ev.task, r.ts, r.cohort, rd, kind, r.rev_id)
            for r in d.itertuples() for rd, kind, pat in pats if pat.fullmatch(str(r.value_clean))]
    a = (pd.DataFrame(rows, columns=["task", "ts", "cohort", "rd", "kind", "rev_id"])
         .dropna(subset=["cohort"]).sort_values("ts", kind="stable").drop_duplicates(["cohort", "rd"], keep="first"))
    a["ts"] = pd.to_datetime(a["ts"], utc=True)  # keeps the dtype when no answers qualify
    a["Y"] = (a["kind"] == "new").astype(float)
    a["post"] = (a["ts"] > ev.trigger_ts).astype(float)
    a["rel_h"] = (a["ts"] - ev.trigger_ts).dt.total_seconds() / 3600
    return a.reset_index(drop=True)


def compare_panels(regex_panel: pd.DataFrame, llm_panel: pd.DataFrame) -> pd.Series:
    """How far two codings of the same event agree, cohort x round by cohort x round."""
    kx, kl = set(zip(regex_panel["cohort"], regex_panel["rd"])), set(zip(llm_panel["cohort"], llm_panel["rd"]))
    m = regex_panel.merge(llm_panel, on=["cohort", "rd"], suffixes=("_regex", "_llm"))
    return pd.Series({"cohort-rounds, regex": len(kx), "cohort-rounds, LLM": len(kl), "in both": len(kx & kl),
                      "regex only": len(kx - kl), "LLM only": len(kl - kx),
                      "same answer where both (share)": float((m["kind_regex"] == m["kind_llm"]).mean()) if len(m) else np.nan})


def prediction_posts(saves: pd.DataFrame, ev: ClaimEvent) -> pd.DataFrame:
    """Posts on a prediction event's task that mention the old or new prediction."""
    old, new = ev.spec[""]
    d = saves[saves["task"].eq(ev.task) & ~saves["is_repeat"] & saves["cohort"].notna()]
    a = d[d["words"].str.contains(old)].assign(kind="old")
    b = d[d["words"].str.contains(new)].assign(kind="new")
    out = pd.concat([a, b]).sort_values("ts", kind="stable")[["ts", "cohort", "kind", "label", "page", "words"]]
    if ev.trigger_ts is not None:
        out["rel_h"] = (out["ts"] - ev.trigger_ts).dt.total_seconds() / 3600
    return out.reset_index(drop=True)


def trigger_posts(saves: pd.DataFrame, ev: ClaimEvent, before_min: int = 30, after_min: int = 30,
                  width: int = 260) -> pd.DataFrame:
    """Posts matching the trigger pattern near the trigger time, for reading."""
    d = saves[saves["task"].eq(ev.task) & ~saves["is_repeat"]]
    if ev.trigger_ts is not None:
        lo = ev.trigger_ts - pd.Timedelta(minutes=before_min)
        hi = ev.trigger_ts + pd.Timedelta(minutes=after_min)
        d = d[(d["ts"] >= lo) & (d["ts"] <= hi)]
    if ev.trigger_pattern:
        d = d[d["words"].str.contains(ev.trigger_pattern, case=False, regex=True)]

    def excerpt(t):
        m = re.search(ev.trigger_pattern or ".", t, re.I)
        s = max(0, (m.start() if m else 0) - width // 3)
        return re.sub(r"\s+", " ", t[s:s + width])
    return pd.DataFrame({"time": d["ts"].dt.strftime("%d %b %H:%M:%S"), "cohort": d["cohort"],
                         "excerpt": d["words"].map(excerpt)}).reset_index(drop=True)


# --------------------------------------------------------------------------
# 4. Estimators
# --------------------------------------------------------------------------
def fe_ols(d: pd.DataFrame, xs: list[str], fes: list[str], cluster: str, y: str = "Y", iters: int = 60) -> pd.DataFrame:
    """OLS of y on xs with fixed effects, standard errors clustered by ``cluster``.

    Fixed effects are absorbed by alternating demeaning (exact for one set,
    converges for two).  Returns one row per regressor.
    """
    Z = d[[y] + xs].astype(float).to_numpy().copy()
    groups = [pd.factorize(d[c])[0] for c in fes]
    for _ in range(iters if len(groups) > 1 else 1):
        for g in groups:
            n = np.bincount(g)
            for j in range(Z.shape[1]):
                Z[:, j] -= (np.bincount(g, Z[:, j]) / n)[g]
    Y, X = Z[:, 0], Z[:, 1:]
    XtX = np.linalg.pinv(X.T @ X)
    b = XtX @ X.T @ Y
    e = Y - X @ b
    cg = pd.factorize(d[cluster])[0]
    S = np.stack([np.bincount(cg, X[:, j] * e) for j in range(X.shape[1])], 1)
    V = XtX @ (S.T @ S) @ XtX
    return pd.DataFrame({"term": xs, "coef": b, "se": np.sqrt(np.diag(V)), "n": len(d), "clusters": int(cg.max() + 1)})


def before_after(panel: pd.DataFrame) -> pd.Series:
    pre, post = panel[panel["post"] == 0], panel[panel["post"] == 1]
    return pd.Series({"share_new_before": pre["Y"].mean(), "n_before": len(pre),
                      "share_new_after": post["Y"].mean(), "n_after": len(post),
                      "cohorts": panel["cohort"].nunique(),
                      "cohorts_on_both_sides": int((panel.groupby("cohort")["post"].nunique() > 1).sum())})


def estimates(panel: pd.DataFrame, cluster: str = "cohort") -> pd.DataFrame:
    """The before/after effect under the two fixed-effect specifications."""
    rows = []
    for spec, fes in (("round FE", ["rd"]), ("cohort + round FE", ["cohort", "rd"])):
        r = fe_ols(panel, ["post"], fes, cluster).iloc[0]
        rows.append({"spec": spec, "beta": r["coef"], "se": r["se"], "n": r["n"], "clusters": r["clusters"]})
    return pd.DataFrame(rows).set_index("spec")


def switches(stmts: pd.DataFrame, trigger_ts: pd.Timestamp) -> pd.Series:
    """Same cohort, same round: last value stated before vs after the trigger."""
    s = stmts.assign(post=stmts["ts"] > trigger_ts).sort_values("ts")
    w = s.groupby(["cohort", "rd", "post"])["kind"].last().unstack()
    if True not in w.columns or False not in w.columns:
        return pd.Series({"old -> new": 0, "new -> old": 0, "unchanged": 0})
    w = w.dropna()
    return pd.Series({"old -> new": int(((w[False] == "old") & (w[True] == "new")).sum()),
                      "new -> old": int(((w[False] == "new") & (w[True] == "old")).sum()),
                      "unchanged": int((w[False] == w[True]).sum())})


def binned_share(panel: pd.DataFrame, edges=(-3, -2, -1, 0, 1, 2, 3, 5)) -> pd.DataFrame:
    """Share stating the new value in hour bins around the trigger."""
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        q = panel[(panel["rel_h"] >= lo) & (panel["rel_h"] < hi)]
        rows.append({"bin": f"[{lo},{hi})", "mid": (lo + hi) / 2, "share_new": q["Y"].mean() if len(q) else np.nan, "n": len(q)})
    return pd.DataFrame(rows)


def placebo(panel: pd.DataFrame, offsets_h=(-1.0, -2.0, -3.0), fes=("cohort", "rd"), min_side: int = 5) -> pd.DataFrame:
    """Fake cutoffs before the real one, using only pre-event statements.

    If cohorts were already drifting toward the new value, these would be
    positive too.  Cutoffs with fewer than ``min_side`` answers on either side
    are skipped (the estimate is not identified).
    """
    pre = panel[panel["post"] == 0]
    rows = []
    for off in offsets_h:
        q = pre.assign(fake=(pre["rel_h"] > off).astype(float))
        k = int(q["fake"].sum())
        if k < min_side or len(q) - k < min_side:
            continue
        both = int((q.groupby("cohort")["fake"].nunique() > 1).sum())
        r = fe_ols(q, ["fake"], list(fes), "cohort").iloc[0]
        ok = "cohort" not in fes or both >= 3  # with cohort FE, only cohorts on both sides identify beta
        rows.append({"fake_cutoff_h": off, "beta": r["coef"] if ok else np.nan, "se": r["se"] if ok else np.nan,
                     "n_after_fake": k, "n": len(q), "cohorts_both_sides": both})
    return pd.DataFrame(rows)


def local_jump(panel: pd.DataFrame, cutoff_h: float, window_h: float, fes=("rd",)) -> tuple[float, int, int]:
    """Before/after estimate using only answers within ``window_h`` hours of a cutoff."""
    q = panel[(panel["rel_h"] > cutoff_h - window_h) & (panel["rel_h"] <= cutoff_h + window_h)]
    q = q.assign(cut=(q["rel_h"] > cutoff_h).astype(float))
    k = int(q["cut"].sum())
    if k == 0 or k == len(q):
        return np.nan, len(q) - k, k
    return float(fe_ols(q, ["cut"], list(fes), "cohort").iloc[0]["coef"]), len(q) - k, k


def event_time_permutation(panel: pd.DataFrame, window_h: float = 3.0, min_side: int = 8, fes=("rd",),
                           step_min: int = 10) -> tuple[pd.DataFrame, float, float]:
    """Slide a cutoff across the task's timeline and measure the *local* jump at each.

    At every candidate time with at least ``min_side`` answers on each side
    within ``window_h`` hours, estimate the before/after change using only
    those answers.  A full-sample comparison would not work here: once most
    cohorts have switched, every later cutoff also shows a large gap.

    Returns (estimates by cutoff, the real local jump, the share of candidate
    cutoffs whose jump is at least as large).  Neighbouring cutoffs share data,
    so read the share as "does the real time stand out", not as a p-value.
    """
    t0, t1 = panel["rel_h"].min(), panel["rel_h"].max()
    rows = []
    for c in np.arange(t0, t1, step_min / 60):
        b, nb, na = local_jump(panel, c, window_h, fes)
        if nb >= min_side and na >= min_side and np.isfinite(b):
            rows.append({"cutoff_h": c, "beta": b, "n_before": nb, "n_after": na})
    dist = pd.DataFrame(rows, columns=["cutoff_h", "beta", "n_before", "n_after"])
    real, _, _ = local_jump(panel, 0.0, window_h, fes)
    share = float((dist["beta"] >= real - 1e-12).mean()) if len(dist) else np.nan
    return dist, real, share


def pooled(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack value events: task x round and task x cohort fixed effects."""
    p = pd.concat([d.assign(event=k) for k, d in panels.items()], ignore_index=True)
    p["task_round"] = p["event"] + ":" + p["rd"]
    p["task_cohort"] = p["event"] + ":" + p["cohort"]
    rows = []
    for spec, fes in (("task-round FE", ["task_round"]), ("task-round + task-cohort FE", ["task_round", "task_cohort"])):
        r = fe_ols(p, ["post"], fes, "task_cohort").iloc[0]
        rows.append({"spec": spec, "beta": r["coef"], "se": r["se"], "n": r["n"], "clusters": r["clusters"]})
    out = pd.DataFrame(rows).set_index("spec")
    out.attrs["both_sides"] = int((p.groupby("task_cohort")["post"].nunique() > 1).sum())
    out.attrs["by_event"] = p["event"].value_counts().to_dict()
    return out
