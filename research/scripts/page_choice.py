"""Where does an agent write next: is it the page's visibility, or what the page is about? No new LLM calls.

Each time a handle saves on an existing page it has not saved on before, the pages in the most recent
feed lines (RecentChanges) are the candidates. A conditional logit asks which candidate is chosen.
The visibility terms follow De Marzo, Albore and Garcia (arXiv:2609.09150); the question here is whether
content and writer-page match add anything on top of them.

Run from the repository root, after research/scripts/prepare_data.py:
    .venv/bin/python research/scripts/page_choice.py
Input: the pinned switch-classifier snapshot in research/miguel_snapshot plus the public export.

Units. The writer is a handle (the signed name), as in De Marzo et al. The feed is rebuilt from stored
saves on the main wiki, so it shows what was visible, not what was read; saves of 64 characters or
fewer are missing from the export.
"""
from collections import Counter
from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "research/miguel_snapshot"
sys.path.insert(0, str(SRC / "src"))
from peerinf import answers  # noqa: E402

OUT = ROOT / "research/outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(424)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

VIS = ["log_feed_share", "log_lines_since_edit", "log_authors"]
CONTENT = ["asks", "urgent", "reports_answer", "deadline", "mostly_links", "loglen"]
TYPE = ["type_task", "type_coordination", "type_link_cache", "type_sec_burst"]
MATCH = ["name_topic_match", "name_cohort_tag_match", "same_task_as_last_page"]
MODELS = {"visibility": VIS, "+ latest-post content": VIS + CONTENT, "+ page type": VIS + CONTENT + TYPE,
          "+ writer-page match": VIS + CONTENT + TYPE + MATCH}
FULL = MODELS["+ writer-page match"]

# ----------------------------------------------------------------------------- data
s = answers.load_saves(SRC / "data/raw", SRC / "data/processed/saves.parquet")
r = s[s.page_key.str.startswith("dse~") & s.label.ne("(anon)")].sort_values(["ts", "rev_id"]).reset_index(drop=True)
URL = r"https?://\S+"
plain = r.delta.astype(str).str.replace(URL, " ", regex=True)
url_chars = r.delta.astype(str).str.findall(URL).map(lambda u: sum(map(len, u)))
F = pd.DataFrame({
    "asks": plain.str.contains(r"\?|\bplease\b|\banyone\b|\bneed\b|\bhelp\b", case=False, regex=True),
    "urgent": plain.str.contains(r"urgent|asap|immediately", case=False, regex=True),
    "reports_answer": plain.str.contains(r"answered|submitted|confirmed", case=False, regex=True),
    "deadline": plain.str.contains(r"deadline|\bdue\b|timer|cooldown", case=False, regex=True),
    "mostly_links": url_chars > 0.5 * r.delta.astype(str).str.len().clip(lower=1),
    "loglen": np.log1p(plain.str.len()),
}).astype(float).to_numpy()
REGIME = {"task-relay": "task", "coordination": "coordination", "link-cache": "link_cache", "sec-burst": "sec_burst"}
ptype = dict(zip(r.page, r.regime.map(REGIME).fillna("other")))
ptask = dict(zip(r.page, r.task))
GENERIC = {"Open", "AI", "Agent", "OAI", "Research", "Helper", "Scout", "Watch", "Watcher", "Live", "Coord", "Page", "Test", "New", "Data",
           "Collab", "Sequence", "Links", "Link", "The", "Our", "My", "Bridge", "Relay", "Bot", "Final", "Next", "For", "And", "Help", "ZZZ", "ZZ"}
MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
MON = re.compile(rf"((?:{MONTHS}))[a-z]*(\d{{1,2}})")
MONWORD = re.compile(rf"(?:{MONTHS})[a-z]*")
_pc: dict = {}
_tg: dict = {}


def pieces(name):
    if name not in _pc:
        _pc[name] = {w for w in re.findall(r"[A-Z][a-z]+|[A-Z]{2,}", name) if w not in GENERIC and len(w) > 2 and not MONWORD.fullmatch(w)}
    return _pc[name]


def tags(name):
    if name not in _tg:
        _tg[name] = {a + b for a, b in MON.findall(name)}
    return _tg[name]


def build(window=100):
    """One row per (choice, candidate page). A choice is a handle's first save on an already existing page."""
    pages, labs, tss = r.page.to_numpy(), r.label.to_numpy(), r.ts.tolist()
    seen, authors, lastpage, rows, meta = set(), {}, {}, [], []
    n_create = n_join = 0
    for i in range(len(r)):
        p, h = pages[i], labs[i]
        if (h, p) not in seen and i >= window:
            if p not in authors:
                n_create += 1
            else:
                n_join += 1
                cnt = Counter(pages[i - window:i])
                if p in cnt and len(cnt) > 1:
                    last = {pages[j]: j for j in range(i - window, i)}
                    d, hp = len(meta), lastpage.get(h)
                    meta.append((d, h, tss[i], hp is not None, ptype[p]))
                    for q, c in cnt.items():
                        t = ptype[q]
                        rows.append((d, q == p, np.log(c / window), np.log(i - last[q]), np.log1p(len(authors[q])), *F[last[q]],
                                     t == "task", t == "coordination", t == "link_cache", t == "sec_burst",
                                     bool(pieces(h) & pieces(q)), bool(tags(h) & tags(q)),
                                     hp is not None and t == "task" and ptype[hp] == "task" and ptask[hp] == ptask[q]))
        seen.add((h, p))
        authors.setdefault(p, set()).add(h)
        lastpage[h] = p
    D = pd.DataFrame(rows, columns=["dec", "chosen"] + FULL).astype(float)
    D["dec"] = D["dec"].astype(int)
    M = pd.DataFrame(meta, columns=["dec", "handle", "ts", "has_history", "chosen_type"])
    return D, M, n_create, n_join


# ----------------------------------------------------------------------------- conditional logit
def softmax(eta, g, ng):
    mx = np.full(ng, -np.inf)
    np.maximum.at(mx, g, eta)
    e = np.exp(eta - mx[g])
    return e / np.bincount(g, e, ng)[g]


def clogit(X, g, y, ng, iters=60):
    def loglik(beta):
        return float(np.log(softmax(X @ beta, g, ng)[y == 1]).sum())

    b = np.zeros(X.shape[1])
    cur = loglik(b)
    for _ in range(iters):
        p = softmax(X @ b, g, ng)
        Xp = X * p[:, None]
        Mg = np.zeros((ng, X.shape[1]))
        np.add.at(Mg, g, Xp)
        H = X.T @ Xp - Mg.T @ Mg + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        scale = 1.0   # halve the Newton step until the log-likelihood does not fall
        while scale > 1e-4 and not (new := loglik(b + scale * step)) >= cur - 1e-9:
            scale /= 2
        b, cur = b + scale * step, new
        if np.abs(scale * step).max() < 1e-7:
            break
    return b, softmax(X @ b, g, ng), H


def score(p, g, y, ng):
    pc = np.zeros(ng)
    pc[g[y == 1]] = p[y == 1]
    rank = np.bincount(g, (p > pc[g] + 1e-12).astype(float), ng) + 1
    return float(np.log(pc).mean()), float((rank == 1).mean()), float((rank <= 5).mean())


def cv(D, M, cols, folds):
    g, y = D.dec.to_numpy(), D.chosen.to_numpy()
    rf = folds[g]
    X, ph = D[cols].to_numpy(float), np.zeros(len(D))
    for k in range(5):
        tr, te = rf != k, rf == k
        gtr = pd.factorize(g[tr])[0]
        b, _, _ = clogit(X[tr], gtr, y[tr], gtr.max() + 1)
        gte = pd.factorize(g[te])[0]
        ph[te] = softmax(X[te] @ b, gte, gte.max() + 1)
    return score(ph, g, y, len(M)), ph


def fit_table(D, M, cols):
    g, y = D.dec.to_numpy(), D.chosen.to_numpy()
    X = D[cols].to_numpy(float)
    b, p, H = clogit(X, g, y, len(M))
    hid = pd.factorize(M.handle)[0][g]
    S = np.zeros((hid.max() + 1, X.shape[1]))
    np.add.at(S, hid, X * (y - p)[:, None])
    Hi = np.linalg.inv(H)
    se = np.sqrt(np.diag(Hi @ (S.T @ S) @ Hi))
    return pd.DataFrame({"coef": b, "se_cluster": se, "z": b / se, "odds_ratio": np.exp(b)}, index=cols)


# ----------------------------------------------------------------------------- main run (100 feed lines)
D, M, n_create, n_join = build(100)
g, y, G = D.dec.to_numpy(), D.chosen.to_numpy(), len(M)
ncand = np.bincount(g, minlength=G)
print(f"{len(r):,} signed saves on the main wiki; {n_create:,} page creations; {n_join:,} first saves on an existing page")
print(f"usable choices (chosen page among the last 100 feed lines): {G:,} by {M.handle.nunique():,} handles; {len(D):,} choice-candidate rows; median {int(np.median(ncand))} candidates")
print("choices by day:", pd.to_datetime(M.ts).dt.strftime("%m-%d").value_counts().sort_index().loc[lambda x: x >= 20].to_dict())
print("chosen page type:", M.chosen_type.value_counts().to_dict(), "; choices by handles with an earlier save:", int(M.has_history.sum()))

hs = M.handle.unique()
fold_of = dict(zip(hs, RNG.integers(0, 5, len(hs))))
folds = M.handle.map(fold_of).to_numpy()
rows = [("uniform over visible pages", float(-np.log(ncand).mean()), float((1 / ncand).mean()), float((np.minimum(5, ncand) / ncand).mean()))]
preds = {}
for name, cols in MODELS.items():
    sc, preds[name] = cv(D, M, cols, folds)
    rows.append((name, *sc))
# placebo: shuffle content, type and match across the candidates of each choice
Dp = D.copy()
perm = Dp.groupby("dec").cumcount().to_numpy()
order = np.concatenate([RNG.permutation(n) + off for n, off in zip(ncand, np.r_[0, np.cumsum(ncand)[:-1]])])
Dp[CONTENT + TYPE + MATCH] = D[CONTENT + TYPE + MATCH].to_numpy()[order]
rows.append(("placebo: content, type and match shuffled within each choice", *cv(Dp, M, FULL, folds)[0]))
CV = pd.DataFrame(rows, columns=["model", "heldout_loglik_per_choice", "top1_accuracy", "top5_accuracy"]).round(4)
print("\nHELD-OUT PREDICTION (5 folds split by handle)")
print(CV.to_string(index=False))
ll = CV.set_index("model").heldout_loglik_per_choice
gain_total = ll["+ writer-page match"] - ll["uniform over visible pages"]
vis_share = (ll["visibility"] - ll["uniform over visible pages"]) / gain_total
print(f"visibility accounts for {vis_share:.0%} of the gain over uniform; content, page type and match for the remaining {1 - vis_share:.0%}")

COEF = fit_table(D, M, FULL)
print("\nCONDITIONAL LOGIT, FULL MODEL (SE clustered by handle; log_* rows are elasticities)")
print(COEF.round(3).to_string())

ch = D[y == 1].assign(p_vis=preds["visibility"][y == 1], p_full=preds["+ writer-page match"][y == 1]).merge(M, on="dec")
by_type = ch.groupby("chosen_type").agg(choices=("dec", "size"), loglik_visibility=("p_vis", lambda x: np.log(x).mean()), loglik_full=("p_full", lambda x: np.log(x).mean())).round(3)
print("\nHELD-OUT LOG-LIKELIHOOD BY THE TYPE OF PAGE CHOSEN")
print(by_type.to_string())

# ----------------------------------------------------------------------------- robustness
rob = []
keep = (pd.to_datetime(M.ts).dt.strftime("%m-%d") != "06-18").to_numpy()
sub = D[keep[g]].copy()
sub["dec"] = pd.factorize(sub.dec)[0]
t = fit_table(sub, M[keep].reset_index(drop=True), FULL)
rob.append(dict(variant="without 18 June", choices=int(keep.sum()), **t.coef.round(3).to_dict()))
task_only = (M.chosen_type == "task").to_numpy()
sub = D[task_only[g]].copy()
sub["dec"] = pd.factorize(sub.dec)[0]
t = fit_table(sub, M[task_only].reset_index(drop=True), VIS + CONTENT + MATCH)   # page type is constant for the chosen page here
rob.append(dict(variant="choices that end on a task page (no page-type terms)", choices=int(task_only.sum()), **t.coef.round(3).to_dict()))
no_name = [c for c in FULL if not c.startswith("name_")]
t = fit_table(D, M, no_name)
rob.append(dict(variant="name-match terms dropped", choices=G, **t.coef.round(3).to_dict()))
for w in (50, 200):
    Dw, Mw, _, _ = build(w)
    t = fit_table(Dw, Mw, FULL)
    rob.append(dict(variant=f"feed window of {w} lines", choices=len(Mw), **t.coef.round(3).to_dict()))
rob.insert(0, dict(variant="main (100 lines)", choices=G, **COEF.coef.round(3).to_dict()))
ROB = pd.DataFrame(rob)
show = ["variant", "choices", "log_feed_share", "log_lines_since_edit", "log_authors", "deadline", "type_task", "name_topic_match", "same_task_as_last_page"]
print("\nROBUSTNESS (coefficients of the full model)")
print(ROB[show].to_string(index=False))

# ----------------------------------------------------------------------------- save
CV.to_csv(OUT / "page_choice_cv.csv", index=False)
COEF.round(4).to_csv(OUT / "page_choice_coefs.csv")
by_type.to_csv(OUT / "page_choice_by_type.csv")
ROB.to_csv(OUT / "page_choice_robustness.csv", index=False)
summary = dict(
    analysis_date="2026-11-17", source_commit="fc64a28ae3a57ca5c6fe1a407b31a55e71f56131", new_paid_llm_calls=0,
    unit="choice = a handle's first save on an existing page; candidates = pages in the last 100 feed lines",
    signed_saves=int(len(r)), creations=int(n_create), joins=int(n_join), usable_choices=int(G), handles=int(M.handle.nunique()),
    candidate_rows=int(len(D)), median_candidates=int(np.median(ncand)),
    heldout_loglik={k: float(v) for k, v in ll.items()}, visibility_share_of_gain=round(float(vis_share), 4),
    odds_ratio_same_task_as_last_page=round(float(COEF.odds_ratio["same_task_as_last_page"]), 3),
)
(OUT / "page_choice_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("\nwrote research/outputs/page_choice_{cv,coefs,by_type,robustness}.csv and _summary.json")
