"""The majority-vs-minority pick as a Glauber / Ising update rule (El et al. 2026, "Physics of Agents").

Their rule: P(s_i = +1) = sigma(h_i), with h_i = g_i + sum over neighbour types k of beta_k * sum_{j in k} s_j.
Here an example is one answer by agent A to a disputed question (``conformity.examples``):

    s_j = +1   other agent j currently holds a minority answer (any answer that is not the majority)
    s_j = -1   j currently holds the majority answer
    y   = 1    A picks a minority answer (the "+1" opinion)

Neighbours are either every other agent holding an answer to the question (all-to-all coupling) or
only those A could have seen: A saved a page after one of j's answers was posted there, or A is
saving the page that carries it. Neighbour types split the pull by how j got its answer (pass 3):
"checked" = any of j's answers to the question so far was a strong own check.

The intrinsic field g is a small block of agent and question terms; couplings are left unpenalised so
that beta_checked and beta_unchecked are each a per-neighbour pull, on the same scale.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import conformity as cf
from . import answers as an

FIELD = ["q_age", "agent_writes", "prev_own"]


def _decimals(key: tuple) -> int:
    """Most decimal places among an answer's numeric values (0 for text)."""
    out = 0
    for v in key:
        m = re.fullmatch(r"(-?\d+)\.(\d+)", str(v))
        out = max(out, len(m.group(2)) if m else 0)
    return out


def spins(ex: pd.DataFrame, answers: pd.DataFrame, saves: pd.DataFrame, basis: pd.DataFrame,
          ex_keys: pd.DataFrame) -> pd.DataFrame:
    """Neighbour sums for each example.

    ``ex_keys`` holds the answer keys dropped from the saved examples (rev_id, cohort, q, maj_key, min_key, key).
    """
    own = an.own_answers(answers, saves)
    own["key"] = own["values"].map(cf._key)
    bb = basis[["rev_id", "cohort", "q", "strong_check"]].drop_duplicates(["rev_id", "cohort", "q"])
    own = own.merge(bb, on=["rev_id", "cohort", "q"], how="left")
    own["strong_check"] = own["strong_check"].astype("boolean").fillna(False).astype(bool)
    by_q = dict(tuple(own.groupby("q")))
    edits = saves[saves["cohort"].notna()][["cohort", "page", "ts"]]
    by_agent = dict(tuple(edits.groupby("cohort")))
    keys = ex_keys.set_index(["rev_id", "cohort", "q"])

    rows = []
    for r in ex.itertuples():
        k = keys.loc[(r.rev_id, r.cohort, r.q)]
        k = k.iloc[0] if isinstance(k, pd.DataFrame) else k
        o = by_q[r.q]
        others = o[(o["ts"] < r.ts) & (o["cohort"] != r.cohort)]
        latest = others.groupby("cohort").tail(1).set_index("cohort")
        s = np.where(latest["key"].map(lambda x: x == k["maj_key"]), -1.0, 1.0)
        s = pd.Series(s, index=latest.index)
        checked = others.groupby("cohort")["strong_check"].any().reindex(s.index)

        mine = by_agent.get(r.cohort, edits.iloc[:0])
        mine = mine[mine["ts"] < r.ts]
        m = others[["cohort", "page", "ts"]].merge(mine[["page", "ts"]], on="page", suffixes=("", "_e"))
        seen = set(m.loc[m["ts_e"] >= m["ts"], "cohort"]) | set(others.loc[others["page"] == r.page, "cohort"])
        seen = s.index.isin(list(seen))

        def sums(mask):
            return float(s[mask].sum()), float(mask.sum())
        rows.append(dict(
            sum_all=float(s.sum()), n_all=float(len(s)), mean_all=float(s.mean()),
            sum_all_chk=sums(checked.values)[0], sum_all_unchk=sums(~checked.values)[0],
            sum_seen=sums(seen)[0], n_seen=sums(seen)[1],
            sum_seen_chk=sums(seen & checked.values)[0], sum_seen_unchk=sums(seen & ~checked.values)[0],
            n_chk_min=float(((s > 0) & checked).sum()), n_chk_maj=float(((s < 0) & checked).sum()),
            min_more_precise=float(np.sign(_decimals(k["min_key"]) - _decimals(k["maj_key"]))),
        ))
    return pd.DataFrame(rows, index=ex.index)


# --------------------------------------------------------------------------
# Fitting: logistic with an L2 penalty on the field block only
# --------------------------------------------------------------------------

class Glauber:
    """P(y=1) = sigma(b + field @ w + couplings @ beta); field standardised, couplings raw and unpenalised."""

    def __init__(self, field: list[str], couplings: list[str], l2: float = 1e-2):
        self.field, self.couplings, self.l2 = field, couplings, l2

    def _X(self, d: pd.DataFrame):
        F = (d[self.field].to_numpy(float) - self.mu) / self.sd if self.field else np.zeros((len(d), 0))
        C = d[self.couplings].to_numpy(float) if self.couplings else np.zeros((len(d), 0))
        return np.hstack([np.ones((len(d), 1)), F, C])

    def fit(self, d: pd.DataFrame, y: np.ndarray):
        f = d[self.field].to_numpy(float) if self.field else np.zeros((len(d), 0))
        self.mu, self.sd = f.mean(0), np.where(f.std(0) > 0, f.std(0), 1.0)
        X = self._X(d)
        pen = np.r_[0.0, np.full(len(self.field), self.l2), np.zeros(len(self.couplings))]

        def nll(w):
            z = X @ w
            return np.sum(np.logaddexp(0, z) - y * z) / len(y) + 0.5 * np.sum(pen * w * w)

        def grad(w):
            p = 1 / (1 + np.exp(-(X @ w)))
            return X.T @ (p - y) / len(y) + pen * w
        self.w = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="L-BFGS-B").x
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-(self._X(d) @ self.w)))

    def coef(self) -> pd.Series:
        return pd.Series(self.w, index=["bias"] + self.field + self.couplings)
