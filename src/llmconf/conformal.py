"""Split conformal prediction sets for 4-option multiple choice (PREREG Section 2).

Scores
  LAC: s(x, y) = 1 - p_y.                         Set {y : 1 - p_y <= q}; may be empty.
  APS: s(x, y) = sum of p over y and the options ranked above y (descending p, ties broken by option
       order A < B < C < D). Set {y : s(x, y) <= q} plus the top option, so it is never empty.
Quantile: q = the ceil((n + 1)(1 - alpha))-th smallest calibration score; +inf if that exceeds n.

Every metric is a function of q through counts of scores <= q, so `SetEval` sorts once and answers
for one q or many (vectorised with searchsorted). `direct_sets` builds the sets explicitly and is
used in the tests to check `SetEval`.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar

KINDS = ("lac", "aps")


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return float(np.partition(np.asarray(scores, dtype=float), k - 1)[k - 1])


def quantiles_rows(score_matrix: np.ndarray, alpha: float) -> np.ndarray:
    """Conformal quantile of each row of an (R, n) matrix of calibration scores."""
    n = score_matrix.shape[1]
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return np.full(score_matrix.shape[0], math.inf)
    return np.partition(score_matrix, k - 1, axis=1)[:, k - 1]


def _aps_cum(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cumulative mass per option in original order, descending order of options)."""
    order = np.argsort(-P, axis=1, kind="stable")
    cs = np.cumsum(np.take_along_axis(P, order, axis=1), axis=1)
    cum = np.empty_like(P)
    np.put_along_axis(cum, order, cs, axis=1)
    return cum, order


def label_scores(P: np.ndarray, kind: str) -> np.ndarray:
    """Score of every option, (N, 4)."""
    if kind == "lac":
        return 1.0 - P
    if kind == "aps":
        return _aps_cum(P)[0]
    raise ValueError(kind)


def true_scores(P: np.ndarray, y: np.ndarray, kind: str) -> np.ndarray:
    return label_scores(P, kind)[np.arange(len(y)), y]


def direct_sets(P: np.ndarray, q, kind: str) -> np.ndarray:
    """Boolean (N, 4) prediction sets for threshold q (a scalar, or an array with one q per row)."""
    S = label_scores(P, kind)
    q = np.asarray(q, dtype=float)
    sets = S <= (q[:, None] if q.ndim == 1 else q)  # one threshold, or one per row
    if kind == "aps":
        top = np.argmax(P, axis=1)  # argmax returns the first maximum: same tie rule as the stable sort
        sets[np.arange(len(P)), top] = True
    return sets


class SetEval:
    """Metrics of the prediction sets on a fixed test set, for any threshold(s) q."""

    def __init__(self, P: np.ndarray, y: np.ndarray, kind: str):
        S = label_scores(P, kind)
        top = np.argmax(P, axis=1)
        correct = top == y
        s_true = S[np.arange(len(y)), y].copy()
        if kind == "aps":  # the top option is always in the set
            S = S.copy()
            S[np.arange(len(y)), top] = -np.inf
            s_true[correct] = -np.inf
        self.n = len(y)
        self.n_correct = int(correct.sum())
        self.T = np.sort(S, axis=1).T.copy()  # (4, N): smallest, 2nd, 3rd, largest option score per row
        for j in range(4):
            self.T[j].sort()
        self.s_true = np.sort(s_true)
        self.s_true_correct = np.sort(s_true[correct])
        self.s_true_wrong = np.sort(s_true[~correct])

    @staticmethod
    def _le(sorted_arr: np.ndarray, q) -> np.ndarray:
        return np.searchsorted(sorted_arr, q, side="right")

    def metrics(self, q) -> dict[str, np.ndarray]:
        q = np.atleast_1d(np.asarray(q, dtype=float))
        c = [self._le(self.T[j], q) for j in range(4)]
        n_wrong = self.n - self.n_correct
        return {
            "coverage": self._le(self.s_true, q) / self.n,
            "set_size": (c[0] + c[1] + c[2] + c[3]) / self.n,
            "singleton": (c[0] - c[1]) / self.n,
            "empty": (self.n - c[0]) / self.n,
            "cov_top1_correct": (self._le(self.s_true_correct, q) / self.n_correct
                                 if self.n_correct else np.full(len(q), np.nan)),
            "cov_top1_wrong": (self._le(self.s_true_wrong, q) / n_wrong
                               if n_wrong else np.full(len(q), np.nan)),
        }


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    L = np.log(np.clip(P, 1e-12, None)) / T
    L -= L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


def fit_temperature(P: np.ndarray, y: np.ndarray, lo: float = 0.05, hi: float = 20.0) -> float:
    """T minimising the NLL of p^(1/T) (renormalised), searched over log T in [log lo, log hi]."""
    logP = np.log(np.clip(P, 1e-12, None))
    idx = np.arange(len(y))

    def nll(logt: float) -> float:
        L = logP / math.exp(logt)
        m = L.max(axis=1)
        lse = m + np.log(np.exp(L - m[:, None]).sum(axis=1))
        return float(np.mean(lse - L[idx, y]))

    res = minimize_scalar(nll, bounds=(math.log(lo), math.log(hi)), method="bounded",
                          options={"xatol": 1e-4})
    return float(math.exp(res.x))


def weighted_quantiles(cal_scores: np.ndarray, cal_w: np.ndarray, test_w: np.ndarray, alpha: float) -> np.ndarray:
    """Weighted split conformal (Tibshirani, Barber, Candes and Ramdas 2019): for each test point, the
    (1 - alpha) quantile of the distribution putting weight w_i on calibration score s_i and weight
    w(x_test) on +inf. Returns one threshold per test point (+inf when the mass on +inf is needed).
    With all weights equal to 1 this is `conformal_quantile`."""
    order = np.argsort(cal_scores, kind="stable")
    s = np.asarray(cal_scores, float)[order]
    cw = np.cumsum(np.asarray(cal_w, float)[order])
    target = (1 - alpha) * (cw[-1] + np.asarray(test_w, float))
    k = np.searchsorted(cw, target * (1 - 1e-12), side="left")  # smallest k with cumulative weight >= target
    out = np.full(len(target), math.inf)
    ok = k < len(s)
    out[ok] = s[k[ok]]
    return out


def rowwise_metrics(P: np.ndarray, y: np.ndarray, q: np.ndarray, kind: str) -> dict[str, float]:
    """Coverage, set size, singleton and empty fractions when every row has its own threshold."""
    sets = direct_sets(P, q, kind)
    size = sets.sum(1)
    return {"coverage": float(sets[np.arange(len(y)), y].mean()), "set_size": float(size.mean()),
            "singleton": float((size == 1).mean()), "empty": float((size == 0).mean())}
