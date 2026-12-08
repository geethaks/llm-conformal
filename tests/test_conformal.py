"""Conformal code: exact small cases, SetEval vs explicit sets, and coverage on synthetic exchangeable
data (PREREG rule: near 1 - alpha coverage)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmconf.conformal import (SetEval, apply_temperature, conformal_quantile, direct_sets,  # noqa: E402
                               fit_temperature, label_scores, rowwise_metrics, true_scores,
                               weighted_quantiles)


def synthetic(n, rng, temp=1.0):
    """Exchangeable data: logits ~ N(0, 1.5^2) + 1.5 on a random gold option; the model's probabilities
    are a tempered softmax of the same logits (miscalibrated on purpose when temp != 1)."""
    y = rng.integers(0, 4, n)
    logits = rng.normal(0, 1.5, (n, 4))
    logits[np.arange(n), y] += 1.5
    true_p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(4, p=p) for p in true_p])  # labels drawn from the true probabilities
    P = apply_temperature(true_p, temp)
    return P, y


def test_quantile_values():
    s = np.arange(1, 11) / 10  # n = 10
    assert conformal_quantile(s, 0.2) == pytest.approx(0.9)   # k = ceil(8.8) = 9
    assert conformal_quantile(s, 0.1) == pytest.approx(1.0)   # k = ceil(9.9) = 10
    assert conformal_quantile(s, 0.05) == math.inf            # k = ceil(10.45) = 11 > 10


def test_aps_scores_and_ties():
    P = np.array([[0.1, 0.4, 0.4, 0.1]])
    S = label_scores(P, "aps")
    # descending with ties by option order: B (0.4), C (0.8), A (0.9), D (1.0)
    assert np.allclose(S, [[0.9, 0.4, 0.8, 1.0]])
    assert true_scores(P, np.array([2]), "aps")[0] == pytest.approx(0.8)
    sets = direct_sets(P, 0.1, "aps")
    assert sets.tolist() == [[False, True, False, False]]  # top option always included


@pytest.mark.parametrize("kind", ["lac", "aps"])
def test_seteval_matches_direct_sets(kind):
    rng = np.random.default_rng(1)
    P, y = synthetic(500, rng, temp=0.7)
    ev = SetEval(P, y, kind)
    top = P.argmax(1)
    for q in [0.0, 0.2, 0.5, 0.75, 0.9, 0.99, math.inf]:
        sets = direct_sets(P, q, kind)
        m = {k: v[0] for k, v in ev.metrics(q).items()}
        cov = sets[np.arange(len(y)), y]
        sz = sets.sum(1)
        assert m["coverage"] == pytest.approx(cov.mean())
        assert m["set_size"] == pytest.approx(sz.mean())
        assert m["singleton"] == pytest.approx((sz == 1).mean())
        assert m["empty"] == pytest.approx((sz == 0).mean())
        assert m["cov_top1_correct"] == pytest.approx(cov[top == y].mean())
        assert m["cov_top1_wrong"] == pytest.approx(cov[top != y].mean())


@pytest.mark.parametrize("kind", ["lac", "aps"])
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_coverage_on_exchangeable_data(kind, alpha):
    """Mean coverage over many calibration/test splits is >= 1 - alpha and close to it."""
    rng = np.random.default_rng(0)
    covs, covs_score = [], []
    for _ in range(300):
        P, y = synthetic(600, rng, temp=0.6)  # overconfident model: coverage must still hold
        cal, test = slice(0, 300), slice(300, 600)
        q = conformal_quantile(true_scores(P[cal], y[cal], kind), alpha)
        covs.append(SetEval(P[test], y[test], kind).metrics(q)["coverage"][0])
        covs_score.append(np.mean(true_scores(P[test], y[test], kind) <= q))  # sets from the score alone
    se = float(np.std(covs_score) / np.sqrt(len(covs_score)))
    # split conformal (continuous scores): 1 - alpha <= E[coverage] <= 1 - alpha + 1/(n+1)
    assert 1 - alpha - 3 * se <= np.mean(covs_score) <= 1 - alpha + 1 / 301 + 3 * se
    # the reported sets: equal to the score sets for LAC; APS adds the top option, so coverage can only
    # go up (by design it over-covers when q is below the top probability)
    if kind == "lac":
        assert np.allclose(covs, covs_score)
    else:
        assert np.all(np.array(covs) >= np.array(covs_score) - 1e-12)


def test_temperature_recovers_known_value():
    rng = np.random.default_rng(3)
    P_true, y = synthetic(20000, rng, temp=1.0)
    P_over = apply_temperature(P_true, 0.5)  # sharpened: the right correction is T = 2
    assert fit_temperature(P_over, y) == pytest.approx(2.0, rel=0.05)


def test_weighted_quantile_reduces_to_unweighted():
    rng = np.random.default_rng(5)
    s = rng.random(137)
    for a in (0.05, 0.1, 0.2):
        q = weighted_quantiles(s, np.ones(137), np.ones(3), a)
        assert np.all(q == conformal_quantile(s, a))
    assert np.all(np.isinf(weighted_quantiles(s[:5], np.ones(5), np.ones(2), 0.1)))  # n too small


def test_rowwise_metrics_match_seteval():
    rng = np.random.default_rng(6)
    P, y = synthetic(400, rng, temp=0.7)
    for kind in ("lac", "aps"):
        m = rowwise_metrics(P, y, np.full(400, 0.6), kind)
        e = SetEval(P, y, kind).metrics(0.6)
        for k in m:
            assert m[k] == pytest.approx(e[k][0])


def shifted(n, rng, mean):
    """Covariate x ~ N(mean, 1); the model's confidence grows with x (sharper softmax for larger x), so
    a threshold calibrated at mean 0 under-covers at a larger mean. Density ratio N(1,1)/N(0,1) is
    exp(x - 1/2)."""
    x = rng.normal(mean, 1, n)
    z = rng.normal(0, 1.2, (n, 4))
    true_p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(4, p=p) for p in true_p])
    zt = z * np.exp(0.6 * x)[:, None]
    P = np.exp(zt - zt.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True), y, x


@pytest.mark.parametrize("kind", ["lac", "aps"])
def test_weighted_conformal_restores_coverage_under_covariate_shift(kind):
    rng = np.random.default_rng(7)
    alpha, cov_w, cov_u = 0.1, [], []
    for _ in range(200):
        Pc, yc, xc = shifted(400, rng, 0.0)
        Pt, yt, xt = shifted(400, rng, 1.0)
        s = true_scores(Pc, yc, kind)
        q_u = conformal_quantile(s, alpha)
        q_w = weighted_quantiles(s, np.exp(xc - 0.5), np.exp(xt - 0.5), alpha)
        cov_u.append(rowwise_metrics(Pt, yt, np.full(len(yt), q_u), kind)["coverage"])
        cov_w.append(rowwise_metrics(Pt, yt, q_w, kind)["coverage"])
    se = np.std(cov_w) / np.sqrt(len(cov_w))
    assert np.mean(cov_u) < 1 - alpha - 0.02           # the shift breaks the unweighted guarantee
    assert np.mean(cov_w) >= 1 - alpha - 3 * se         # reweighting restores it
    assert np.mean(cov_w) <= 1 - alpha + 0.03
