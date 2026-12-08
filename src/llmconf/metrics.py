"""Turn cached letter logits into per-question probabilities, and compute accuracy / ECE / NLL."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .prompts import LETTERS, to_original

LOGIT_COLS = [f"logit_{L}" for L in LETTERS]


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def question_probs(cache: pd.DataFrame, perms: list[int] | None = None) -> pd.DataFrame:
    """One row per question: probabilities over ORIGINAL options, averaged over permutations.

    Per (question, perm): softmax over the 4 letter logits (display order), mapped back to original
    option order. Then the mean over the requested permutations. Also reports the mean probability
    mass the full next-token distribution puts on the 4 letters (`letter_mass`).
    """
    c = cache if perms is None else cache[cache.perm.isin(perms)]
    lg = c[LOGIT_COLS].to_numpy(dtype=np.float64)
    p_disp = softmax(lg)
    p_orig = np.vstack([to_original(p_disp[i], int(k)) for i, k in enumerate(c.perm.to_numpy())])
    mass = np.exp(lg - c["lse_vocab"].to_numpy()[:, None]).sum(1)
    tmp = pd.DataFrame(p_orig, columns=[f"p_{L}" for L in LETTERS])
    tmp["letter_mass"] = mass
    tmp["qid"] = c.qid.to_numpy()
    agg = tmp.groupby("qid", sort=False).agg(**{f"p_{L}": (f"p_{L}", "mean") for L in LETTERS},
                                             letter_mass=("letter_mass", "mean"),
                                             n_perms=("p_A", "size"))
    meta = c.drop_duplicates("qid").set_index("qid")[["lang", "group", "subject", "fold", "paired", "item_key", "gold"]]
    out = meta.join(agg, how="inner").reset_index()
    P = out[[f"p_{L}" for L in LETTERS]].to_numpy()
    out["pred"] = P.argmax(1)
    out["conf"] = P.max(1)
    out["p_true"] = P[np.arange(len(P)), out.gold.to_numpy()]
    out["correct"] = (out.pred == out.gold).astype(int)
    return out


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of top-1 confidence, equal-width bins on [0, 1]."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    if len(conf) == 0:
        return float("nan")
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(tot)


def reliability(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> pd.DataFrame:
    bins = np.minimum((np.asarray(conf) * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame({"bin": bins, "conf": conf, "correct": correct})
    g = df.groupby("bin").agg(n=("conf", "size"), mean_conf=("conf", "mean"), acc=("correct", "mean")).reset_index()
    g["bin_lo"] = g.bin / n_bins
    g["bin_hi"] = (g.bin + 1) / n_bins
    return g


def summarize(qp: pd.DataFrame, by: list[str], n_bins: int = 15) -> pd.DataFrame:
    rows = []
    for key, g in qp.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), "n": len(g),
                     "accuracy": g.correct.mean(),
                     "ece15": ece(g.conf.to_numpy(), g.correct.to_numpy(), n_bins),
                     "nll": float(-np.log(np.clip(g.p_true.to_numpy(), 1e-12, None)).mean()),
                     "mean_conf": g.conf.mean(),
                     "letter_mass": g.letter_mass.mean(),
                     **{f"pred_{L}": float((g.pred == i).mean()) for i, L in enumerate(LETTERS)}})
    return pd.DataFrame(rows)
