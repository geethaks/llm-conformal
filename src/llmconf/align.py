"""Question-level alignment between JMMLU (translated subjects) and MMLU.

JMMLU does not ship IDs linking its questions to MMLU questions. We recover the
link empirically:
  1. For each subject, every JMMLU row is compared with every MMLU row of the same
     subject (dev + validation + test) using language-neutral content only:
     character 3-grams of the ASCII characters (digits, Latin letters, symbols)
     in the question and in each answer option, plus answer-letter agreement.
  2. An order-preserving alignment is found by dynamic programming, with a cost
     for skipping MMLU rows inside the aligned span (hypothesis: JMMLU is a
     contiguous slice of MMLU test with some questions removed).
  3. Quality is judged against a null control (same procedure after shuffling
     the JMMLU rows): answer agreement, fraction of consecutive matches, and
     content similarity must all be much higher than under the null.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

LETTERS = ["A", "B", "C", "D"]
_ASCII = re.compile(r"[\x21-\x7e]+")


def _neutral(s: str) -> str:
    return " ".join(_ASCII.findall(str(s))).lower()


def _grams(s: str, n: int = 3) -> set[str]:
    s = _neutral(s)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else ({s} if s else set())


def _jacc(a: set, b: set) -> float:
    if not a and not b:
        return np.nan
    return len(a & b) / len(a | b)


def similarity_matrix(j: pd.DataFrame, m: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (content similarity, answer-letter equality) matrices, shape (len(j), len(m)).

    Content similarity = mean over fields (question, A..D) of Jaccard of ASCII 3-grams,
    ignoring fields where both sides contain no ASCII content.
    """
    fields = ["question", *LETTERS]
    jg = [[_grams(r[f]) for f in fields] for _, r in j.iterrows()]
    mg = [[_grams(r[f]) for f in fields] for _, r in m.iterrows()]
    S = np.zeros((len(j), len(m)))
    for a, ja in enumerate(jg):
        for b, mb in enumerate(mg):
            vals = [_jacc(x, y) for x, y in zip(ja, mb)]
            vals = [v for v in vals if not np.isnan(v)]
            S[a, b] = np.mean(vals) if vals else 0.0
    ja = j["answer"].to_numpy(dtype=object)
    ma = m["answer"].to_numpy(dtype=object)
    E = (ja[:, None] == ma[None, :]).astype(float)
    return S, E


def monotone_align(score: np.ndarray, skip_m: float, skip_j: float) -> list[tuple[int, int]]:
    """Order-preserving alignment (semi-global Needleman-Wunsch).

    score[i, t]: gain for matching JMMLU row i with MMLU row t.
    skip_m: cost of skipping an MMLU row *inside* the aligned span (a deleted question).
    skip_j: cost of leaving a JMMLU row unmatched.
    Leading and trailing MMLU rows are skipped for free (JMMLU may cover a slice of MMLU).
    """
    n, k = score.shape
    NEG = -1e18
    D = np.full((n + 1, k + 1), NEG)
    P = np.zeros((n + 1, k + 1), dtype=np.int8)  # 1 diag, 2 up (skip j), 3 left (skip m)
    D[0, :] = 0.0  # free leading MMLU skips
    for i in range(1, n + 1):
        D[i, 0] = D[i - 1, 0] - skip_j
        P[i, 0] = 2
        for t in range(1, k + 1):
            cands = (D[i - 1, t - 1] + score[i - 1, t - 1], D[i - 1, t] - skip_j, D[i, t - 1] - skip_m)
            b = int(np.argmax(cands))
            D[i, t] = cands[b]
            P[i, t] = b + 1
    t = int(np.argmax(D[n, :]))  # free trailing MMLU skips
    i, pairs = n, []
    while i > 0:
        if t == 0 or P[i, t] == 2:
            i -= 1
        elif P[i, t] == 1:
            pairs.append((i - 1, t - 1)); i -= 1; t -= 1
        else:
            t -= 1
    return pairs[::-1]


def align_subject(j: pd.DataFrame, m: pd.DataFrame, answer_weight: float = 1.0,
                  skip_m: float = 0.5, skip_j: float = 1.0) -> pd.DataFrame:
    """Align JMMLU rows j to MMLU rows m (same subject; m in original split/order).

    Match gain = content similarity + answer_weight * (+1 if answer letters agree, -1 otherwise).
    """
    S, E = similarity_matrix(j, m)
    score = S + answer_weight * (2 * E - 1)
    pairs = monotone_align(score, skip_m=skip_m, skip_j=skip_j)
    pmap = dict(pairs)
    rows = []
    for a in range(len(j)):
        b = pmap.get(a)
        best = int(np.argmax(score[a]))
        rows.append({
            "j_index": int(j["src_index"].iloc[a]),
            "m_row": b,
            "m_split": m["split"].iloc[b] if b is not None else None,
            "m_index": int(m["src_index"].iloc[b]) if b is not None else None,
            "content_sim": float(S[a, b]) if b is not None else np.nan,
            "answer_match": bool(E[a, b]) if b is not None else None,
            "best_unordered_row": best,
            "best_unordered_sim": float(S[a, best]),
            "has_ascii": bool(_neutral(" ".join(j[f].iloc[a] for f in ["question", *LETTERS]))),
        })
    return pd.DataFrame(rows)
