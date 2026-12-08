import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llmconf.align import align_subject, monotone_align  # noqa: E402


def _frame(qs, answers):
    return pd.DataFrame({"question": qs, "A": ["a"] * len(qs), "B": ["b"] * len(qs), "C": ["c"] * len(qs),
                         "D": ["d"] * len(qs), "answer": answers, "src_index": range(len(qs)),
                         "split": ["test"] * len(qs)})


def test_monotone_align_recovers_slice_with_deletion():
    rng = np.random.default_rng(0)
    k = 40
    m_ans = rng.choice(list("ABCD"), size=k)
    m_q = [f"x{i}^2 + {i * 7} = {i * 13}" for i in range(k)]
    keep = [i for i in range(1, 31) if i not in (10, 20)]  # slice 1..30 with two deletions
    j = _frame([m_q[i] for i in keep], [m_ans[i] for i in keep])
    m = _frame(m_q, list(m_ans))
    r = align_subject(j, m)
    assert r.m_index.tolist() == keep
    assert r.answer_match.all()


def test_monotone_align_free_end_gaps():
    score = np.full((3, 6), -1.0)
    score[0, 3] = score[1, 4] = score[2, 5] = 1.0
    assert monotone_align(score, skip_m=0.5, skip_j=1.0) == [(0, 3), (1, 4), (2, 5)]


@pytest.mark.skipif(not (ROOT / "configs" / "folds.yaml").exists(), reason="run prepare_data.py first")
def test_folds_partition_parallel_subjects():
    import yaml
    folds = yaml.safe_load((ROOT / "configs" / "folds.yaml").read_text())["folds"]
    subs = [s for f in folds.values() for s in f]
    assert len(subs) == len(set(subs)) == 51
    jp = {"japanese_history", "world_history", "japanese_idiom", "japanese_civics", "japanese_geography"}
    assert not (set(subs) & jp)
