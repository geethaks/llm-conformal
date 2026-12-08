import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llmconf.metrics import ece, question_probs  # noqa: E402
from llmconf.prompts import display_gold, load_templates, permuted_options, to_original, user_message  # noqa: E402


def test_permutation_roundtrip():
    opts = ["w", "x", "y", "z"]
    for k in range(4):
        shown = permuted_options(opts, k)
        # value at display p belongs to original option index of shown[p]
        disp = np.array([opts.index(s) for s in shown], dtype=float)
        assert to_original(disp, k).tolist() == [0, 1, 2, 3]
        for g in range(4):
            assert shown[display_gold(g, k)] == opts[g]


def test_question_probs_maps_back_and_averages():
    # A model that always puts all mass on the display letter showing original option C (index 2)
    rows = []
    for k in range(4):
        dg = display_gold(2, k)
        logits = np.full(4, -20.0)
        logits[dg] = 20.0
        rows.append({"qid": "q1", "lang": "en", "group": "parallel", "subject": "s", "fold": 0, "paired": True,
                     "item_key": "s/1", "gold": 2, "perm": k, **{f"logit_{L}": logits[i] for i, L in enumerate("ABCD")},
                     "lse_vocab": 20.0, "n_tokens": 10})
    qp = question_probs(pd.DataFrame(rows))
    assert qp.loc[0, "pred"] == 2 and qp.loc[0, "correct"] == 1 and qp.loc[0, "n_perms"] == 4
    assert np.isclose(qp.loc[0, "p_C"], 1.0)
    assert np.isclose(qp.loc[0, "letter_mass"], 1.0)


def test_ece_perfectly_calibrated_and_overconfident():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.25, 1, 200_000)
    correct = rng.uniform(size=conf.size) < conf
    assert ece(conf, correct) < 0.01
    assert abs(ece(np.full(1000, 0.9), np.zeros(1000)) - 0.9) < 1e-12


def test_templates_format():
    t = load_templates()
    for lang in ("en", "ja"):
        msg = user_message(t[lang], "Q?", ["a", "b", "c", "d"], 1)
        assert "A. b" in msg and "D. a" in msg
