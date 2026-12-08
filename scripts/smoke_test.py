"""End-to-end smoke test: score 2 subjects x 20 questions with one model, evaluate, run the conformal
analysis with a small bootstrap, and check that every output exists and is finite. Takes a few minutes
(mostly model loading). Needs data/processed/questions.parquet (scripts/prepare_data.py).

  python scripts/smoke_test.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN, MODEL = "smoke", "Qwen2.5-1.5B-Instruct"


def step(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    for d in (ROOT / "results" / RUN, ROOT / "results" / "conformal" / RUN):
        shutil.rmtree(d, ignore_errors=True)  # always a fresh run
    step("scripts/score.py", "--config", "configs/score_smoke.yaml")
    step("scripts/evaluate_scores.py", "--run", RUN)
    step("scripts/conformal_analysis.py", "--run", RUN, "--tag", RUN, "--B", "20", "--boots", "cluster",
         "--workers", "2")

    qp = pd.read_parquet(ROOT / "results" / RUN / MODEL / "question_probs.parquet")
    P = qp[["p_A", "p_B", "p_C", "p_D"]].to_numpy()
    assert len(qp) == 80, len(qp)                       # 2 subjects x 20 questions x 2 languages
    assert (qp.n_perms == 4).all()
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1)
    sanity = json.loads((ROOT / "results" / RUN / MODEL / "sanity.json").read_text())
    assert sanity["n_complete"] == sanity["n_items"] == 80, sanity
    out = ROOT / "results" / "conformal" / RUN / MODEL
    s = pd.read_csv(out / "summary.csv")
    cov = s[(s.metric == "coverage") & s.exp.isin(["E1", "E2", "E4"])].estimate
    assert len(cov) and cov.between(0, 1).all()
    h = pd.read_csv(out / "hypotheses.csv")
    print(h.to_string(index=False))
    print(f"SMOKE TEST PASSED: {len(qp)} questions, accuracy {qp.correct.mean():.3f}, "
          f"{len(s)} summary rows (numbers from 40 items per language are not results)")


if __name__ == "__main__":
    main()
