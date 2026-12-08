"""Phase 2: metrics from cached scores (no model runs).

Writes, per run and model:
  results/<run>/<model>/question_probs.parquet   per-question probabilities (git-ignored)
  results/<run>/<model>/metrics_by_lang.csv      accuracy, ECE(15), NLL per language/group
  results/<run>/<model>/metrics_by_subject.csv   same per subject
  results/<run>/<model>/paired_accuracy.csv      EN vs JA on the same items (paired)
  results/<run>/<model>/sanity.json              chance-level check
Usage: python scripts/evaluate_scores.py --run dev_cap100_p1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llmconf.metrics import question_probs, summarize  # noqa: E402
from llmconf.scoring import model_slug, read_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--perms", type=int, nargs="+", help="subset of permutations to use (default: all in config)")
    args = ap.parse_args()
    run_dir = ROOT / "results" / args.run
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    perms = args.perms or cfg["permutations"]
    items = pd.read_csv(run_dir / "items.csv")

    for m in cfg["models"]:
        slug = model_slug(m["name"])
        cache = read_cache(run_dir / "cache" / slug)
        out = run_dir / slug
        out.mkdir(parents=True, exist_ok=True)
        qp = question_probs(cache, perms)
        complete = qp.n_perms == len(perms)
        status = {"model": m["name"], "perms": perms, "n_items": len(items), "n_scored": int(len(qp)),
                  "n_complete": int(complete.sum())}
        if status["n_complete"] < len(items):
            print(f"WARNING {slug}: only {status['n_complete']}/{len(items)} items complete; metrics use complete items only")
        qp = qp[complete]
        qp.to_parquet(out / "question_probs.parquet", index=False)

        by_lang = summarize(qp, ["lang", "group"])
        by_subj = summarize(qp, ["lang", "group", "subject"])
        by_lang.to_csv(out / "metrics_by_lang.csv", index=False)
        by_subj.to_csv(out / "metrics_by_subject.csv", index=False)

        par = qp[(qp.group == "parallel") & qp.paired]
        piv = par.pivot_table(index="item_key", columns="lang", values="correct")
        piv = piv.dropna()
        for lang in ("en", "ja"):  # single-language runs (e.g. C1 scores Japanese only)
            if lang not in piv:
                piv[lang] = np.nan
        paired = {"n_pairs": int(len(piv)), "acc_en": float(piv.en.mean()), "acc_ja": float(piv.ja.mean()),
                  "both_correct": float(((piv.en == 1) & (piv.ja == 1)).mean()),
                  "en_only": float(((piv.en == 1) & (piv.ja == 0)).mean()),
                  "ja_only": float(((piv.en == 0) & (piv.ja == 1)).mean()),
                  "both_wrong": float(((piv.en == 0) & (piv.ja == 0)).mean())}
        pd.DataFrame([paired]).to_csv(out / "paired_accuracy.csv", index=False)

        # Sanity: accuracy well above chance (0.25). Flag if any language/group <= 0.35 or any
        # subject's accuracy is not above 0.25 with a one-sided binomial test at 5%.
        from scipy.stats import binomtest
        flags = []
        for _, r in by_lang.iterrows():
            if r.accuracy <= 0.35:
                flags.append(f"{r.lang}/{r.group}: accuracy {r.accuracy:.3f} <= 0.35")
        n_subj_not_above = 0
        for _, r in by_subj.iterrows():
            k = int(round(r.accuracy * r.n))
            if binomtest(k, int(r.n), 0.25, alternative="greater").pvalue > 0.05:
                n_subj_not_above += 1
        status.update({"chance": 0.25, "flags": flags,
                       "n_subject_lang_not_above_chance_p05": n_subj_not_above,
                       "n_subject_lang": int(len(by_subj))})
        (out / "sanity.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        pd.set_option("display.width", 200)
        print(f"== {slug} (perms {perms})")
        print(by_lang.round(4).to_string(index=False))
        print(pd.DataFrame([paired]).round(4).to_string(index=False))
        print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
