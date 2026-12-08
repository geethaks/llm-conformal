"""Phase 1: download data, build subject mapping, question alignment, stats and folds.

Outputs
  data/processed/questions.parquet     all questions used (git-ignored: contains dataset text)
  results/data/subject_map.csv         MMLU <-> JMMLU subject mapping with group labels
  results/data/alignment_summary.csv   per-subject alignment diagnostics (incl. shuffled null)
  results/data/alignment_pairs.csv     per-question JMMLU index -> MMLU test index (no text)
  results/data/subject_stats.csv       questions, answer-letter distribution, token lengths
  results/data/answer_dist.csv         answer-letter distribution per language/group
  configs/folds.yaml                   subject -> fold (0..3)

Usage: python scripts/prepare_data.py [--config configs/data.yaml]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llmconf import data as D  # noqa: E402
from llmconf.align import align_subject  # noqa: E402

LETTERS = D.LETTERS


def load_categories() -> dict[str, str]:
    c = yaml.safe_load((ROOT / "configs" / "mmlu_categories.yaml").read_text())
    sub2cat = {s: cat for cat, subs in c["categories"].items() for s in subs}
    return {subj: sub2cat[sub] for subj, sub in c["subcategories"].items()}


def align_kwargs(cfg: dict) -> dict:
    a = cfg["alignment"]
    return {"answer_weight": a["answer_weight"], "skip_m": a["skip_mmlu_cost"], "skip_j": a["skip_jmmlu_cost"]}


def run_alignment(j: pd.DataFrame, m: pd.DataFrame, parallel: list[str], cfg: dict, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    thr = cfg["alignment"]["content_threshold"]
    kw = align_kwargs(cfg)
    summaries, pairs = [], []
    for subj in parallel:
        js = j[j.subject == subj].reset_index(drop=True)
        ms = m[m.subject == subj].reset_index(drop=True)
        r = align_subject(js, ms, **kw)
        # Null control: same procedure after shuffling JMMLU row order (destroys order/content link)
        perm = rng.permutation(len(js))
        rn = align_subject(js.iloc[perm].reset_index(drop=True), ms, **kw)
        rn_idx = rn.m_index.dropna().astype(int).to_numpy()
        idx = r.m_index.dropna().astype(int).to_numpy()
        steps = np.diff(idx) if len(idx) > 1 else np.array([])
        asc = r[r.has_ascii]
        conf = np.where(
            r.m_row.isna() | ~r.answer_match.fillna(False).astype(bool), "unmatched_or_answer_mismatch",
            np.where(r.has_ascii & (r.content_sim >= thr), "content+order+answer", "order+answer"))
        r["confidence"] = conf
        r["subject"] = subj
        pairs.append(r[["subject", "j_index", "m_index", "content_sim", "answer_match", "has_ascii", "confidence"]])
        # random-pair content similarity baseline among ascii rows
        summaries.append({
            "subject": subj,
            "n_jmmlu": len(js), "n_mmlu_test": len(ms),
            "n_aligned": int(r.m_row.notna().sum()),
            "answer_agree": round(float(r.answer_match.mean()), 4),
            "answer_agree_null_shuffled": round(float(rn.answer_match.mean()), 4),
            "n_aligned_null": int(rn.m_row.notna().sum()),
            "frac_consecutive_null": round(float((np.diff(rn_idx) == 1).mean()), 4) if len(rn_idx) > 1 else None,
            "mmlu_index_min": int(idx.min()) if len(idx) else None,
            "mmlu_index_max": int(idx.max()) if len(idx) else None,
            "n_skips": int((steps > 1).sum()),
            "frac_consecutive": round(float((steps == 1).mean()), 4) if len(steps) else None,
            "n_ascii_rows": int(len(asc)),
            "median_content_sim_aligned": round(float(asc.content_sim.median()), 4) if len(asc) else None,
            "median_content_sim_null": round(float(rn[rn.has_ascii].content_sim.median()), 4) if len(asc) else None,
            "n_content_confirmed": int((conf == "content+order+answer").sum()),
            "n_order_answer_only": int((conf == "order+answer").sum()),
            "n_unmatched": int((conf == "unmatched_or_answer_mismatch").sum()),
        })
    return pd.DataFrame(summaries), pd.concat(pairs, ignore_index=True)


def make_folds(subjects: pd.DataFrame, n_folds: int, rng) -> dict[str, int]:
    """Stratify by MMLU category; balance JMMLU question counts. Deterministic given rng."""
    folds: dict[str, int] = {}
    load = np.zeros(n_folds)
    for cat in sorted(subjects.category.unique()):
        sub = subjects[subjects.category == cat].copy()
        sub["tie"] = rng.random(len(sub))
        sub = sub.sort_values(["n_ja", "tie"], ascending=[False, True])
        catcount = np.zeros(n_folds)
        for _, row in sub.iterrows():
            # fewest subjects of this category first, then fewest questions overall
            order = np.lexsort((load, catcount))
            f = int(order[0])
            folds[row.subject] = f
            catcount[f] += 1
            load[f] += row.n_ja
    return folds


def token_lengths(df: pd.DataFrame, tok) -> np.ndarray:
    """Tokens of question + options (no prompt template); for descriptive stats only."""
    texts = [f"{q}\nA. {a}\nB. {b}\nC. {c}\nD. {d}" for q, a, b, c, d in
             zip(df.question, df.A, df.B, df.C, df.D)]
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    return np.array([len(e) for e in enc])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    rng = np.random.default_rng(cfg["seed"])
    out = ROOT / "results" / "data"
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)

    D.download_jmmlu()
    D.download_mmlu()
    j = D.load_jmmlu()
    m = D.load_mmlu(cfg["english_pool"])
    cats = load_categories()

    # ---- subject mapping ----
    j_subj = sorted(j.subject.unique())
    m_subj = sorted(m.subject.unique())
    jp = cfg["japan_specific"]
    rows = []
    for s in sorted(set(j_subj) | set(m_subj)):
        if s in jp:
            group, ms = "japan_specific", ""
        elif s in j_subj and s in m_subj:
            group, ms = "parallel", s
        elif s in m_subj:
            group, ms = "english_only", s
        else:
            group, ms = "unmapped", ""
        rows.append({"jmmlu_subject": s if s in j_subj else "", "mmlu_subject": ms, "group": group,
                     "category": cats.get(ms or s, "japan_specific" if s in jp else ""),
                     "n_ja": int((j.subject == s).sum()), "n_en_test": int((m.subject == ms).sum()) if ms else 0,
                     "jmmlu_licence": j.loc[j.subject == s, "licence"].iloc[0] if s in j_subj else ""})
    smap = pd.DataFrame(rows)
    assert (smap.group != "unmapped").all(), smap[smap.group == "unmapped"]
    parallel = smap[smap.group == "parallel"].jmmlu_subject.tolist()

    # ---- question alignment ----
    asum, apairs = run_alignment(j, m, parallel, cfg, rng)
    # Check that JMMLU world_history is NOT a translation of MMLU high_school_world_history
    wh = align_subject(j[j.subject == "world_history"].reset_index(drop=True),
                       m[m.subject == "high_school_world_history"].reset_index(drop=True), **align_kwargs(cfg))
    whs = pd.DataFrame([{
        "subject": "world_history vs high_school_world_history (check)",
        "n_jmmlu": int((j.subject == "world_history").sum()),
        "n_mmlu_test": int((m.subject == "high_school_world_history").sum()),
        "n_aligned": int(wh.m_row.notna().sum()),
        "answer_agree": round(float(wh.answer_match.mean()), 4),
        "frac_consecutive": round(float((np.diff(wh.m_index.dropna().astype(int).to_numpy()) == 1).mean()), 4),
        "n_ascii_rows": int(wh.has_ascii.sum()),
        "median_content_sim_aligned": round(float(wh[wh.has_ascii].content_sim.median()), 4) if wh.has_ascii.any() else None,
    }])
    asum = pd.concat([asum, whs], ignore_index=True)
    asum.to_csv(out / "alignment_summary.csv", index=False)
    apairs.to_csv(out / "alignment_pairs.csv", index=False)

    # ---- folds (parallel subjects only) ----
    par = smap[smap.group == "parallel"][["jmmlu_subject", "category", "n_ja"]].rename(columns={"jmmlu_subject": "subject"})
    folds = make_folds(par, cfg["n_folds"], rng)
    smap["fold"] = smap.jmmlu_subject.map(folds).astype("Int64")
    smap.to_csv(out / "subject_map.csv", index=False)
    (ROOT / "configs" / "folds.yaml").write_text(
        "# Generated by scripts/prepare_data.py (seed %d). Parallel subjects only; stratified by MMLU category,\n"
        "# balanced by JMMLU question count. Japan-specific and English-only subjects are not in any fold.\n"
        % cfg["seed"] + yaml.safe_dump({"folds": {int(f): sorted(s for s, ff in folds.items() if ff == f)
                                                   for f in range(cfg["n_folds"])}}, sort_keys=True))

    # ---- unified question table ----
    pmap = apairs[apairs.confidence != "unmatched_or_answer_mismatch"].set_index(["subject", "j_index"]).m_index
    ja = j.copy()
    ja["lang"] = "ja"
    ja["group"] = np.where(ja.subject.isin(jp), "japan_specific", "parallel")
    ja["pair_en_index"] = [pmap.get((s, i), np.nan) for s, i in zip(ja.subject, ja.src_index)]
    en = m[m.subject.isin(parallel)].copy()
    en["lang"] = "en"
    en["group"] = "parallel"
    en["licence"] = "MIT"
    paired_en = set(zip(apairs.subject, apairs.m_index.dropna().astype(int)))
    en["paired"] = [(s, i) in paired_en for s, i in zip(en.subject, en.src_index)]
    ja["paired"] = ja.pair_en_index.notna()
    en["pair_en_index"] = en.src_index.astype(float)
    q = pd.concat([en, ja], ignore_index=True)
    q["fold"] = q.subject.map(folds).astype("Int64")
    q["category"] = q.subject.map(cats).fillna("japan_specific")
    q["qid"] = q.lang + "/" + q.subject + "/" + q.src_index.astype(str)
    # paired item key shared by EN and JA versions of the same question
    q["item_key"] = np.where(q.paired, q.subject + "/" + q.pair_en_index.astype("Int64").astype(str), "")
    q = q[["qid", "item_key", "lang", "group", "subject", "category", "fold", "paired", "src_index",
           "question", *LETTERS, "answer", "licence"]]
    assert q.answer.isin(LETTERS).all()
    q.to_parquet(ROOT / "data" / "processed" / "questions.parquet", index=False)

    # ---- stats ----
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    q["tokens"] = token_lengths(q, tok)
    stats = []
    for (lang, grp, subj), g in q.groupby(["lang", "group", "subject"]):
        vc = g.answer.value_counts(normalize=True)
        stats.append({"lang": lang, "group": grp, "subject": subj, "fold": g.fold.iloc[0],
                      "n": len(g), "n_paired": int(g.paired.sum()),
                      **{f"p_{L}": round(float(vc.get(L, 0)), 3) for L in LETTERS},
                      "tok_mean": round(float(g.tokens.mean()), 1), "tok_median": float(g.tokens.median()),
                      "tok_p95": float(np.percentile(g.tokens, 95)), "tok_max": int(g.tokens.max())})
    pd.DataFrame(stats).to_csv(out / "subject_stats.csv", index=False)
    agg = []
    for key, g in [(("en", "parallel", "all"), q[(q.lang == "en")]),
                   (("en", "parallel", "paired"), q[(q.lang == "en") & q.paired]),
                   (("ja", "parallel", "all"), q[(q.lang == "ja") & (q.group == "parallel")]),
                   (("ja", "parallel", "paired"), q[(q.lang == "ja") & (q.group == "parallel") & q.paired]),
                   (("ja", "japan_specific", "all"), q[(q.lang == "ja") & (q.group == "japan_specific")])]:
        vc = g.answer.value_counts(normalize=True)
        agg.append({"lang": key[0], "group": key[1], "subset": key[2], "n_questions": len(g),
                    "n_subjects": g.subject.nunique(),
                    **{f"p_{L}": round(float(vc.get(L, 0)), 3) for L in LETTERS},
                    "tok_mean": round(float(g.tokens.mean()), 1), "tok_median": float(g.tokens.median()),
                    "tok_p95": float(np.percentile(g.tokens, 95)), "tok_max": int(g.tokens.max())})
    pd.DataFrame(agg).to_csv(out / "answer_dist.csv", index=False)
    fold_tab = (q[q.group == "parallel"].groupby(["fold", "lang"])
                .agg(n_subjects=("subject", "nunique"), n_questions=("qid", "size"), n_paired=("paired", "sum"))
                .reset_index())
    fold_tab.to_csv(out / "fold_sizes.csv", index=False)
    print(pd.DataFrame(agg).to_string(index=False))
    print(fold_tab.to_string(index=False))
    print(asum.to_string(index=False))


if __name__ == "__main__":
    main()
