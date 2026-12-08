"""Exploratory analyses added after the main results (PREREG DEVIATIONS 4). No model runs.

X1  label-free reweighting: weighted split conformal (Tibshirani, Barber, Candes and Ramdas 2019) with
    weights from a classifier that separates English from unlabelled Japanese calibration-fold
    questions, using features of the model's own outputs. Also the label-free estimate of the E2
    coverage. Subject cluster bootstrap, B = 1,000.
X2  screen of an order-disagreement score s = 1 - min_k p_y^(k) over the 4 cyclic option orders.
    Point estimates only; the full analysis runs only if the screening rule in PREREG passes.

  python scripts/exploratory_shift.py x1
  python scripts/exploratory_shift.py x2

Outputs: results/exploratory/x1/<tag>/<model>/{summary,contrasts,diagnostics}.csv, x1_overview.csv,
         results/exploratory/x2/{screen.csv, perm_spread.csv, decision.json}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from conformal_analysis import ALPHAS, PCOLS, Data  # noqa: E402
from llmconf.conformal import (KINDS, SetEval, conformal_quantile, rowwise_metrics, true_scores,  # noqa: E402
                               weighted_quantiles)
from llmconf.metrics import LOGIT_COLS, softmax  # noqa: E402
from llmconf.prompts import to_original  # noqa: E402

# (analysis tag, English run, Japanese run, model): the eight analyses of PREREG Sections 5 and 6
CONFIGS = [
    ("main", "full_p4", "full_p4", "Qwen2.5-1.5B-Instruct"),
    ("main", "full_p4", "full_p4", "Qwen2.5-3B-Instruct"),
    ("c1_eninst", "full_p4", "c1_eninst", "Qwen2.5-1.5B-Instruct"),
    ("c1_eninst", "full_p4", "c1_eninst", "Qwen2.5-3B-Instruct"),
    ("c2_5shot", "c2_5shot", "c2_5shot", "Qwen2.5-1.5B-Instruct"),
    ("c2_5shot_cap50", "c2_5shot_cap50", "c2_5shot_cap50", "Qwen2.5-3B-Instruct"),
    ("c3_7b", "c3_7b", "c3_7b", "Qwen2.5-7B-Instruct"),
    ("c4_tinyswallow", "c4_tinyswallow", "c4_tinyswallow", "TinySwallow-1.5B-Instruct"),
]
OUT = ROOT / "results" / "exploratory"


def load(tag, run_en, run_ja, model):
    en = pd.read_parquet(ROOT / "results" / run_en / model / "question_probs.parquet")
    ja = pd.read_parquet(ROOT / "results" / run_ja / model / "question_probs.parquet")
    en, ja = en[en.lang == "en"], ja[ja.lang == "ja"]
    d = Data(en, ja, None, None, None)
    lm = {"en": en[en.paired].set_index("item_key").loc[d.keys, "letter_mass"].to_numpy(),
          "ja": ja[ja.paired].set_index("item_key").loc[d.keys, "letter_mass"].to_numpy()}
    return d, lm


# ------------------------------------------------------------------------------------------------ X1
def features(P: np.ndarray, lm: np.ndarray) -> np.ndarray:
    top = -np.sort(-P, axis=1)[:, :3]
    ent = -(P * np.log(np.clip(P, 1e-12, None))).sum(1, keepdims=True)
    return np.hstack([top, ent, np.log(np.clip(lm, 1e-12, None))[:, None]])


def fit_odds(F_en: np.ndarray, F_ja: np.ndarray):
    """Logistic regression EN (0) vs JA (1) on standardised features. Returns a function x -> odds
    (times n_en / n_ja, which is 1 here because the folds are paired) and the in-sample AUC."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    X = np.vstack([F_en, F_ja])
    lab = np.r_[np.zeros(len(F_en)), np.ones(len(F_ja))]
    mu, sd = X.mean(0), X.std(0) + 1e-12
    clf = LogisticRegression(max_iter=1000).fit((X - mu) / sd, lab)

    def odds(F):
        return np.exp(clf.decision_function((F - mu) / sd)) * len(F_en) / len(F_ja)
    return odds, float(roc_auc_score(lab, clf.decision_function((X - mu) / sd)))


def x1_once(d: Data, lm: dict, idx: dict, detail: bool = False):
    acc, diag = {}, []
    F = {lang: features(d.P[lang], lm[lang]) for lang in ("en", "ja")}
    for c in d.folds:
        cal = idx[c]
        test = np.concatenate([idx[f] for f in d.folds if f != c])
        odds, auc = fit_odds(F["en"][cal], F["ja"][cal])
        w_cal, w_test = odds(F["en"][cal]), odds(F["ja"][test])
        if detail:
            ess = w_cal.sum() ** 2 / (w_cal ** 2).sum()
            diag.append({"cal_fold": c, "auc_in_sample": auc, "ess_cal": float(ess), "n_cal": len(cal),
                         "w_test_median": float(np.median(w_test)), "w_test_p99": float(np.quantile(w_test, 0.99))})
        for kind in KINDS:
            s = true_scores(d.P["en"][cal], d.y["en"][cal], kind)
            e1 = SetEval(d.P["en"][test], d.y["en"][test], kind)
            e2 = SetEval(d.P["ja"][test], d.y["ja"][test], kind)
            for a in ALPHAS:
                q = conformal_quantile(s, a)
                vals = {("E1", "coverage"): e1.metrics(q)["coverage"][0],
                        ("E1", "set_size"): e1.metrics(q)["set_size"][0],
                        ("E2", "coverage"): e2.metrics(q)["coverage"][0],
                        ("E2", "set_size"): e2.metrics(q)["set_size"][0],
                        ("E2_estimate_label_free", "coverage"): float((w_cal * (s <= q)).sum() / w_cal.sum())}
                qw = weighted_quantiles(s, w_cal, w_test, a)
                m = rowwise_metrics(d.P["ja"][test], d.y["ja"][test], qw, kind)
                vals.update({("X1", k): v for k, v in m.items()})
                vals[("X1", "inf_threshold")] = float(np.isinf(qw).mean())
                for (e, met), v in vals.items():
                    acc.setdefault((e, kind, a, met), []).append(v)
    out = pd.DataFrame([{"exp": k[0], "kind": k[1], "alpha": k[2], "metric": k[3], "value": float(np.mean(v))}
                        for k, v in acc.items()])
    return (out, pd.DataFrame(diag)) if detail else out


def x1_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    t = df.pivot_table(index=["rep", "kind", "alpha", "metric"], columns="exp", values="value")
    out = []
    for name, f in [("E2-E1", lambda t: t.E2 - t.E1), ("X1-E1", lambda t: t.X1 - t.E1),
                    ("X1-E2", lambda t: t.X1 - t.E2),
                    ("estimate-E2", lambda t: t.E2_estimate_label_free - t.E2)]:
        s = f(t).rename("value").reset_index()
        s["contrast"] = name
        out.append(s.dropna(subset=["value"]))
    return pd.concat(out, ignore_index=True)


def _ci(point, boot, keys):
    g = boot.groupby(keys).value
    ci = pd.DataFrame({"cluster_lo": g.quantile(0.025), "cluster_hi": g.quantile(0.975),
                       "cluster_B": g.count()}).reset_index()
    return point.rename(columns={"value": "estimate"}).drop(columns="rep").merge(ci, on=keys, how="left")


def x1_config(cfg, B: int, seed: int) -> str:
    tag, run_en, run_ja, model = cfg
    t0 = time.time()
    d, lm = load(*cfg)
    point, diag = x1_once(d, lm, d.replicate("point", None)[0], detail=True)
    point["rep"] = -1
    reps = []
    for r in range(B):
        rng = np.random.default_rng([seed, 4, r])  # own stream (main analysis used [seed, 2, ...])
        o = x1_once(d, lm, d.replicate("cluster", rng)[0])
        o["rep"] = r
        reps.append(o)
    boot = pd.concat(reps, ignore_index=True)
    out = OUT / "x1" / tag / model
    out.mkdir(parents=True, exist_ok=True)
    _ci(point, boot, ["exp", "kind", "alpha", "metric"]).to_csv(out / "summary.csv", index=False)
    _ci(x1_contrasts(point), x1_contrasts(boot), ["kind", "alpha", "metric", "contrast"]).to_csv(
        out / "contrasts.csv", index=False)
    diag.to_csv(out / "diagnostics.csv", index=False)
    (out / "meta.json").write_text(json.dumps({"tag": tag, "run_en": run_en, "run_ja": run_ja, "model": model,
                                               "B": B, "seed": seed, "n_pairs": int(len(d.keys)),
                                               "seconds": round(time.time() - t0, 1)}, indent=2))
    return f"{tag}/{model}: {time.time() - t0:.0f} s"


def x1_overview():
    """One row per analysis, LAC alpha 0.1, next to E3 n = 25 from the main analysis files."""
    rows = []
    for tag, _, _, model in CONFIGS:
        s = pd.read_csv(OUT / "x1" / tag / model / "summary.csv")
        c = pd.read_csv(OUT / "x1" / tag / model / "contrasts.csv")
        dg = pd.read_csv(OUT / "x1" / tag / model / "diagnostics.csv")
        e3 = pd.read_csv(ROOT / "results" / "conformal" / tag / model / "summary.csv")

        def g(df, **kw):
            m = np.ones(len(df), bool)
            for k, v in kw.items():
                m &= df[k].to_numpy() == v
            r = df[m]
            assert len(r) == 1, kw
            return r.iloc[0]
        base = dict(kind="lac", alpha=0.1)
        r = {"tag": tag, "model": model}
        for e in ("E1", "E2", "X1"):
            x = g(s, exp=e, metric="coverage", **base)
            r[f"{e}_cov"], r[f"{e}_cov_lo"], r[f"{e}_cov_hi"] = x.estimate, x.cluster_lo, x.cluster_hi
            r[f"{e}_size"] = g(s, exp=e, metric="set_size", **base).estimate
        x = g(s, exp="E2_estimate_label_free", metric="coverage", **base)
        r["E2_label_free_estimate"] = x.estimate
        for name in ("E2-E1", "X1-E1", "estimate-E2"):
            x = g(c, contrast=name, metric="coverage", **base)
            r[name], r[name + "_lo"], r[name + "_hi"] = x.estimate, x.cluster_lo, x.cluster_hi
        x = g(e3, exp="E3", metric="coverage", n_cal=25, **base)
        r["E3_n25_cov"], r["E3_n25_cov_lo"], r["E3_n25_cov_hi"] = x.estimate, x.cluster_lo, x.cluster_hi
        r["E3_n25_size"] = g(e3, exp="E3", metric="set_size", n_cal=25, **base).estimate
        r["auc_in_sample_mean"] = dg.auc_in_sample.mean()
        r["ess_frac_mean"] = (dg.ess_cal / dg.n_cal).mean()
        rows.append(r)
    ov = pd.DataFrame(rows)
    ov.to_csv(OUT / "x1_overview.csv", index=False)
    return ov


# ------------------------------------------------------------------------------------------------ X2
def per_order_probs(run: str, model: str, lang: str) -> pd.DataFrame:
    """Per question: the probability of each original option under each cyclic order, as (N, 4 orders, 4)."""
    files = sorted((ROOT / "results" / run / "cache" / model).glob("part-*.csv"))
    c = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    c = c[c.lang == lang].drop_duplicates(["qid", "perm"])
    p = softmax(c[LOGIT_COLS].to_numpy(np.float64))
    k = c.perm.to_numpy()
    po = np.empty_like(p)
    for kk in range(4):
        m = k == kk
        po[m] = to_original(p[m], kk)
    df = pd.DataFrame(po, columns=PCOLS)
    df["qid"], df["perm"], df["item_key"] = c.qid.to_numpy(), k, c.item_key.to_numpy()
    return df


def x2():
    rows, spread = [], []
    for tag, run_en, run_ja, model in CONFIGS:
        d, _ = load(tag, run_en, run_ja, model)
        pmin = {}
        for lang, run in (("en", run_en), ("ja", run_ja)):
            po = per_order_probs(run, model, lang)
            po = po[po.item_key.isin(set(d.keys))]
            assert po.groupby("item_key").size().eq(4).all()
            arr = po.sort_values(["item_key", "perm"])[PCOLS].to_numpy().reshape(-1, 4, 4)  # (items, order, option)
            keys = po.sort_values(["item_key", "perm"]).item_key.to_numpy()[::4]
            pos = pd.Series(np.arange(len(keys)), index=keys).loc[d.keys].to_numpy()
            arr = arr[pos]
            assert np.allclose(arr.mean(1), d.P[lang], atol=1e-6)  # same averaged probabilities as the analysis
            pmin[lang] = arr.min(1)
            top = d.P[lang].argmax(1)
            spread.append({"tag": tag, "model": model, "lang": lang,
                           "mean_sd_top_option_across_orders": float(arr[np.arange(len(top)), :, top].std(1).mean()),
                           "order_agreement_all4": float((arr.argmax(2) == arr.argmax(2)[:, :1]).all(1).mean())})
        for name, Q in (("lac", d.P), ("worst_order", pmin)):
            cov = {"E1": [], "E2": [], "E1_size": [], "E2_size": []}
            for c in d.folds:
                cal = d.fold == c
                test = ~cal
                s = 1 - Q["en"][cal][np.arange(cal.sum()), d.y["en"][cal]]
                q = conformal_quantile(s, 0.1)
                for e, lang in (("E1", "en"), ("E2", "ja")):
                    sets = (1 - Q[lang][test]) <= q
                    cov[e].append(sets[np.arange(test.sum()), d.y[lang][test]].mean())
                    cov[e + "_size"].append(sets.sum(1).mean())
            rows.append({"tag": tag, "model": model, "score": name, **{k: float(np.mean(v)) for k, v in cov.items()}})
    sc = pd.DataFrame(rows)
    sc["gap"] = sc.E2 - sc.E1
    piv = sc.pivot_table(index=["tag", "model"], columns="score", values="gap")
    piv["abs_gap_reduction"] = piv.lac.abs() - piv.worst_order.abs()
    n_pass = int((piv.abs_gap_reduction >= 0.01).sum())
    out = OUT / "x2"
    out.mkdir(parents=True, exist_ok=True)
    sc.to_csv(out / "screen.csv", index=False)
    piv.reset_index().to_csv(out / "screen_gaps.csv", index=False)
    pd.DataFrame(spread).to_csv(out / "perm_spread.csv", index=False)
    dec = {"rule": "full analysis if |gap| shrinks by >= 0.01 in >= 5 of 8 analyses (LAC alpha 0.1, point)",
           "n_analyses_passing": n_pass, "n_analyses": len(piv), "full_analysis": n_pass >= 5}
    (out / "decision.json").write_text(json.dumps(dec, indent=2))
    print(sc.round(4).to_string(index=False))
    print(piv.round(4).to_string())
    print(pd.DataFrame(spread).round(4).to_string(index=False))
    print(dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["x1", "x2"])
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.what == "x2":
        return x2()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for msg in ex.map(x1_config, CONFIGS, [args.B] * len(CONFIGS), [args.seed] * len(CONFIGS)):
            print(msg, flush=True)
    print(x1_overview().round(4).T.to_string())


if __name__ == "__main__":
    main()
