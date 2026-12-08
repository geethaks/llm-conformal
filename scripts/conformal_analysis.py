"""Phase 3: experiments E1-E6 (PREREG.md) on cached per-question probabilities. No model runs.

Usage (main study):
  python scripts/conformal_analysis.py --run full_p4 --tag main
Robustness check (PREREG 5a):
  python scripts/conformal_analysis.py --run full_p4 --tag robust_lm05 --min-letter-mass 0.5
Secondary conditions (PREREG 6): English and Japanese sides can come from different runs, and the item
set can be restricted to the items of another run (to compare C0 on the same items):
  python scripts/conformal_analysis.py --run-en full_p4 --run-ja c1_eninst --tag c1_eninst

Outputs: results/conformal/<tag>/<model>/
  summary.csv            estimate + subject-cluster and question bootstrap 95% intervals, per
                         experiment x score x alpha (x n for E3) x metric (mean over the 4 calibration folds)
  contrasts.csv          paired differences (E2-E1, E5-E1, E4-E1, E6-E1, E5 share of E2 gap closed)
  e3_spread.csv          E3 coverage across the 4 x 200 (fold x repeat) calibration draws: mean, 5th, 95th pct
  per_subject.csv        coverage and set size per test subject (averaged over its 3 calibration folds)
  per_subject_summary.csv
  test_calibration.csv   accuracy / ECE(15) of each experiment's test sets (mean over folds)
  temperatures.csv       E5 temperature per calibration fold
  hypotheses.csv         PREREG Section 5 decision rules (LAC, alpha 0.1)
  meta.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llmconf.conformal import (KINDS, SetEval, apply_temperature, conformal_quantile,  # noqa: E402
                               fit_temperature, quantiles_rows, true_scores)
from llmconf.metrics import ece  # noqa: E402

ALPHAS = (0.05, 0.1, 0.2)
E3_NS = (25, 50, 100, 250, 500)
E3_REPEATS = 200
PCOLS = ["p_A", "p_B", "p_C", "p_D"]
METRICS = ["coverage", "set_size", "singleton", "empty", "cov_top1_correct", "cov_top1_wrong"]


# ----------------------------------------------------------------------------------------- data
class Data:
    """Paired parallel items (EN and JA rows in the same order) and Japan-specific items."""

    def __init__(self, en: pd.DataFrame, ja: pd.DataFrame, keep_keys: set | None, keep_js: set | None,
                 min_letter_mass: float | None):
        en_p = en[(en.group == "parallel") & en.paired].set_index("item_key")
        ja_p = ja[(ja.group == "parallel") & ja.paired].set_index("item_key")
        keys = en_p.index.intersection(ja_p.index)
        if keep_keys is not None:
            keys = keys.intersection(pd.Index(sorted(keep_keys)))
        js = ja[ja.group == "japan_specific"]
        if keep_js is not None:
            js = js[js.qid.isin(keep_js)]
        self.removed = {}
        if min_letter_mass is not None:
            low = (en_p.loc[keys, "letter_mass"] < min_letter_mass) | (ja_p.loc[keys, "letter_mass"] < min_letter_mass)
            self.removed = {"pairs_removed": int(low.sum()), "pairs_before": int(len(keys)),
                            "js_removed": int((js.letter_mass < min_letter_mass).sum()), "js_before": int(len(js))}
            keys = keys[~low.to_numpy()]
            js = js[js.letter_mass >= min_letter_mass]
        en_p, ja_p = en_p.loc[keys], ja_p.loc[keys]
        order = np.lexsort((en_p.index.to_numpy(), en_p.subject.to_numpy(), en_p.fold.to_numpy()))
        en_p, ja_p = en_p.iloc[order], ja_p.iloc[order]
        assert (en_p.subject.to_numpy() == ja_p.subject.to_numpy()).all()
        self.keys = en_p.index.to_numpy()
        self.subject = en_p.subject.to_numpy()
        self.fold = en_p.fold.astype(int).to_numpy()
        self.P = {"en": en_p[PCOLS].to_numpy(), "ja": ja_p[PCOLS].to_numpy()}
        self.y = {"en": en_p.gold.to_numpy(), "ja": ja_p.gold.to_numpy()}
        js = js.sort_values(["subject", "qid"])
        self.js_P, self.js_y, self.js_subject = js[PCOLS].to_numpy(), js.gold.to_numpy(), js.subject.to_numpy()
        self.folds = sorted(set(self.fold))
        # subject blocks: fold -> list of index arrays (one per subject)
        self.blocks = {f: [np.flatnonzero((self.fold == f) & (self.subject == s))
                           for s in sorted(set(self.subject[self.fold == f]))] for f in self.folds}
        self.js_blocks = [np.flatnonzero(self.js_subject == s) for s in sorted(set(self.js_subject))]

    def replicate(self, kind: str, rng: np.random.Generator | None):
        """Index arrays per fold and for Japan-specific items: identity, subject-cluster or question
        bootstrap. English and Japanese versions share the same indices (pairs move together)."""
        def draw(blocks):
            if kind == "point":
                return np.concatenate(blocks)
            if kind == "cluster":
                pick = rng.integers(0, len(blocks), len(blocks))
                return np.concatenate([blocks[i] for i in pick])
            if kind == "question":
                return np.concatenate([b[rng.integers(0, len(b), len(b))] for b in blocks])
            raise ValueError(kind)
        return {f: draw(self.blocks[f]) for f in self.folds}, (draw(self.js_blocks) if self.js_blocks else None)


# ----------------------------------------------------------------------------------- experiments
def run_once(d: Data, idx: dict, idx_js, rng: np.random.Generator, detail: bool = False):
    """All experiments for one (re)sample. Returns long rows of fold-averaged metrics; with detail=True
    also per-subject rows, E3 per-draw coverages, test calibration and temperatures."""
    acc: dict[tuple, list] = {}
    e3_draws, per_subj, calib, temps = [], [], [], []

    def add(key, m: dict):
        for k, v in m.items():
            acc.setdefault(key + (k,), []).append(v)

    for c in d.folds:
        cal = idx[c]
        test = np.concatenate([idx[f] for f in d.folds if f != c])
        P_en_cal, y_en_cal = d.P["en"][cal], d.y["en"][cal]
        P_ja_cal, y_ja_cal = d.P["ja"][cal], d.y["ja"][cal]
        T = fit_temperature(P_en_cal, y_en_cal)
        P_en_cal_T = apply_temperature(P_en_cal, T)
        tests = {"E1": (d.P["en"][test], d.y["en"][test]),
                 "E2": (d.P["ja"][test], d.y["ja"][test]),
                 "E5": (apply_temperature(d.P["ja"][test], T), d.y["ja"][test])}
        if idx_js is not None:
            tests["E6"] = (d.js_P[idx_js], d.js_y[idx_js])
        if detail:
            temps.append({"cal_fold": c, "temperature": T})
            for e, (P, y) in tests.items():
                calib.append({"exp": e, "cal_fold": c, "n_test": len(y), "accuracy": float((P.argmax(1) == y).mean()),
                              "ece15": ece(P.max(1), (P.argmax(1) == y).astype(float))})
        # E3 calibration draws: the same random order is used for every n (nested samples)
        perm = rng.random((E3_REPEATS, len(cal))).argsort(axis=1)
        for kind in KINDS:
            s_en = true_scores(P_en_cal, y_en_cal, kind)
            s_en_T = true_scores(P_en_cal_T, y_en_cal, kind)
            s_ja = true_scores(P_ja_cal, y_ja_cal, kind)
            ev = {e: SetEval(P, y, kind) for e, (P, y) in tests.items()}
            for a in ALPHAS:
                q_en, q_en_T, q_ja = (conformal_quantile(s, a) for s in (s_en, s_en_T, s_ja))
                add(("E1", kind, a, 0), {k: v[0] for k, v in ev["E1"].metrics(q_en).items()})
                add(("E2", kind, a, 0), {k: v[0] for k, v in ev["E2"].metrics(q_en).items()})
                add(("E4", kind, a, 0), {k: v[0] for k, v in ev["E2"].metrics(q_ja).items()})
                add(("E5", kind, a, 0), {k: v[0] for k, v in ev["E5"].metrics(q_en_T).items()})
                if "E6" in ev:
                    add(("E6", kind, a, 0), {k: v[0] for k, v in ev["E6"].metrics(q_en).items()})
                for n in E3_NS:
                    if n > len(cal):
                        continue
                    qs = quantiles_rows(s_ja[perm[:, :n]], a)
                    m = ev["E2"].metrics(qs)
                    add(("E3", kind, a, n), {k: float(np.nanmean(v)) for k, v in m.items()})
                    if detail:
                        e3_draws.append(pd.DataFrame({"kind": kind, "alpha": a, "n_cal": n, "cal_fold": c,
                                                      "coverage": m["coverage"], "set_size": m["set_size"]}))
                if detail:
                    for e, q, (P, y), subj in [("E1", q_en, tests["E1"], d.subject[test]),
                                               ("E2", q_en, tests["E2"], d.subject[test]),
                                               ("E4", q_ja, tests["E2"], d.subject[test]),
                                               ("E5", q_en_T, tests["E5"], d.subject[test])] + (
                            [("E6", q_en, tests["E6"], d.js_subject[idx_js])] if "E6" in tests else []):
                        for s in np.unique(subj):
                            msk = subj == s
                            mm = SetEval(P[msk], y[msk], kind).metrics(q)
                            per_subj.append({"exp": e, "kind": kind, "alpha": a, "cal_fold": c, "subject": s,
                                             "n": int(msk.sum()), "coverage": mm["coverage"][0],
                                             "set_size": mm["set_size"][0]})
    rows = [{"exp": k[0], "kind": k[1], "alpha": k[2], "n_cal": k[3], "metric": k[4], "value": float(np.mean(v))}
            for k, v in acc.items()]
    out = pd.DataFrame(rows)
    if not detail:
        return out
    return out, (pd.concat(e3_draws) if e3_draws else pd.DataFrame()), pd.DataFrame(per_subj), \
        pd.DataFrame(calib), pd.DataFrame(temps)


def contrasts(df: pd.DataFrame) -> pd.DataFrame:
    """Paired differences computed within each (re)sample. df has columns rep, exp, kind, alpha, n_cal, metric, value."""
    base = df[df.n_cal == 0].pivot_table(index=["rep", "kind", "alpha", "metric"], columns="exp", values="value")
    out = []
    for name, f in [("E2-E1", lambda t: t.E2 - t.E1), ("E5-E1", lambda t: t.E5 - t.E1),
                    ("E4-E1", lambda t: t.E4 - t.E1), ("E5-E2", lambda t: t.E5 - t.E2),
                    ("E6-E1", lambda t: t.E6 - t.E1 if "E6" in t else np.nan * t.E1),
                    ("E5 share of E2 gap closed", lambda t: (t.E5 - t.E2) / (t.E1 - t.E2))]:
        s = f(base).rename("value").reset_index()
        s["contrast"] = name
        out.append(s)
    return pd.concat(out, ignore_index=True)


def interval_table(point: pd.DataFrame, boots: dict[str, pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    out = point.rename(columns={"value": "estimate"}).drop(columns="rep", errors="ignore")
    for name, b in boots.items():
        g = b.groupby(keys).value
        ci = pd.DataFrame({f"{name}_lo": g.quantile(0.025), f"{name}_hi": g.quantile(0.975),
                           f"{name}_B": g.count()}).reset_index()
        out = out.merge(ci, on=keys, how="left")
    return out


def hypotheses(summary: pd.DataFrame, con: pd.DataFrame, e3: pd.DataFrame) -> pd.DataFrame:
    """PREREG Section 5 decision rules, LAC, alpha = 0.1."""
    def get(exp, metric="coverage", n=0):
        r = summary[(summary.exp == exp) & (summary.kind == "lac") & (summary.alpha == 0.1)
                    & (summary.n_cal == n) & (summary.metric == metric)]
        return r.iloc[0] if len(r) else None

    def getc(name):
        r = con[(con.contrast == name) & (con.kind == "lac") & (con.alpha == 0.1) & (con.metric == "coverage")]
        return r.iloc[0] if len(r) else None

    rows = []
    e1, e4 = get("E1"), get("E4")
    rows.append({"hypothesis": "H1 |cov(E1)-0.90| <= 0.02", "estimate": e1.estimate,
                 "ci": f"[{e1.cluster_lo:.4f}, {e1.cluster_hi:.4f}]",
                 "verdict": "support" if abs(e1.estimate - 0.9) <= 0.02 else "contradiction"})
    g = getc("E2-E1")
    if g.cluster_hi < 0 and g.estimate < -0.02:
        v = "support"
    elif g.cluster_lo <= 0 <= g.cluster_hi or g.estimate >= 0:
        v = "contradiction"
    else:
        v = "statistically clear but small drop"
    rows.append({"hypothesis": "H2 cov(E2)-cov(E1) < 0 (CI below 0 and estimate < -0.02)", "estimate": g.estimate,
                 "ci": f"[{g.cluster_lo:.4f}, {g.cluster_hi:.4f}]", "verdict": v})
    rows.append({"hypothesis": "H3 |cov(E4)-0.90| <= 0.02", "estimate": e4.estimate,
                 "ci": f"[{e4.cluster_lo:.4f}, {e4.cluster_hi:.4f}]",
                 "verdict": "support" if abs(e4.estimate - 0.9) <= 0.02 else "contradiction"})
    lac = summary[(summary.exp == "E3") & (summary.kind == "lac") & (summary.alpha == 0.1) & (summary.metric == "coverage")]
    ok = lac[lac.estimate >= 0.89].n_cal
    nstar = int(ok.min()) if len(ok) else None
    rows.append({"hypothesis": "H4 n* (smallest n with mean E3 coverage >= 0.89) <= 100", "estimate": nstar,
                 "ci": "", "verdict": "support" if nstar is not None and nstar <= 100 else "contradiction"})
    g5, s5 = getc("E5-E1"), getc("E5 share of E2 gap closed")
    contra = s5.estimate >= 0.5 and abs(g5.estimate) <= 0.02
    rows.append({"hypothesis": "H5 temperature scaling does not fix the shift (E5 below E1 by > 0.02 or closes < 1/2 of the E2 gap)",
                 "estimate": g5.estimate, "ci": f"E5-E1 [{g5.cluster_lo:.4f}, {g5.cluster_hi:.4f}]; share closed {s5.estimate:.3f}",
                 "verdict": "contradiction" if contra else "support"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- main
def _boot_chunk(d: Data, bname: str, seed: int, bi: int, reps: list[int]) -> pd.DataFrame:
    """Bootstrap replicates; replicate r always uses the random stream [seed, 2, bi, r], so results do
    not depend on the number of worker processes."""
    out = []
    for r in reps:
        rng = np.random.default_rng([seed, 2, bi, r])
        idx, idx_js = d.replicate(bname, rng)
        o = run_once(d, idx, idx_js, rng)
        o["rep"] = r
        out.append(o)
    return pd.concat(out, ignore_index=True)


def analyse(d: Data, B: int, seed: int, boots: list[str], log, workers: int = 8) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    point, e3_draws, per_subj, calib, temps = run_once(d, *d.replicate("point", None),
                                                       np.random.default_rng([seed, 3]), detail=True)
    point["rep"] = -1
    keys = ["exp", "kind", "alpha", "n_cal", "metric"]
    bres, bcon = {}, {}
    from concurrent.futures import ProcessPoolExecutor
    for bi, bname in enumerate(boots):
        chunks = [list(range(i, min(i + 25, B))) for i in range(0, B, 25)]
        reps = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for part in ex.map(_boot_chunk, [d] * len(chunks), [bname] * len(chunks), [seed] * len(chunks),
                               [bi] * len(chunks), chunks):
                reps.append(part)
        log(f"  {bname} bootstrap {B} replicates done ({time.time() - t0:.0f} s)")
        bres[bname] = pd.concat(reps, ignore_index=True)
        bcon[bname] = contrasts(bres[bname])
    summary = interval_table(point, bres, keys)
    con = interval_table(contrasts(point), bcon, ["kind", "alpha", "metric", "contrast"])
    con = con[["contrast", "kind", "alpha", "metric"] + [c for c in con.columns
                                                         if c not in ("contrast", "kind", "alpha", "metric")]]
    if e3_draws.empty:  # every E3 n exceeds the calibration fold (tiny smoke-test runs)
        e3_draws = pd.DataFrame(columns=["kind", "alpha", "n_cal", "cal_fold", "coverage", "set_size"])
    e3s = (e3_draws.groupby(["kind", "alpha", "n_cal"]).coverage
           .agg(mean="mean", p05=lambda s: s.quantile(0.05), p95=lambda s: s.quantile(0.95),
                frac_below_nominal_minus_002="size").reset_index())
    # fraction of single calibration draws whose coverage is below nominal - 0.02
    e3s["frac_below_nominal_minus_002"] = [
        float((e3_draws[(e3_draws.kind == r.kind) & (e3_draws.alpha == r.alpha) & (e3_draws.n_cal == r.n_cal)].coverage
               < 1 - r.alpha - 0.02).mean()) for r in e3s.itertuples()]
    ps = per_subj.groupby(["exp", "kind", "alpha", "subject"]).agg(n=("n", "first"), coverage=("coverage", "mean"),
                                                                    set_size=("set_size", "mean")).reset_index()
    pss = ps.groupby(["exp", "kind", "alpha"]).apply(lambda g: pd.Series({
        "n_subjects": len(g), "min": g.coverage.min(), "p10": g.coverage.quantile(0.1),
        "median": g.coverage.median(), "p90": g.coverage.quantile(0.9), "max": g.coverage.max(),
        "frac_below_nominal_minus_005": float((g.coverage < 1 - g.name[2] - 0.05).mean())}),
        include_groups=False).reset_index()
    cal = calib.groupby("exp")[["n_test", "accuracy", "ece15"]].mean().reset_index()
    return {"summary": summary, "contrasts": con, "e3_spread": e3s, "per_subject": ps,
            "per_subject_summary": pss, "test_calibration": cal, "temperatures": temps,
            "hypotheses": hypotheses(summary, con, e3s), "_seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run for both languages (default for --run-en/--run-ja)")
    ap.add_argument("--run-en")
    ap.add_argument("--run-ja")
    ap.add_argument("--models", nargs="+", help="model slugs (default: all in the JA run)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--restrict-items", help="items.csv of another run: keep only its item_keys / qids")
    ap.add_argument("--exclude-shots", help="shots.csv of a few-shot run: drop these items")
    ap.add_argument("--min-letter-mass", type=float)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--boots", nargs="+", default=["cluster", "question"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    run_en, run_ja = args.run_en or args.run, args.run_ja or args.run
    models = args.models or sorted(p.name for p in (ROOT / "results" / run_ja).iterdir()
                                   if (p / "question_probs.parquet").exists())
    keep_keys = keep_js = None
    if args.restrict_items:
        it = pd.read_csv(ROOT / args.restrict_items)
        keep_keys = set(it[it.paired].item_key)
        keep_js = set(it[it.group == "japan_specific"].qid)
    drop = None
    if args.exclude_shots:
        sh = pd.read_csv(ROOT / args.exclude_shots)
        drop = (set(sh[sh.group == "parallel"].item_key), set(sh[sh.group == "japan_specific"].qid))

    for m in models:
        out = ROOT / "results" / "conformal" / args.tag / m
        out.mkdir(parents=True, exist_ok=True)
        en = pd.read_parquet(ROOT / "results" / run_en / m / "question_probs.parquet")
        ja = pd.read_parquet(ROOT / "results" / run_ja / m / "question_probs.parquet")
        en = en[en.lang == "en"]
        ja = ja[ja.lang == "ja"]
        if drop:
            en = en[~en.item_key.isin(drop[0])]
            ja = ja[~ja.item_key.isin(drop[0]) & ~ja.qid.isin(drop[1])]
        d = Data(en, ja, keep_keys, keep_js, args.min_letter_mass)
        print(f"[{args.tag}] {m}: {len(d.keys)} pairs, {len(d.js_y)} Japan-specific, removed {d.removed}", flush=True)
        res = analyse(d, args.B, args.seed, args.boots, lambda s: print(s, flush=True), args.workers)
        for k, v in res.items():
            if not k.startswith("_"):
                v.to_csv(out / f"{k}.csv", index=False)
        meta = {"tag": args.tag, "model": m, "run_en": run_en, "run_ja": run_ja, "restrict_items": args.restrict_items,
                "exclude_shots": args.exclude_shots, "min_letter_mass": args.min_letter_mass, "B": args.B,
                "boots": args.boots, "seed": args.seed, "alphas": ALPHAS, "e3_ns": E3_NS, "e3_repeats": E3_REPEATS,
                "n_pairs": int(len(d.keys)), "n_japan_specific": int(len(d.js_y)), "removed": d.removed,
                "seconds": round(res["_seconds"], 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(res["hypotheses"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
