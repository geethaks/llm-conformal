"""Phase 4: figures and tables from saved results only (no model runs, no new statistics).

  python scripts/make_figures.py

Reads results/conformal/<tag>/<model>/*.csv, results/exploratory/, and the cached question_probs.parquet
(for the reliability diagrams and the accuracy / ECE columns). Writes results/figures/*.png and
results/tables/*.{csv,md}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from exploratory_shift import CONFIGS, load  # noqa: E402
from llmconf.metrics import ece, reliability  # noqa: E402

FIG, TAB = ROOT / "results" / "figures", ROOT / "results" / "tables"
CONF = ROOT / "results" / "conformal"
# Reference palette (dataviz skill, references/palette.md), first three categorical slots: these pass the
# all-pairs colour-vision checks, so no chart uses more than three series colours.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
LABEL = {("main", "Qwen2.5-1.5B-Instruct"): "Qwen2.5-1.5B",
         ("main", "Qwen2.5-3B-Instruct"): "Qwen2.5-3B",
         ("c1_eninst", "Qwen2.5-1.5B-Instruct"): "1.5B, English instruction (C1)",
         ("c1_eninst", "Qwen2.5-3B-Instruct"): "3B, English instruction (C1)",
         ("c2_5shot", "Qwen2.5-1.5B-Instruct"): "1.5B, 5-shot (C2)",
         ("c2_5shot_cap50", "Qwen2.5-3B-Instruct"): "3B, 5-shot, 50/subject (C2)",
         ("c3_7b", "Qwen2.5-7B-Instruct"): "Qwen2.5-7B (C3)",
         ("c4_tinyswallow", "TinySwallow-1.5B-Instruct"): "TinySwallow-1.5B (C4)"}
# the four models with the plain prompt
PLAIN = [("main", "Qwen2.5-1.5B-Instruct"), ("main", "Qwen2.5-3B-Instruct"),
         ("c3_7b", "Qwen2.5-7B-Instruct"), ("c4_tinyswallow", "TinySwallow-1.5B-Instruct")]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.edgecolor": NEUTRAL, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2,
})


def summ(tag, model):
    return pd.read_csv(CONF / tag / model / "summary.csv")


def pick(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= df[k].to_numpy() == v
    r = df[m]
    assert len(r) == 1, (kw, len(r))
    return r.iloc[0]


def interval(ax, x, y, lo, hi, color, horizontal=False, **kw):
    """Point plus its 95% interval drawn from the bounds (a percentile bootstrap interval need not
    contain the point estimate, so error-bar offsets are not used)."""
    x, y, lo, hi = map(np.atleast_1d, (x, y, lo, hi))
    if horizontal:
        ax.hlines(y, lo, hi, color=color, lw=1.5)
    else:
        ax.vlines(x, lo, hi, color=color, lw=1.5)
    ax.plot(x, y, color=color, **kw)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", FIG / name)


# ----------------------------------------------------------------------------- 1 coverage vs target
def fig_coverage_vs_target():
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    series = [("E1", "E1 English → English", BLUE, -0.006), ("E2", "E2 English → Japanese", ORANGE, 0.0),
              ("E4", "E4 Japanese → Japanese", AQUA, 0.006)]
    for ax, (tag, model) in zip(axes, PLAIN):
        s = summ(tag, model)
        for e, lab, col, dx in series:
            xs, ys, lo, hi = [], [], [], []
            for a in (0.05, 0.1, 0.2):
                r = pick(s, exp=e, kind="lac", alpha=a, n_cal=0, metric="coverage")
                xs.append(1 - a + dx); ys.append(r.estimate - (1 - a))
                lo.append(r.cluster_lo - (1 - a)); hi.append(r.cluster_hi - (1 - a))
            interval(ax, xs, ys, lo, hi, col, marker="o", ls="none", ms=5, label=lab)
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xticks([0.8, 0.9, 0.95]); ax.set_xticklabels(["0.80", "0.90", "0.95"])
        ax.set_title(LABEL[(tag, model)], loc="left")
        ax.set_xlabel("target coverage 1 − α")
    axes[0].set_ylabel("coverage − target")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("LAC coverage minus target, plain prompt (95% subject-cluster bootstrap intervals)",
                 x=0.01, y=1.06, ha="left", fontsize=10)
    save(fig, "coverage_vs_target.png")


# ----------------------------------------------------------------------------- 2 E3 coverage vs n
def fig_e3():
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    for ax, (tag, model) in zip(axes, PLAIN):
        s, sp = summ(tag, model), pd.read_csv(CONF / tag / model / "e3_spread.csv")
        sp = sp[(sp.kind == "lac") & (sp.alpha == 0.1)].sort_values("n_cal")
        e3 = s[(s.exp == "E3") & (s.kind == "lac") & (s.alpha == 0.1) & (s.metric == "coverage")].sort_values("n_cal")
        ax.fill_between(sp.n_cal, sp.p05, sp.p95, color=ORANGE, alpha=0.18, lw=0,
                        label="single draws, 5th–95th pct")
        interval(ax, e3.n_cal, e3.estimate, e3.cluster_lo, e3.cluster_hi, ORANGE, marker="o", ms=5,
                 label="mean over draws (95% CI)")
        e2 = pick(s, exp="E2", kind="lac", alpha=0.1, n_cal=0, metric="coverage").estimate
        ax.axhline(0.9, color=TEXT2, lw=1)
        ax.axhline(e2, color=BLUE, lw=1.5, ls="--", label="E2: English calibration")
        ax.set_xscale("log"); ax.set_xticks([25, 50, 100, 250, 500]); ax.set_xticklabels(["25", "50", "100", "250", "500"])
        ax.minorticks_off()
        ax.set_title(LABEL[(tag, model)], loc="left"); ax.set_xlabel("Japanese calibration size n")
    axes[0].set_ylabel("Japanese test coverage (target 0.90)")
    axes[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle("E3: coverage when calibrating on n Japanese questions (LAC, α = 0.1)", x=0.01, y=1.06, ha="left", fontsize=10)
    save(fig, "e3_coverage_vs_n.png")


# ----------------------------------------------------------------------------- 3 reliability
def fig_reliability():
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    for ax, (tag, model) in zip(axes, PLAIN):
        cfg = next(c for c in CONFIGS if c[0] == tag and c[3] == model)
        d, _ = load(*cfg)
        ax.plot([0, 1], [0, 1], color=TEXT2, lw=1)
        for lang, col, lab in (("en", BLUE, "English"), ("ja", ORANGE, "Japanese")):
            P, y = d.P[lang], d.y[lang]
            conf, corr = P.max(1), (P.argmax(1) == y).astype(float)
            r = reliability(conf, corr)
            r = r[r.n >= 20]
            ax.plot(r.mean_conf, r.acc, "-o", color=col, ms=4,
                    label=f"{lab} (ECE {ece(conf, corr):.3f})")
        ax.set_xlim(0.2, 1); ax.set_ylim(0, 1)
        ax.set_title(LABEL[(tag, model)], loc="left"); ax.set_xlabel("top-1 confidence")
        ax.legend(loc="lower right", fontsize=7.5)
    axes[0].set_ylabel("accuracy")
    fig.suptitle("Reliability, paired parallel questions (15 bins, bins with ≥ 20 questions)", x=0.01, y=1.06, ha="left", fontsize=10)
    save(fig, "reliability_en_vs_ja.png")


# ----------------------------------------------------------------------------- 4 per-subject coverage
def fig_per_subject():
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    bins = np.arange(0.60, 1.0001, 0.02)
    for ax, (tag, model) in zip(axes, PLAIN):
        ps = pd.read_csv(CONF / tag / model / "per_subject.csv")
        ps = ps[(ps.kind == "lac") & (ps.alpha == 0.1)]
        for e, col, lab in (("E1", BLUE, "E1 English"), ("E2", ORANGE, "E2 Japanese")):
            v = np.clip(ps[ps.exp == e].coverage.to_numpy(), bins[0], bins[-1])
            ax.hist(v, bins=bins, histtype="step", color=col, lw=2,
                    label=f"{lab}: {np.mean(v < 0.85):.0%} below 0.85")
        ax.axvline(0.9, color=TEXT2, lw=1)
        ax.set_ylim(0, 20)
        ax.set_title(LABEL[(tag, model)], loc="left"); ax.set_xlabel("coverage of a test subject")
        ax.legend(loc="upper left", fontsize=7.5)
    axes[0].set_ylabel("subjects (of 51)")
    fig.suptitle("Per-subject coverage, English calibration (LAC, α = 0.1; values below 0.60 shown at 0.60)",
                 x=0.01, y=1.06, ha="left", fontsize=10)
    save(fig, "per_subject_coverage.png")


# ----------------------------------------------------------------------------- 5 set size vs coverage
def fig_size_vs_coverage():
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    for ax, (tag, model) in zip(axes, PLAIN):
        s = summ(tag, model)

        def pt(e, n=0):
            c = pick(s, exp=e, kind="lac", alpha=0.1, n_cal=n, metric="coverage").estimate
            z = pick(s, exp=e, kind="lac", alpha=0.1, n_cal=n, metric="set_size").estimate
            return z, c
        e3 = [pt("E3", n) for n in (25, 50, 100, 250, 500)]
        ax.plot([p[0] for p in e3], [p[1] for p in e3], "-o", color=NEUTRAL, ms=4, lw=1.5, label="E3, n = 25 … 500")
        for (z, c), n in zip(e3, (25, 50, 100, 250, 500)):
            if n in (25, 500):
                ax.annotate(f"n={n}", (z, c), textcoords="offset points", xytext=(4, -9), fontsize=7, color=TEXT2)
        for e, col, lab in (("E1", BLUE, "E1 English"), ("E2", ORANGE, "E2 Japanese, English cal."),
                            ("E4", AQUA, "E4 Japanese, Japanese cal.")):
            z, c = pt(e)
            ax.plot(z, c, "o", color=col, ms=7, mec="white", mew=1.5, label=lab)
        ax.axhline(0.9, color=TEXT2, lw=1)
        ax.margins(x=0.15)
        ax.set_title(LABEL[(tag, model)], loc="left"); ax.set_xlabel("mean set size (options)")
    axes[0].set_ylabel("coverage")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.suptitle("Set size vs coverage (LAC, α = 0.1)", x=0.01, y=1.06, ha="left", fontsize=10)
    save(fig, "set_size_vs_coverage.png")


# ----------------------------------------------------------------------------- 6 gap by condition
def fig_gaps():
    ov = pd.read_csv(ROOT / "results" / "exploratory" / "x1_overview.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ylab = []
    for i, r in enumerate(ov.itertuples()):
        y = len(ov) - 1 - i
        ylab.append((y, LABEL[(r.tag, r.model)]))
        g = ov.loc[i]
        interval(ax, g["E2-E1"], y + 0.12, g["E2-E1_lo"], g["E2-E1_hi"], ORANGE, horizontal=True, marker="o",
                 ls="none", ms=5, label="E2 − E1: English calibration" if i == 0 else None)
        interval(ax, g["X1-E1"], y - 0.12, g["X1-E1_lo"], g["X1-E1_hi"], AQUA, horizontal=True, marker="s",
                 ls="none", ms=5, label="X1 − E1: + label-free reweighting (exploratory)" if i == 0 else None)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.axvspan(-0.02, 0.02, color=GRID, alpha=0.6, lw=0)
    ax.set_yticks([y for y, _ in ylab]); ax.set_yticklabels([l for _, l in ylab])
    ax.set_xlabel("Japanese coverage − English coverage (LAC, α = 0.1); shaded: ±0.02")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=7.5, bbox_to_anchor=(0, 1.0), ncol=1)
    save(fig, "coverage_gap_by_condition.png")


SHORT = {("main", "Qwen2.5-1.5B-Instruct"): ("1.5B", -7, -3, "right"),
         ("c1_eninst", "Qwen2.5-1.5B-Instruct"): ("1.5B C1", -7, -3, "right"),
         ("c2_5shot", "Qwen2.5-1.5B-Instruct"): ("1.5B C2", 7, -3, "left"),
         ("main", "Qwen2.5-3B-Instruct"): ("3B", 7, -3, "left"),
         ("c1_eninst", "Qwen2.5-3B-Instruct"): ("3B C1", 7, -3, "left"),
         ("c2_5shot_cap50", "Qwen2.5-3B-Instruct"): ("3B C2", 7, -3, "left"),
         ("c3_7b", "Qwen2.5-7B-Instruct"): ("7B", 7, -3, "left"),
         ("c4_tinyswallow", "TinySwallow-1.5B-Instruct"): ("TinySwallow", -7, -3, "right")}


def fig_s1():
    """PREREG S1: accuracy gap vs coverage gap, descriptive (8 points)."""
    ov = pd.read_csv(ROOT / "results" / "exploratory" / "x1_overview.csv")
    tab = pd.read_csv(TAB / "summary_table.csv")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for r in ov.itertuples():
        t = tab[(tab.tag == r.tag) & (tab.model == r.model)]
        dacc = t[t.language == "ja"].accuracy.iloc[0] - t[t.language == "en"].accuracy.iloc[0]
        g = ov[(ov.tag == r.tag) & (ov.model == r.model)].iloc[0]
        interval(ax, dacc, g["E2-E1"], g["E2-E1_lo"], g["E2-E1_hi"], ORANGE, marker="o", ls="none", ms=5)
        lab, dx, dy, ha = SHORT[(r.tag, r.model)]
        ax.annotate(lab, (dacc, g["E2-E1"]), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7, color=TEXT2, ha=ha)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xlim(-0.175, -0.045)
    ax.set_xlabel("accuracy gap, Japanese − English (paired items)")
    ax.set_ylabel("coverage gap E2 − E1 (95% CI)")
    ax.set_title("Accuracy gap vs coverage gap (LAC, α = 0.1; descriptive, 8 analyses)\n"
                 "C1 = English instruction, C2 = 5-shot; no label = plain prompt", loc="left", fontsize=9)
    save(fig, "accuracy_gap_vs_coverage_gap.png")


# ----------------------------------------------------------------------------- tables
def summary_table():
    rows = []
    for tag, run_en, run_ja, model in CONFIGS:
        d, _ = load(tag, run_en, run_ja, model)
        s = summ(tag, model)

        def g(e, metric="coverage", n=0, kind="lac"):
            return pick(s, exp=e, kind=kind, alpha=0.1, n_cal=n, metric=metric)
        for lang in ("en", "ja"):
            P, y = d.P[lang], d.y[lang]
            corr = (P.argmax(1) == y).astype(float)
            r = {"tag": tag, "model": model, "analysis": LABEL[(tag, model)], "language": lang, "n_items": len(y),
                 "accuracy": corr.mean(), "ece15": ece(P.max(1), corr)}
            exps = [("E1", 0)] if lang == "en" else [("E2", 0), ("E3", 100), ("E4", 0)]
            for e, n in exps:
                c = g(e, n=n)
                name = f"{e}_n100" if e == "E3" else e
                r[f"{name}_cov"], r[f"{name}_cov_lo"], r[f"{name}_cov_hi"] = c.estimate, c.cluster_lo, c.cluster_hi
                r[f"{name}_set_size"] = g(e, "set_size", n).estimate
            rows.append(r)
    t = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    t.to_csv(TAB / "summary_table.csv", index=False)

    def ci(r, k):
        v = r.get(f"{k}_cov")
        return "" if pd.isna(v) else f"{v:.3f} [{r[f'{k}_cov_lo']:.3f}, {r[f'{k}_cov_hi']:.3f}] / {r[f'{k}_set_size']:.2f}"
    lines = ["| analysis | lang | n | accuracy | ECE | E1 | E2 | E3 (n=100) | E4 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in t.to_dict("records"):
        lines.append(f"| {r['analysis']} | {r['language'].upper()} | {r['n_items']} | {r['accuracy']:.3f} | "
                     f"{r['ece15']:.3f} | {ci(r, 'E1')} | {ci(r, 'E2')} | {ci(r, 'E3_n100')} | {ci(r, 'E4')} |")
    note = ("\nCoverage at α = 0.1 (LAC), mean over the 4 calibration folds, [95% subject-cluster bootstrap "
            "interval] / mean set size. E1 is English test coverage; E2, E3 and E4 are Japanese test coverage. "
            "Accuracy and ECE(15) on the paired parallel items of each analysis.\n")
    (TAB / "summary_table.md").write_text("\n".join(lines) + "\n" + note, encoding="utf-8")
    print("wrote", TAB / "summary_table.csv", TAB / "summary_table.md")
    return t


def gap_table():
    """E2 - E1 for LAC and APS at every alpha, per analysis, from contrasts.csv."""
    rows = []
    for tag, _, _, model in CONFIGS:
        c = pd.read_csv(CONF / tag / model / "contrasts.csv")
        h = pd.read_csv(CONF / tag / model / "hypotheses.csv")
        for kind in ("lac", "aps"):
            for a in (0.05, 0.1, 0.2):
                r = pick(c, contrast="E2-E1", kind=kind, alpha=a, metric="coverage")
                rows.append({"tag": tag, "model": model, "analysis": LABEL[(tag, model)], "kind": kind, "alpha": a,
                             "gap": r.estimate, "lo": r.cluster_lo, "hi": r.cluster_hi,
                             "H2_verdict_lac_0.1": h.verdict.iloc[1] if (kind == "lac" and a == 0.1) else ""})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "coverage_gap_table.csv", index=False)
    w = t.assign(cell=[f"{g:+.3f} [{lo:+.3f}, {hi:+.3f}]" for g, lo, hi in zip(t.gap, t.lo, t.hi)])
    p = w.pivot_table(index="analysis", columns=["kind", "alpha"], values="cell", aggfunc="first", sort=False)
    lines = ["| analysis | " + " | ".join(f"{k.upper()} α={a}" for k, a in p.columns) + " |",
             "|---|" + "---|" * len(p.columns)]
    for idx, r in p.iterrows():
        lines.append(f"| {idx} | " + " | ".join(r.values) + " |")
    (TAB / "coverage_gap_table.md").write_text("\n".join(lines) + "\n\nE2 − E1 coverage, [95% subject-cluster "
                                                "bootstrap interval].\n", encoding="utf-8")
    print("wrote", TAB / "coverage_gap_table.csv")


def hypotheses_table():
    """PREREG Section 5 verdicts (LAC, alpha 0.1) for every analysis, from hypotheses.csv."""
    rows = []
    for tag, _, _, model in CONFIGS:
        h = pd.read_csv(CONF / tag / model / "hypotheses.csv")
        r = {"tag": tag, "model": model, "analysis": LABEL[(tag, model)]}
        for i, name in enumerate(["H1", "H2", "H3", "H4", "H5"]):
            r[f"{name}_estimate"], r[f"{name}_ci"], r[f"{name}_verdict"] = h.estimate[i], h.ci[i], h.verdict[i]
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "hypotheses_table.csv", index=False)

    def cell(r, k, fmt):
        v = r[f"{k}_estimate"]
        return f"{format(v, fmt) if pd.notna(v) else '—'} {r[f'{k}_verdict']}"
    lines = ["| analysis | H1 cov(E1) | H2 E2 − E1 [95% CI] | H3 cov(E4) | H4 n* | H5 E5 − E1 |",
             "|---|---|---|---|---|---|"]
    for r in t.to_dict("records"):
        lines.append(f"| {r['analysis']} | {cell(r, 'H1', '.3f')} | {r['H2_estimate']:+.3f} {r['H2_ci']} "
                     f"**{r['H2_verdict']}** | {cell(r, 'H3', '.3f')} | {cell(r, 'H4', '.0f')} | {cell(r, 'H5', '+.3f')} |")
    (TAB / "hypotheses_table.md").write_text("\n".join(lines) + "\n\nDecision rules: PREREG.md Section 5 "
                                              "(LAC, α = 0.1). Only the first two rows are the preregistered main "
                                              "study; the others apply the same rules to the secondary conditions.\n",
                                              encoding="utf-8")
    print("wrote", TAB / "hypotheses_table.csv")


def main():
    t = summary_table()
    gap_table()
    hypotheses_table()
    fig_coverage_vs_target()
    fig_e3()
    fig_reliability()
    fig_per_subject()
    fig_size_vs_coverage()
    fig_gaps()
    fig_s1()
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
