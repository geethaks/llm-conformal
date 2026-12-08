# PREREG: English-calibrated conformal prediction sets under a shift to Japanese

Written 2026-12-07, before any conformal prediction set, coverage or set-size number was computed on
real data. **This file is not edited after the analysis starts.** Any change of plan is logged with a
date and a reason in the DEVIATIONS section at the end, which is the only part that grows.

## 0. What had been seen when this was written

To be transparent about what the predictions below could have been influenced by:

- Phase 1: data counts, the subject mapping, the question alignment (all 6,797 translated JMMLU
  questions are paired with an MMLU test question), the 4 subject folds.
- Phase 2 (`results/full_p4/`): accuracy, ECE(15), NLL, mean confidence and letter mass per language
  for Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct, with 4 cyclic permutations. Japanese accuracy is
  lower than English for both models (paired), and Japanese ECE is higher. The *direction* of H2
  below was therefore formed after seeing that Japanese is worse; it is not a blind prediction.
- Nothing from the secondary conditions (Section 6) has been run at all.
- No conformal quantity (threshold, coverage, set size) has been computed on real data.

## 1. Data, units and splits (fixed in Phase 1)

- Primary: the 51 parallel subjects. Each item exists in English (MMLU test) and Japanese (JMMLU
  translation): 6,797 pairs (`item_key`). Japan-specific JMMLU subjects (739 questions) are used only
  in E6 and are labelled secondary everywhere.
- Subjects are grouped into 4 folds (`configs/folds.yaml`, seed 0). In every experiment below,
  calibration and test subjects are disjoint: calibration uses fold c, testing uses the other three
  folds, for c = 0..3. Each reported number is the mean over the 4 choices of c unless stated.
- Per-question probabilities: the 4-option softmax over letter logits, mapped back to the original
  options and averaged over the 4 cyclic permutations (`question_probs.parquet`). Nothing is re-run
  for this phase except where Section 6 adds new scoring runs.

## 2. Methods

- Split conformal prediction with the finite-sample quantile: q = the ceil((n+1)(1-alpha))-th
  smallest calibration score; if that index exceeds n, q = +inf (all four options).
- **LAC** score: s(x, y) = 1 - p_y. Set: {y : 1 - p_y <= q}. Empty sets are allowed and reported.
- **APS** (non-randomised): sort options by probability, descending, ties broken by original option
  order (A before B ...). s(x, y) = sum of the probabilities of y and every option ranked before y.
  Set: {y : that cumulative sum for y <= q}; the top option is always included (so APS sets are
  never empty).
- alpha in {0.05, 0.1, 0.2}. **Primary: LAC, alpha = 0.1.** The others are reported as secondary.
- Temperature scaling (E5): p_T proportional to p^(1/T), where p are the permutation-averaged
  probabilities; T is fitted on the English calibration fold by minimising NLL over
  log T in [log 0.05, log 20] (bounded scalar search).

## 3. Experiments (per model: Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct)

| id | calibrate on | test on | purpose |
|---|---|---|---|
| E1 | English, fold c | English, other folds | subject shift only (control) |
| E2 | English, fold c | Japanese, other folds (same items as E1, paired) | language shift |
| E3 | n Japanese questions sampled from fold c, n in {25, 50, 100, 250, 500}, 200 repeats per n and c (seed 0) | Japanese, other folds | how many Japanese labels restore coverage |
| E4 | Japanese, fold c (all of it) | Japanese, other folds | oracle |
| E5 | English, fold c, after temperature scaling fitted on that fold | Japanese, other folds (with the same T) | does calibration alone fix E2? |
| E6 (secondary) | English, fold c | all Japan-specific questions | non-translated Japanese content |

## 4. Metrics

Empirical coverage; mean set size; singleton fraction; empty-set fraction; coverage per test subject
(reported as a distribution: quantiles and the fraction of subjects below 1 - alpha - 0.05);
coverage separately for questions whose top-1 prediction is correct and incorrect; accuracy and
ECE(15) of the test set. For E3, the mean over repeats and the 5th and 95th percentiles across
repeats.

**Uncertainty.** Primary: subject cluster bootstrap, B = 1,000, seed 0: subjects are resampled with
replacement within each fold, the whole experiment (calibration and test) is recomputed on the
resampled data, and 95% percentile intervals are reported. English and Japanese versions of an
item always move together, so E1 vs E2 differences are paired. Secondary check: question-level
bootstrap (questions resampled within subject, pairs kept together), B = 1,000. Question-level
intervals are never shown alone. For E3, the cluster bootstrap is applied to the mean over repeats.

## 5. Hypotheses and decision rules (primary: LAC, alpha = 0.1, each model separately)

- **H1 (control).** E1 coverage is close to nominal: |coverage - 0.90| <= 0.02.
  Support if it holds; otherwise subject shift alone breaks coverage and E2 must be read against E1,
  not against 0.90.
- **H2 (main).** The language shift lowers coverage: gap = coverage(E2) - coverage(E1) < 0.
  *Support:* the 95% cluster-bootstrap interval of the gap lies entirely below 0 **and** the point
  estimate is below -0.02 (a material drop). *Contradiction:* the interval contains 0, or the point
  estimate is >= 0. Anything in between (interval below 0 but drop smaller than 0.02) is reported as
  "a statistically clear but small drop".
- **H3.** E4 coverage is close to nominal (|coverage - 0.90| <= 0.02), i.e. Japanese calibration works
  across Japanese subjects as well as English calibration works across English subjects.
- **H4 (E3).** Few Japanese labels restore coverage. n* = the smallest n in the grid whose mean
  coverage over repeats is >= 0.89 (nominal - 0.01). Prediction: n* <= 100 for both models. Reported
  with the 5th percentile across repeats, because a single small calibration set can still
  under-cover. Contradiction: n* > 100, or no n reaches 0.89.
- **H5 (E5).** English temperature scaling does not fix the language shift: the E5 coverage remains
  below E1 by more than 0.02, or closes less than half of the E2 gap. Contradiction: E5 closes at
  least half of the E2 gap and |coverage(E5) - coverage(E1)| <= 0.02.
- **E6** is descriptive (no hypothesis): coverage, set size and accuracy on Japan-specific subjects
  under English calibration.
- APS, alpha 0.05 and 0.2: reported alongside, described, not used for support/contradiction.
  Exploratory question (no prediction): is APS less affected by the shift than LAC?

## 5a. Robustness check: low letter mass (decided in Phase 2, option (a))

Some questions put little next-token probability on the four letters (the model wants to start an
explanation), so the 4-way softmax is a weaker signal there. Repeat E1, E2, E4 (LAC and APS, all
alpha) after removing every item whose letter mass is < 0.5 in **either** language (the pair is
removed from both languages; calibration and test both), per model. Report how many items are
removed. If the H2 conclusion changes under this check, the README must say so.

## 6. Secondary analysis: interventions that may raise Japanese accuracy

Purpose: do changes that raise Japanese accuracy also bring English-calibrated coverage back towards
nominal? This is secondary and exploratory: the conditions below were proposed after seeing that
Japanese accuracy is lower. The main study (Sections 3-5) uses the plain prompt only and is not
changed by anything in this section.

| condition | models | what changes | English side used for calibration |
|---|---|---|---|
| C0 baseline | 1.5B, 3B | nothing (main study) | baseline English |
| C1 English instruction | 1.5B, 3B | Japanese question and options inside the **English** template (instruction and "Answer:" in English) | baseline English (unchanged) |
| C2 5-shot | 1.5B, 3B | 5 solved examples from the same subject, in the same language as the question, given as previous chat turns (user question, assistant letter); the examples are cyclically permuted with the same k as the question | 5-shot English |
| C3 larger model | Qwen2.5-7B-Instruct | baseline prompts; model too large for GPU memory, so some layers are kept in CPU memory and moved to the GPU for each forward pass (fp16 compute) | baseline English, same model |
| C4 Japanese-tuned model | SakanaAI/TinySwallow-1.5B-Instruct (Apache 2.0 plus Gemma terms, per its model card, checked 2026-12-07; derived from Qwen2.5-1.5B-Instruct) | baseline prompts | baseline English, same model |

- **5-shot examples.** Per parallel subject, 5 paired items are drawn with seed 0; English questions
  use the English versions as examples and Japanese questions use the Japanese versions. Per
  Japan-specific subject, 5 questions are drawn. These items are removed from evaluation in C2, and
  every comparison of C2 with C0 uses the same reduced item set (C0 numbers recomputed on it).
- **Sample size rule.** Each condition first runs a pilot (C1, C4: 25 items per subject; C2, C3:
  10 items per subject; all 4 permutations) to measure runtime. A full run is used if projected at
  <= 8 h per model; otherwise a cap of 100 items per subject (seed 0, same items in both languages),
  and if still > 8 h, a cap of 50. The cap used is reported. Pilot numbers are only for runtime and
  sanity and are never reported as results.
- **Outcomes per condition** (and per model): Japanese and English accuracy, ECE, the paired accuracy
  gap, and E1, E2, E4 (LAC and APS, all alpha) with subject cluster-bootstrap intervals; C0 on the
  same items for comparison.
- **Prediction (S1).** Conditions that reduce the paired English-Japanese accuracy gap also reduce the
  E2-E1 coverage gap (LAC, alpha 0.1). With at most 7 model-condition points this is described, not
  tested; there is no correction for multiple comparisons, and no condition result can change the
  conclusions of Section 5.
- **Interpretation caveats, fixed in advance:** C1 mixes languages, so it is not a "pure Japanese"
  setting. C3 differs in size *and* is run with CPU offload. Offloading only changes where weights
  are stored, not the arithmetic (fp16 on the GPU), but there is no GPU-only 7B reference on this
  machine, so the check is limited to finite outputs and the accuracy sanity check. C4 is distilled from
  a much larger teacher, so a difference from Qwen2.5-1.5B cannot be attributed to Japanese tuning
  alone. MMLU/JMMLU contamination is possible for every model.

## 7. Reporting

- Every number in the README comes from a saved file under `results/`.
- Results that contradict a hypothesis are reported with the same prominence as supporting ones.
- All E1-E6 numbers are produced by `scripts/conformal_analysis.py` from cached probabilities.

## DEVIATIONS

(Each entry: date, what changed, why, and whether it was decided before or after seeing the affected
result.)

1. 2026-12-07, implementation detail, decided **before** seeing results: in E3 the calibration draws for
   different n use the same random order of the calibration fold (the n = 25 sample is contained in the
   n = 50 sample, and so on; common random numbers). The plan did not specify this. It does not change
   what each n estimates, only makes the curves smoother across n.
2. 2026-12-07, interpretation, decided **after** seeing results: for Qwen2.5-3B the E2 - E1 gap at
   alpha 0.1 is positive (over-coverage), which the H5 rule did not anticipate (it was written for a
   drop). The script applies the rule as written ("E5 closes less than half of the E2 gap" -> support),
   where "gap" is read as the deviation from E1 in either direction. Reported with this note.
3. 2026-12-07, test change, not an analysis change: the synthetic-data test for APS checks the
   split-conformal bounds on the score-only sets, and that the reported sets (which always include the
   top option, PREREG Section 2) cover at least as often. The first version of the test also required
   the reported APS sets to be within 0.02 of nominal; they are not (0.874 at alpha 0.2 on synthetic
   data), because including the top option makes APS conservative. This is a property of the
   preregistered method and is reported, not changed.
4. 2026-12-08, **exploratory analyses added after seeing all Section 5 and Section 6 results** (user
   request). They do not change any hypothesis verdict above and are labelled exploratory everywhere.
   Specified here before they were computed:
   - **X1, label-free reweighting (weighted split conformal, Tibshirani, Barber, Candes and Ramdas
     2019, "Conformal prediction under covariate shift").** For calibration fold c, a logistic
     regression (standardised features: the three largest option probabilities, the entropy of the four
     probabilities, log letter mass) is trained to separate English fold-c questions (label 0) from
     the *unlabelled* Japanese fold-c questions (label 1). Weight w(x) = the fitted odds. Each Japanese
     test question gets its own threshold: the weighted (1 - alpha) quantile of the English calibration
     scores, with weight w(x) placed on +inf for the test point. No Japanese label is used. Outcomes
     (LAC and APS, all alpha, primary LAC 0.1): coverage and set size of X1 vs E1 and E2, and the
     label-free coverage estimate sum_i w_i 1[s_i <= q_EN] / sum_i w_i vs the observed E2 coverage.
     Subject cluster bootstrap B = 1,000, seed 0, as in Section 4. Run on all eight model-condition
     analyses (main 1.5B and 3B, C1 1.5B and 3B, C2 1.5B and 3B cap 50, C3, C4). Caveat fixed in
     advance: the guarantee needs the score distribution given these features to be the same in both
     languages, which is not tested; the features are model outputs, not the questions.
   - **X2, order-disagreement score: screening rule fixed before computing.** Score
     s(x, y) = 1 - min over the 4 cyclic orders of p_y (per-order probabilities from the cache;
     parameter-free). A full analysis (bootstrap, figure) is done only if, at LAC alpha 0.1, the absolute
     E2 - E1 gap is at least 0.01 smaller than with the standard LAC score in at least 5 of the 8
     analyses (point estimates). Otherwise the screen result is reported in NOTES.md and the README as a
     negative check and nothing more is run.
