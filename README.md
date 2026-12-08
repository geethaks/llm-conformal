# Do conformal guarantees for LLM answers survive a language shift?

**English-calibrated prediction sets on Japanese multiple-choice QA (MMLU vs JMMLU) with small open models.**

This is a **shift study, not a new method.** It takes standard split conformal prediction for
multiple-choice question answering, the setting of Kumar et al. (2023), calibrates it on English
MMLU questions, and asks what happens to its coverage guarantee when the same model answers the
*same questions translated into Japanese* (JMMLU). Every Japanese test question has an English
twin, so the comparison is paired. The study was preregistered ([PREREG.md](PREREG.md)) before any
conformal number was computed. Changes and later additions are logged there with dates, in the
DEVIATIONS section.

Every number in this README is copied from a file under `results/`. The tables between
`<!-- BEGIN ... -->` markers are inserted by `scripts/update_readme_tables.py`.

## Main findings

1. **English calibration works within English.** Calibrating on English subjects and testing on
   other English subjects gives coverage within 0.02 of the 90% target (H1) in every analysis.
2. **Under the language shift, coverage moves, and not always downwards.** At α = 0.1 (LAC),
   Qwen2.5-1.5B loses 0.052 coverage on Japanese [95% subject-cluster CI −0.072, −0.035], a
   preregistered *support* of H2. **Qwen2.5-3B instead over-covers by +0.042 [0.025, 0.051], which
   contradicts H2.** Its sign depends on α: at α = 0.2 the 3B gap is −0.054. At α = 0.2 all eight
   analyses under-cover in Japanese.
3. **Japanese labels fix it, and few are needed.** Calibrating on Japanese questions gives
   nominal coverage (H3), and 25 Japanese calibration questions already reach 0.89 on average (H4,
   n* = 25 everywhere). A single small calibration set is noisy, though. With n = 25 the 5th
   percentile over random draws is 0.821 (1.5B), and even with n = 500, 20% (1.5B) and 14% (3B) of
   draws fall below 0.88.
4. **Calibration fixes that use only English do not help.** English-fitted temperature scaling
   leaves the gap in place (H5 supported everywhere), although it brings the Japanese ECE of 1.5B from
   0.197 to 0.046. An exploratory label-free reweighting (weighted conformal) fails too. At the
   same confidence, entropy and letter mass, Japanese answers are wrong more often than English
   ones, and no reweighting of model outputs can detect that.
5. **The gap depends on the prompt and the model.** The secondary conditions (an English
   instruction, 5-shot examples, a 7B model, a Japanese-tuned 1.5B model) move the gap from −0.139
   to near zero. The gap does not track the accuracy gap.

![coverage gap by condition](results/figures/coverage_gap_by_condition.png)

## Design

| | |
|---|---|
| Data | MMLU test (English) and JMMLU (Japanese translation). 6,797 question pairs in 51 subjects, aligned question by question ([DATA_NOTES.md](DATA_NOTES.md)). 739 Japan-specific JMMLU questions, used in E6 only. |
| Models | Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct (main study). Qwen2.5-7B-Instruct and SakanaAI/TinySwallow-1.5B-Instruct (secondary). |
| Scoring | Next-token logits of the letters A–D after the chat template. 4-way softmax. Every question is asked in 4 cyclic option orders and the probabilities are averaged back to the original options. fp16. |
| Conformal | Split conformal, LAC score 1 − p_y (primary) and non-randomised APS. α ∈ {0.05, 0.1, 0.2}. |
| Splits | 51 subjects in 4 folds. Calibrate on one fold, test on the other three, average over the 4 choices. Calibration and test subjects never overlap. |
| Uncertainty | Subject-cluster bootstrap (B = 1,000; English and Japanese versions of an item move together), with a question-level bootstrap as a secondary check. |

| id | calibrate on | test on | question |
|---|---|---|---|
| E1 | English, fold c | English, other folds | subject shift only (control) |
| E2 | English, fold c | Japanese, other folds (same items as E1) | the language shift |
| E3 | n ∈ {25, 50, 100, 250, 500} Japanese questions from fold c, 200 draws | Japanese, other folds | how many Japanese labels are needed |
| E4 | Japanese, fold c | Japanese, other folds | oracle |
| E5 | English fold c after temperature scaling | Japanese, other folds | does recalibration alone fix E2? |
| E6 | English, fold c | Japan-specific questions | non-translated content (descriptive) |

## Results

### Preregistered hypotheses (LAC, α = 0.1)

H1: |cov(E1) − 0.90| ≤ 0.02. H2: E2 − E1 < 0, with the CI below 0 and the estimate below −0.02.
H3: |cov(E4) − 0.90| ≤ 0.02. H4: n* ≤ 100. H5: temperature scaling does not close the gap. The
exact rules are in PREREG Section 5.

<!-- BEGIN hypotheses_table -->
| analysis | H1 cov(E1) | H2 E2 − E1 [95% CI] | H3 cov(E4) | H4 n* | H5 E5 − E1 |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 0.900 support | -0.052 [-0.0716, -0.0350] **support** | 0.898 support | 25 support | -0.058 support |
| Qwen2.5-3B | 0.899 support | +0.042 [0.0251, 0.0513] **contradiction** | 0.899 support | 25 support | +0.040 support |
| 1.5B, English instruction (C1) | 0.900 support | -0.032 [-0.0476, -0.0181] **support** | 0.899 support | 25 support | -0.040 support |
| 3B, English instruction (C1) | 0.899 support | -0.050 [-0.0659, -0.0362] **support** | 0.901 support | 25 support | -0.049 support |
| 1.5B, 5-shot (C2) | 0.899 support | -0.010 [-0.0250, 0.0021] **contradiction** | 0.900 support | 25 support | -0.014 support |
| 3B, 5-shot, 50/subject (C2) | 0.898 support | -0.006 [-0.0267, 0.0052] **contradiction** | 0.899 support | 25 support | -0.012 support |
| Qwen2.5-7B (C3) | 0.901 support | -0.022 [-0.0357, -0.0078] **support** | 0.900 support | 25 support | -0.026 support |
| TinySwallow-1.5B (C4) | 0.900 support | -0.139 [-0.1493, -0.1257] **support** | 0.899 support | 25 support | -0.157 support |

Decision rules: PREREG.md Section 5 (LAC, α = 0.1). Only the first two rows are the preregistered main study; the others apply the same rules to the secondary conditions.
<!-- END hypotheses_table -->

**The 3B over-coverage is a genuine contradiction of the main hypothesis, not noise.** It does not
survive a change of prompt, though. With the English instruction (C1) the same model drops by
0.050, and with 5-shot examples (C2) the gap is close to zero. Removing items where the letters
get less than half of the next-token probability (PREREG 5a: 274 pairs for 1.5B, 462 for 3B)
changes neither verdict: the gaps become −0.052 and +0.041.

### Summary table (α = 0.1, LAC)

<!-- BEGIN summary_table -->
| analysis | lang | n | accuracy | ECE | E1 | E2 | E3 (n=100) | E4 |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | EN | 6797 | 0.621 | 0.121 | 0.900 [0.894, 0.903] / 2.22 |  |  |  |
| Qwen2.5-1.5B | JA | 6797 | 0.469 | 0.197 |  | 0.848 [0.828, 0.864] / 2.60 | 0.899 [0.893, 0.902] / 2.92 | 0.898 [0.892, 0.901] / 2.90 |
| Qwen2.5-3B | EN | 6797 | 0.660 | 0.179 | 0.899 [0.894, 0.903] / 2.04 |  |  |  |
| Qwen2.5-3B | JA | 6797 | 0.545 | 0.211 |  | 0.941 [0.923, 0.951] / 2.96 | 0.901 [0.895, 0.902] / 2.62 | 0.899 [0.893, 0.902] / 2.58 |
| 1.5B, English instruction (C1) | EN | 6797 | 0.621 | 0.121 | 0.900 [0.894, 0.903] / 2.22 |  |  |  |
| 1.5B, English instruction (C1) | JA | 6797 | 0.473 | 0.181 |  | 0.868 [0.850, 0.882] / 2.69 | 0.900 [0.895, 0.902] / 2.91 | 0.899 [0.893, 0.902] / 2.89 |
| 3B, English instruction (C1) | EN | 6797 | 0.660 | 0.179 | 0.899 [0.894, 0.903] / 2.04 |  |  |  |
| 3B, English instruction (C1) | JA | 6797 | 0.525 | 0.265 |  | 0.849 [0.833, 0.863] / 2.35 | 0.901 [0.897, 0.903] / 2.69 | 0.901 [0.896, 0.903] / 2.68 |
| 1.5B, 5-shot (C2) | EN | 6542 | 0.631 | 0.130 | 0.899 [0.893, 0.902] / 2.11 |  |  |  |
| 1.5B, 5-shot (C2) | JA | 6542 | 0.489 | 0.168 |  | 0.889 [0.873, 0.900] / 2.68 | 0.900 [0.897, 0.902] / 2.76 | 0.900 [0.895, 0.902] / 2.75 |
| 3B, 5-shot, 50/subject (C2) | EN | 2550 | 0.684 | 0.169 | 0.898 [0.886, 0.903] / 1.89 |  |  |  |
| 3B, 5-shot, 50/subject (C2) | JA | 2550 | 0.582 | 0.201 |  | 0.892 [0.868, 0.901] / 2.35 | 0.898 [0.893, 0.903] / 2.44 | 0.899 [0.890, 0.904] / 2.43 |
| Qwen2.5-7B (C3) | EN | 6797 | 0.743 | 0.142 | 0.901 [0.890, 0.902] / 1.63 |  |  |  |
| Qwen2.5-7B (C3) | JA | 6797 | 0.630 | 0.168 |  | 0.878 [0.859, 0.891] / 2.05 | 0.902 [0.897, 0.903] / 2.22 | 0.900 [0.896, 0.903] / 2.18 |
| TinySwallow-1.5B (C4) | EN | 6797 | 0.572 | 0.137 | 0.900 [0.895, 0.903] / 2.42 |  |  |  |
| TinySwallow-1.5B (C4) | JA | 6797 | 0.516 | 0.052 |  | 0.762 [0.749, 0.773] / 1.93 | 0.901 [0.895, 0.902] / 2.72 | 0.899 [0.893, 0.902] / 2.70 |

Coverage at α = 0.1 (LAC), mean over the 4 calibration folds, [95% subject-cluster bootstrap interval] / mean set size. E1 is English test coverage; E2, E3 and E4 are Japanese test coverage. Accuracy and ECE(15) on the paired parallel items of each analysis.
<!-- END summary_table -->

### Coverage gap E2 − E1, all scores and levels

<!-- BEGIN coverage_gap_table -->
| analysis | LAC α=0.05 | LAC α=0.1 | LAC α=0.2 | APS α=0.05 | APS α=0.1 | APS α=0.2 |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | -0.017 [-0.033, -0.005] | -0.052 [-0.072, -0.035] | -0.111 [-0.134, -0.091] | -0.011 [-0.029, -0.002] | -0.043 [-0.053, -0.032] | -0.034 [-0.045, -0.022] |
| Qwen2.5-3B | +0.043 [+0.037, +0.047] | +0.042 [+0.025, +0.051] | -0.054 [-0.086, -0.015] | -0.006 [-0.016, -0.002] | -0.008 [-0.017, +0.000] | +0.013 [+0.004, +0.023] |
| 1.5B, English instruction (C1) | -0.004 [-0.017, +0.004] | -0.032 [-0.048, -0.018] | -0.098 [-0.120, -0.076] | -0.009 [-0.027, +0.000] | -0.045 [-0.054, -0.034] | -0.034 [-0.044, -0.023] |
| 3B, English instruction (C1) | -0.016 [-0.029, -0.006] | -0.050 [-0.066, -0.036] | -0.090 [-0.115, -0.072] | -0.008 [-0.021, -0.003] | -0.025 [-0.033, -0.017] | -0.030 [-0.039, -0.021] |
| 1.5B, 5-shot (C2) | +0.015 [+0.006, +0.022] | -0.010 [-0.025, +0.002] | -0.071 [-0.097, -0.051] | -0.008 [-0.028, -0.002] | -0.036 [-0.043, -0.026] | -0.020 [-0.030, -0.009] |
| 3B, 5-shot, 50/subject (C2) | +0.008 [-0.004, +0.018] | -0.006 [-0.027, +0.005] | -0.063 [-0.087, -0.041] | -0.020 [-0.036, -0.008] | -0.026 [-0.037, -0.014] | -0.010 [-0.023, +0.001] |
| Qwen2.5-7B (C3) | +0.000 [-0.010, +0.007] | -0.022 [-0.036, -0.008] | -0.080 [-0.113, -0.055] | -0.022 [-0.030, -0.013] | -0.022 [-0.030, -0.015] | -0.020 [-0.027, -0.012] |
| TinySwallow-1.5B (C4) | -0.132 [-0.143, -0.120] | -0.139 [-0.149, -0.126] | -0.098 [-0.110, -0.085] | -0.001 [-0.004, +0.000] | -0.082 [-0.131, -0.025] | -0.150 [-0.164, -0.134] |

E2 − E1 coverage, [95% subject-cluster bootstrap interval].
<!-- END coverage_gap_table -->

APS is less affected than LAC at α = 0.1 in 4 of the 8 analyses and more affected in 3, so the
exploratory question "is APS more robust to the shift?" has no consistent answer here.

### Figures

| | |
|---|---|
| ![](results/figures/coverage_vs_target.png) | Coverage minus target for E1, E2 and E4 at the three α levels, for the four plain-prompt models. |
| ![](results/figures/e3_coverage_vs_n.png) | E3: Japanese coverage against the number of Japanese calibration questions. The band shows how far a single draw can be off. |
| ![](results/figures/reliability_en_vs_ja.png) | Reliability diagrams on the paired items. Japanese is less calibrated than English for the Qwen models. TinySwallow is the reverse: under-confident in English (its letters get only 0.057 of the English next-token probability, because it wants to start an explanation in English) and close to calibrated in Japanese (ECE 0.052). |
| ![](results/figures/per_subject_coverage.png) | Per-subject coverage under English calibration. For 1.5B, 37% of Japanese test subjects are below 0.85, against 12% of English subjects. |
| ![](results/figures/set_size_vs_coverage.png) | Set size against coverage. Japanese calibration buys coverage with larger sets. |
| ![](results/figures/accuracy_gap_vs_coverage_gap.png) | PREREG prediction S1 (descriptive): the accuracy gap does not predict the coverage gap across the 8 analyses. |

### Secondary conditions (PREREG Section 6; exploratory, not corrections of the main result)

| condition | what changes | runs |
|---|---|---|
| C1 English instruction | Japanese question and options inside the English template | 1.5B, 3B, all items |
| C2 5-shot | 5 solved same-subject examples in the question's language, as earlier chat turns | 1.5B all items (6,542 pairs after removing the examples); 3B capped at 50 per subject (2,550 pairs) because the full run was projected at 11.8 h |
| C3 larger model | Qwen2.5-7B-Instruct, part of the weights kept in CPU memory (fp16 compute on the GPU) | all items |
| C4 Japanese-tuned model | SakanaAI/TinySwallow-1.5B-Instruct (distilled from Qwen2.5-32B-Instruct into Qwen2.5-1.5B-Instruct with TAID; Shing et al. 2025) | all items |

C2 comparisons with the plain prompt use the same reduced item set. On those items the plain-prompt
gaps are −0.052 (1.5B) and +0.040 (3B), and 5-shot moves them to −0.010 and −0.006.

### Exploratory analyses (added after the results; PREREG DEVIATIONS 4)

- **X1, label-free reweighting.** Weighted split conformal (Tibshirani et al. 2019). Weights come
  from a classifier that separates English from *unlabelled* Japanese calibration questions using
  top-3 probabilities, entropy and letter mass. It moves Japanese coverage towards nominal only for
  3B (gap +0.042 → +0.005), and makes it worse in 6 of the 8 analyses (e.g. 7B: 0.879 → 0.783). The
  matching label-free estimate of Japanese coverage is too optimistic in 7 of 8 analyses. The method
  is correct (tested on synthetic covariate shift in `tests/`). Its assumption fails here: the shift
  is in P(correct | model outputs).
- **X2, option-order disagreement.** Score 1 − min over the 4 orders of p_y. It failed the
  preregistered screen: the gap shrank by ≥ 0.01 in only 3 of 8 analyses, and 5 were needed. So no
  full analysis was run. Descriptively, Japanese answers depend more on option order for every
  Qwen model: all 4 orders agree on the top answer for 0.50 of English vs 0.35 of Japanese
  questions (1.5B), and 0.70 vs 0.49 (7B).

## Limitations

- **Small models, one family.** Seven of the eight analyses use Qwen2.5 models, and TinySwallow is
  distilled from Qwen2.5 too. The over-coverage of 3B shows that the direction of the shift is
  model-specific, so the findings should not be read as "LLMs under-cover in Japanese".
- **Translation is not the only difference.** JMMLU translators adapted some items and dropped
  subjects that did not fit Japanese culture. The pairing is recovered empirically (DATA_NOTES
  Section 4). For the 7B model, offloading and model size are confounded (PREREG Section 6).
- **Letter-logit scoring.** Some models want to explain before answering. For TinySwallow in
  English, the four letters get only 0.057 of the next-token probability, so its English softmax is
  a weak signal. The C4 result is mostly about that, not about Japanese tuning.
- **Contamination.** MMLU and possibly JMMLU may be in the training data of every model used.
- **Few model-condition points** (8 analyses). The relation between the accuracy gap and the
  coverage gap is described, not tested, and there is no multiple-comparison correction across the
  secondary conditions.
- **Marginal coverage only.** Per-subject coverage varies widely (figure above), and conformal
  prediction gives no per-subject guarantee.
- The secondary conditions and both exploratory analyses were proposed after seeing the main
  results. They are labelled as such and never change a preregistered verdict.

## Next steps

- Stabilise small Japanese calibration sets: use the English calibration scores and spend the few
  Japanese labels only on choosing the threshold, to reduce the draw-to-draw spread seen in E3.
- Other model families (Llama, Gemma, Mistral, Japanese-native LLMs) and other languages with
  parallel MMLU translations.
- Generation-based answer extraction instead of letter logits, for models that do not answer with a
  bare letter.
- Conditional guarantees per subject or per language (Mondrian conformal) with a pooled calibration set.

## Reproduce

### Setup (Windows, AMD GPU with ROCm; also works on CUDA or CPU)

Developed on Windows 11 with an AMD Ryzen AI Max 390 (Radeon 8050S iGPU with shared memory),
Python 3.12.0, torch 2.9.1+rocm7.2.1. The 1.5B/3B models fit in GPU memory. The 7B model needs
`offload` in its config (11 GiB GPU, 9 GiB CPU). The machine had 27.65 GB of RAM.

```powershell
python -m venv C:\ml\.venv
C:\ml\.venv\Scripts\activate
# 1. install the torch build for your hardware first (ROCm on Windows: follow AMD's ROCm-for-Windows
#    PyTorch instructions; CUDA/CPU: pytorch.org). requirements.txt does not pin torch, so it is
#    never replaced.
# 2. then the rest (pin torch while doing so, so pip cannot swap it):
pip freeze | Select-String "^torch" | Out-File -Encoding ascii constraints.txt
pip install -r requirements.txt -c constraints.txt
python scripts/gpu_check.py --skip-cpu      # checks that the GPU gives the same numbers as the CPU
```

transformers 5.x loads "hub kernels" for some layers when a device map is used. On ROCm without
`triton`, that fails. The offload path sets `use_kernels=False` (see `src/llmconf/scoring.py`).

### Commands

Every long run caches each question's outputs to disk as it goes and resumes where it stopped.
Run times are from this machine.

```powershell
pytest -q tests                                         # 22 tests, ~10 s
python scripts/prepare_data.py                          # downloads MMLU (HF) and JMMLU (GitHub), aligns, makes folds
python scripts/data_tables.py                           # DATA_NOTES tables
python scripts/smoke_test.py                            # 2 subjects x 20 questions, 1 model, end to end (a few minutes)

# main study (Phase 2-3): 1.5B 51 min, 3B 84 min
python scripts/score.py --config configs/score_full.yaml
python scripts/evaluate_scores.py --run full_p4
python scripts/conformal_analysis.py --run full_p4 --tag main
python scripts/conformal_analysis.py --run full_p4 --tag robust_lm05 --min-letter-mass 0.5

# secondary conditions C1-C4 with their analyses (about 18 h in total on this machine; C3 alone 6 h)
powershell -File scripts/run_conditions.ps1

# exploratory analyses, figures, tables, README tables
python scripts/exploratory_shift.py x1
python scripts/exploratory_shift.py x2
python scripts/make_figures.py
python scripts/update_readme_tables.py
```

Model revisions, library versions and timings of each run are in
`results/<run>/run_meta_*.json`, and configs are copied to `results/<run>/config.yaml`. Seeds are
fixed (0) throughout.

### Layout

```
configs/    data, folds, prompt templates, scoring configs per run
src/llmconf data loading and alignment, prompts, scoring, metrics, conformal methods
scripts/    pipeline steps (see Commands)
tests/      conformal coverage on synthetic data, scoring utilities, data checks
results/    small CSV/JSON outputs, figures, tables (probabilities and caches are not committed)
PREREG.md   preregistration and deviations    DATA_NOTES.md  sources, licences, alignment
```

## Data and licences

No dataset text is included in this repository. `scripts/prepare_data.py` downloads the data.
MMLU is MIT-licensed. JMMLU is CC BY-SA 4.0 (53 tasks), and three Japan-specific tasks are
CC BY-NC-ND 4.0 with further notices from the copyright holders. Per-run item lists are not
committed, because they contain the answer key. Details, verbatim licence notices and the date
they were checked are in [DATA_NOTES.md](DATA_NOTES.md). The code is MIT-licensed ([LICENSE](LICENSE)).

## References

- Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., Steinhardt, J. (2021). Measuring Massive Multitask Language Understanding. ICLR 2021. [arXiv:2009.03300](https://arxiv.org/abs/2009.03300)
- Yin, Z., Wang, H., Horio, K., Kawahara, D., Sekine, S. (2024). Should We Respect LLMs? A Cross-Lingual Study on the Influence of Prompt Politeness on LLM Performance. Proc. 2nd Workshop on Social Influence in Conversations (SICon 2024). [ACL Anthology](https://aclanthology.org/2024.sicon-1.2/) (JMMLU)
- Kumar, B., Lu, C., Gupta, G., Palepu, A., Bellamy, D., Raskar, R., Beam, A. (2023). Conformal Prediction with Large Language Models for Multi-Choice Question Answering. ICML 2023 Workshop (Neural Conversational AI, TEACH). [arXiv:2305.18404](https://arxiv.org/abs/2305.18404)
- Sadinle, M., Lei, J., Wasserman, L. Least Ambiguous Set-Valued Classifiers with Bounded Error Levels. Journal of the American Statistical Association. [arXiv:1609.00451](https://arxiv.org/abs/1609.00451) (LAC)
- Romano, Y., Sesia, M., Candès, E. J. (2020). Classification with Valid and Adaptive Coverage. NeurIPS 2020. [arXiv:2006.02544](https://arxiv.org/abs/2006.02544) (APS)
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., Wasserman, L. Distribution-Free Predictive Inference for Regression. Journal of the American Statistical Association. [arXiv:1604.04173](https://arxiv.org/abs/1604.04173) (split conformal)
- Angelopoulos, A. N., Bates, S. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
- Tibshirani, R. J., Foygel Barber, R., Candès, E. J., Ramdas, A. (2019). Conformal Prediction Under Covariate Shift. [arXiv:1904.06019](https://arxiv.org/abs/1904.06019) (weighted conformal, X1)
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML 2017, PMLR 70:1321–1330. [PMLR](https://proceedings.mlr.press/v70/guo17a.html) (temperature scaling, ECE)
- Zheng, C., Zhou, H., Meng, F., Zhou, J., Huang, M. (2024). Large Language Models Are Not Robust Multiple Choice Selectors. ICLR 2024. [arXiv:2309.03882](https://arxiv.org/abs/2309.03882) (option-order effects)
- Pezeshkpour, P., Hruschka, E. (2024). Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions. Findings of NAACL 2024. [ACL Anthology](https://aclanthology.org/2024.findings-naacl.130/)
- Qwen Team (2024). Qwen2.5 Technical Report. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)
- Shing, M., Misaki, K., Bao, H., Yokoi, S., Akiba, T. (2025). TAID: Temporally Adaptive Interpolated Distillation for Efficient Knowledge Transfer in Language Models. ICLR 2025. [arXiv:2501.16937](https://arxiv.org/abs/2501.16937) (TinySwallow)
