# CP-08 — Final held-out test

**Date:** 2026-12-31  
**Status:** Complete. The test split was scored once, with owner approval.  
**Main result:** ProStack-MH (E11) did not beat RoBERTa alone (E4). Difference in macro F1: **-0.07 points, 95% interval -0.94 to +0.74**.  
**Results file:** [CP-08-Final-Test-Results.json](CP-08-Final-Test-Results.json) (aggregate only; SHA-256 `a13be4b3fb2eb2a4cd25c59af7acadc3fd8b8b258c35ba2a363d4f5a4bc9570d`)  
**Code:** [test module](kaggle/cp08_test.py), [frozen pins](kaggle/cp08_frozen_pins.json) and [notebook](kaggle/prostack-cp08-kaggle.ipynb), committed in `06d786f` before the test was scored

## 1. Procedure

1. Weights, combiner coefficients and the test code were committed before scoring.
2. All 12 weight files matched their recorded CP-06 hashes, and the refitted combiners matched the CP-07 coefficients.
3. Every model reproduced its recorded validation results. Only then was the test file opened.
4. `both_test.csv` matched its pinned hash and gave the expected 248 posts per class. No near-duplicate links to training or validation posts were found.
5. Each condition was scored once per seed. Nothing was trained, tuned or selected on test posts.

The repository copy of the notebook has `CONFIRM_FINAL_TEST = False`; the approved run set it to `True`.

## 2. Results

496 posts, 248 per class. Mean ± sample standard deviation over seeds 42, 123 and 456, in percent. Brier score and calibration error (ECE, 10 bins) are on a 0–1 scale, where lower is better. The linear SVM gives margins, not probabilities.

| Condition | Accuracy | Macro F1 | Macro ROC-AUC | Macro average precision | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| E1 TF-IDF + logistic regression | 89.45 ± 0.12 | 89.44 ± 0.12 | 96.50 ± 0.01 | 96.52 ± 0.01 | 0.1143 | 0.1887 |
| E2 TF-IDF + linear SVM | 88.91 ± 0.00 | 88.91 ± 0.00 | 96.27 ± 0.01 | 96.40 ± 0.01 | – | – |
| E3 BiLSTM | 85.55 ± 0.47 | 85.53 ± 0.47 | 92.34 ± 0.69 | 92.37 ± 0.72 | 0.1304 | 0.1273 |
| E4 RoBERTa | 92.81 ± 0.42 | 92.81 ± 0.42 | 96.08 ± 0.32 | 94.49 ± 0.77 | 0.0662 | 0.0481 |
| E6 DistilBERT | 89.38 ± 0.12 | 89.38 ± 0.12 | 95.47 ± 1.66 | 94.37 ± 2.70 | 0.0833 | 0.0618 |
| E8 DistilRoBERTa | 91.87 ± 0.31 | 91.87 ± 0.31 | 94.11 ± 2.79 | 91.89 ± 4.92 | 0.0707 | 0.0504 |
| E9 Equal average | 92.88 ± 0.31 | 92.88 ± 0.31 | 96.51 ± 1.19 | 95.45 ± 2.41 | 0.0573 | 0.0334 |
| E10 Stack on logits | 93.08 ± 0.65 | 93.08 ± 0.65 | 96.48 ± 0.94 | 95.19 ± 2.11 | 0.0575 | 0.0378 |
| **E11 Stack on probabilities (ProStack-MH)** | 92.74 ± 0.81 | 92.74 ± 0.81 | 96.55 ± 1.11 | 95.51 ± 2.36 | 0.0582 | 0.0353 |

E5 (DeBERTa) and E7 (MentalBERT) were not run, for the reasons recorded in CP-06.

### Primary comparison: E11 against E4

| Seed | E4 macro F1 | E11 macro F1 | Difference (points) | Posts E11 fixed / broke | Branches disagree | Both branches wrong |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 92.94 | 93.55 | +0.61 | 6 / 3 | 33 | 22 |
| 123 | 92.34 | 92.74 | +0.40 | 3 / 1 | 31 | 23 |
| 456 | 93.15 | 91.94 | -1.21 | 9 / 15 | 26 | 24 |
| **Mean** | **92.81** | **92.74** | **-0.07** | | | |

The interval comes from the predeclared paired bootstrap: 10,000 class-stratified resamples of posts, seed 20261230, with the same posts used for both models and all three seeds. It is conditional on these three training seeds and does not account for repeated authors. All other comparisons are descriptive.

### Word-shortcut check on E11

"Anxiety", "anxious", "depression", "depressed" and "depressive" were replaced with `[REDACTED]`, with no retraining.

| | Value |
|---|---:|
| Posts affected | 287 of 496 (171 anxiety, 116 depression) |
| Macro F1, original text | 92.74 ± 0.81 |
| Macro F1, masked text | 84.46 ± 1.32 |
| Change | -8.29 points |

## 3. What this supports

- On this benchmark, stacking gave no measurable macro F1 gain over RoBERTa alone.
- E11 scored 3.3 points above TF-IDF + logistic regression on macro F1, but their mean ROC-AUC was almost equal.
- Both ensembles and the equal average had lower calibration error than RoBERTa alone. The stack was not clearly better calibrated than the equal average.
- The model relies substantially on explicit category words. Masking also makes the text unusual, so the drop is not a pure measure of that reliance.

## 4. Limits

- The test split is now used. Any model changed after this point needs new held-out data. E10's slightly higher mean does not make it the selected model.
- Results are not comparable with the paper's, which used different data.
- Labels are forum categories, not diagnoses. Author overlap between splits, and overlap with pretraining data, cannot be checked.
- The dataset license and third-party content rights remain unverified.
