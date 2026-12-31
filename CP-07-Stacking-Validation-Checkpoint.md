# CP-07 — Out-of-fold stacking of RoBERTa and DistilRoBERTa: validation

**Date:** 2026-12-31  
**Status:** Complete for seeds 42, 123 and 456. Validation only; no test record was read or scored.  
**Main finding:** The ProStack-MH stack (E11) did not improve macro F1 over RoBERTa alone (E4). Its probabilities ranked posts better and were better calibrated on validation.  
**Results file:** [CP-07-Stacking-Validation-Results.json](CP-07-Stacking-Validation-Results.json) (aggregate only; SHA-256 `d75cba8f32aab761137f8190fdd7dc39c86e77aeb5c56fb694fda4ac22d5dd56`)  
**Code:** [stacking module](kaggle/cp07_stack.py) and [notebook](kaggle/prostack-cp07-kaggle.ipynb)

## 1. Method

As registered in CP-03. The input is the private output of the [CP-06 GPU run](CP-06-GPU-Validation-Checkpoint.md).

- **Fitting data:** for each seed, the 4,866 original training posts, each with one out-of-fold prediction per branch. No validation record was used to fit a combiner.
- **Feature order:** `[RoBERTa anxiety, RoBERTa depression, DistilRoBERTa anxiety, DistilRoBERTa depression]`.
- **Combiner:** logistic regression, L2, L-BFGS, C = 1.0, balanced class weights, up to 2,000 iterations. All fits converged. No tuning.
- **Conditions:** E9 equal probability average, E10 stack on logits, E11 stack on probabilities (primary reconstruction). E4 and E8 are the final branches.
- **Checks passed:** both branches used the same folds and labels; every training post was covered exactly once; no validation post appeared in the fitting data; branch scores reproduced CP-06 exactly.

## 2. Validation results

496 posts, 248 per class. Mean ± sample standard deviation over three seeds. Scores are in percent; Brier score and calibration error (ECE, 10 bins) are on a 0–1 scale, where lower is better.

| Condition | Accuracy | Macro F1 | Macro ROC-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| E4 RoBERTa alone | 91.40 ± 0.47 | 91.40 ± 0.47 | 93.98 ± 1.68 | 0.0808 | 0.0633 |
| E8 DistilRoBERTa alone | 90.32 ± 0.35 | 90.32 ± 0.35 | 93.00 ± 3.20 | 0.0841 | 0.0572 |
| E9 Equal average | 91.13 ± 0.81 | 91.13 ± 0.81 | 95.36 ± 1.42 | 0.0725 | 0.0443 |
| E10 Stack on logits | 91.26 ± 0.31 | 91.26 ± 0.31 | 95.27 ± 1.64 | 0.0717 | 0.0347 |
| **E11 Stack on probabilities** | 91.33 ± 0.35 | 91.33 ± 0.35 | 95.41 ± 1.37 | 0.0723 | 0.0233 |

| Seed | E11 minus E4, macro F1 (points) | Posts E11 fixed / broke vs E4 | Branches disagree | Both branches wrong |
|---:|---:|---:|---:|---:|
| 42 | -0.20 | 0 / 1 | 21 | 33 |
| 123 | 0.00 | 1 / 1 | 30 | 32 |
| 456 | 0.00 | 10 / 10 | 25 | 33 |

E11 coefficients, in feature order, then intercept:

| Seed | Coefficients | Intercept |
|---:|---|---:|
| 42 | -1.199, 1.153, -1.657, 1.611 | -0.048 |
| 123 | -1.642, 1.550, -1.235, 1.142 | -0.097 |
| 456 | -1.249, 1.217, -1.569, 1.537 | -0.034 |

## 3. Interpretation and limits

- The two branches make mostly the same mistakes. They disagree on 4–6% of posts and are both wrong on 32–33, which leaves little for a combiner to correct.
- CP-03 states in advance that no improvement is a valid result. Nothing was tuned in response to it.
- These posts also selected each branch's best epoch, so all scores are optimistic. The seed spread is not a confidence interval, and no significance is claimed.
- Labels are forum categories, not diagnoses. Results are not comparable with the paper's, which used different data. The dataset license remains unverified.

## 4. State before the final test (CP-08)

- Final branch weights are identified by the SHA-256 values in the CP-06 results file, and combiner weights by the coefficients in the CP-07 results file.
- The primary comparison stays as registered in CP-03: E11 against E4 on test macro F1, with the predeclared paired bootstrap.
- The test split has not been scored by any model. CP-08 needs separate owner approval, including for uploading `both_test.csv` to Kaggle.
