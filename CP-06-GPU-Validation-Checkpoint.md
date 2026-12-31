# CP-06 — Dataset A GPU validation: transformers, BiLSTM and out-of-fold runs

**Run date:** 2026-12-30 to 2026-12-31  
**Status:** All 42 planned fits completed, 0 failed. CP-06 is complete except E5 (DeBERTa) and E7 (MentalBERT), which remain unavailable.  
**Scope:** Validation only. The test split was not uploaded, read or scored.  
**Results file:** [CP-06-Transformer-Validation-Results.json](CP-06-Transformer-Validation-Results.json) (aggregate only; SHA-256 `ec0ebef86452e9d4dfec5659ff48ee6a4d2aa8bb51fa197c8c66da67a877f5b0`)

## 1. Approval and data handling

On 2026-12-30 the project owner explicitly approved placing `both_train.csv` and `both_val.csv` in a private Kaggle dataset and training on them there. This changes the earlier rule against sending the corpus to a hosted notebook. It is not a license or legal clearance: no explicit dataset license, third-party content rights or ethics determination has been verified.

- The Kaggle dataset and notebook are private. `both_test.csv` was not uploaded.
- Both files matched the pinned CP-02 sizes and SHA-256 hashes before use.
- Post IDs, per-post scores and trained weights stay in the private Kaggle output. They must not be committed or published.

## 2. Validation results

496 posts, 248 per class. Mean ± sample standard deviation over seeds 42, 123 and 456, in percent. E1 and E2 are from the [earlier CPU run](CP-06-Dataset-A-CPU-Validation-Checkpoint.md).

| Condition | Accuracy | Macro F1 | Macro ROC-AUC | Macro average precision |
|---|---:|---:|---:|---:|
| E1 TF-IDF + logistic regression | 87.30 ± 0.20 | 87.29 ± 0.20 | 95.83 ± 0.03 | 96.02 ± 0.03 |
| E2 TF-IDF + linear SVM | 87.70 ± 0.00 | 87.70 ± 0.00 | 95.96 ± 0.01 | 96.10 ± 0.01 |
| E3 BiLSTM | 86.56 ± 0.23 | 86.55 ± 0.23 | 92.56 ± 0.15 | 92.43 ± 0.16 |
| E4 RoBERTa-base | 91.40 ± 0.47 | 91.40 ± 0.47 | 93.98 ± 1.68 | 92.39 ± 2.80 |
| E6 DistilBERT-base-uncased | 90.26 ± 0.51 | 90.25 ± 0.51 | 94.55 ± 1.35 | 94.00 ± 1.68 |
| E8 DistilRoBERTa-base | 90.32 ± 0.35 | 90.32 ± 0.35 | 93.00 ± 3.20 | 90.59 ± 5.42 |

| Fit | Seed | Selected epoch | Macro F1 | Macro ROC-AUC | Confusion matrix (true rows; anxiety, depression) |
|---|---:|---:|---:|---:|---|
| E3 | 42 | 14 | 86.28 | 92.40 | [[209,39],[29,219]] |
| E3 | 123 | 8 | 86.69 | 92.70 | [[209,39],[27,221]] |
| E3 | 456 | 23 | 86.68 | 92.57 | [[208,40],[26,222]] |
| E4 | 42 | 27 | 91.93 | 92.16 | [[225,23],[17,231]] |
| E4 | 123 | 13 | 91.13 | 95.48 | [[222,26],[18,230]] |
| E4 | 456 | 13 | 91.13 | 94.29 | [[226,22],[22,226]] |
| E6 | 42 | 12 | 90.30 | 93.77 | [[213,35],[13,235]] |
| E6 | 123 | 5 | 89.72 | 93.79 | [[220,28],[23,225]] |
| E6 | 456 | 3 | 90.72 | 96.11 | [[222,26],[20,228]] |
| E8 | 42 | 2 | 90.52 | 96.59 | [[224,24],[23,225]] |
| E8 | 123 | 10 | 89.92 | 90.44 | [[225,23],[27,221]] |
| E8 | 456 | 19 | 90.52 | 91.98 | [[222,26],[21,227]] |

## 3. How to read these numbers

- The neural models used the same 496 posts to select their best epoch, so their scores are optimistic. E1 and E2 did no such selection, so the comparison favors the neural models.
- RoBERTa has the highest macro F1, about 3.7 points above the linear SVM. The TF-IDF models have higher mean ROC-AUC and average precision than every neural model.
- The spread is across training seeds on the same posts. It is not a confidence interval. Differences of about a point correspond to a handful of posts, and no significance is claimed.
- These are not test results. They are not comparable with the paper's scores, which used different data. Labels are forum categories, not diagnoses, and author overlap between splits cannot be checked.

## 4. Protocol and environment

Settings follow CP-03: up to 30 epochs with no early stopping, batch 8 with accumulation 2, AdamW at 2e-5 with 10% warm-up and linear decay, label smoothing 0.05, head dropout 0.2, FP16 and 320 tokens. Weights were loaded from the pinned revisions in safetensors format and matched the SHA-256 values in the CP-05 manifest.

- **Fits:** 12 final fits (E3, E4, E6 and E8, three seeds each) and 30 fold fits (E4 and E8, five folds, three seeds).
- **Out-of-fold coverage:** for each branch and seed, all 4,866 training posts were predicted exactly once. These predictions are inputs for CP-07, not reported scores.
- **Truncation:** about 14–18% of posts were longer than 320 tokens, depending on class, split and tokenizer.
- **Runtime:** private Kaggle notebook, 2 × Tesla T4, 8.1 hours in total. Python 3.13.16, PyTorch 2.11.0 (CUDA 13.0), Transformers 4.57.6, tokenizers 0.22.2, scikit-learn 1.6.1, NumPy 2.1.3. These differ from the paper's versions.
- **FP16:** 5 or 6 optimizer updates were skipped per final transformer fit by gradient scaling.

Choices that CP-03 left open for the BiLSTM: lowercase word and punctuation tokens, weight decay 0.01, gradient clipping 1.0, FP32, and no learning-rate schedule or label smoothing.

Code: [runner](kaggle/cp06_kaggle.py) and [notebook](kaggle/prostack-cp06-kaggle.ipynb). The repository copy of the notebook has `CONFIRM_KAGGLE_PROCESSING = False`; the owner-approved run set it to `True`. Nothing else differed.

## 5. Not run

| Condition | Reason |
|---|---|
| E5 DeBERTa-base | The pinned revision has no safetensors weights, and project policy forbids pickle weights |
| E7 MentalBERT | Gated access terms not accepted, and no immutable revision pinned |
