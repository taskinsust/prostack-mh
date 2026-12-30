# CP-06 — Dataset A first measured CPU baseline validation

**Date:** 2026-12-30  
**Status:** E1/E2 real baseline validation complete; CP-06 overall partial (transformers and other registered baselines not trained).  
**Approval and change record:** After the CP-05 conservative permission gate and the synthetic CPU milestone, the project owner confirmed this is a noncommercial student research project, approved the CPU-first environment, and expressly directed "use the real dataset A." This run relies on the [dataset authors' explicit research invitation](https://aclanthology.org/2021.louhi-1.7/) and their [author-linked public release](https://github.com/amurark/mental-health-classification), under the owner's updated local research-only scope. No explicit dataset license, applicable third-party content rights, or institutional legal/ethics determination was verified. This is a documented change to the project's previous conservative execution gate, **not a claim of unrestricted licensing or legal clearance**. No scraping, third-party transfer, raw-text redistribution, identifier export, learned artifact publication or clinical use. Further permission clarification is still advisable, especially before redistribution or expanding scope.

## 1. Data integrity and preparation

All three local CSV sizes and SHA-256 hashes matched [CP-02 previously audited file pins](CP-02-Dataset-Audit-Results.json). Training and validation bytes only were parsed. The test file was streamed for its file digest, never parsed or scored in this checkpoint; the CP-02 prior aggregate leakage audit for these identical bytes remains authoritative.

The binary source train has 4,872 examples, validation 496. The reproducible five-word-shingle prefix-filter exact Jaccard join at >=0.8 found the registered seven pairs, five mixed-label pairs, two mixed connected groups, no train/validation crosses. Removed the six registered conflicting training examples (three each class); byte-level input and all data-prep count invariants passed. No materialized cleaned file or record-level identifiers left process memory. Clean paired fields using the approved CP-04 minimal text sanitizer; whole text used for TF-IDF (no transformer truncation). Original source class retained only for mapping, not as feature; no post ID, split, or source label used in training text.

| Split | Anxiety (0) | Depression (1) | Total | Scored here |
|---|---:|---:|---:|---|
| Train | 2,419 | 2,447 | 4,866 | Fit only; no reported train accuracy |
| Validation | 248 | 248 | 496 | Yes |
| Test (CP-02 audit only) | 248 | 248 | 496 | **No** |

No claim of author-disjoint split or any diagnosis. The data labels are associated forum categories. Actual CP-06 preparation counts match CP-02 projections.

## 2. Registered classical models and actual measured results

E1: shared train-only unigram/bigram TF-IDF, max 50k features, sublinear TF, L2 norm, then L2 Logistic Regression (C=1, LBFGS, max_iter=2000).  
E2: same vectorizer, LinearSVC C=1 with recorded library defaults; decision margins for ROC-AUC/AP, no invented probabilities.  
Vocabulary fitted once deterministically on all 4,866 unique training records and applied unchanged to validation. Per seed, only the training minority was upsampled to 2,447 per class (4,894 training presentations, 28 repeats), identical sequence for both methods. Seeds 42, 123 and 456; all six fits completed without convergence warning. No tuning, selected seed, test result, or external paper comparison performed.

**Actual validation metrics; mean ± sample standard deviation over the three registered seeds; percentage points.** Not final held-out test results.

| Metric | E1 Logistic Regression | E2 Linear SVM |
|---|---:|---:|
| Accuracy | 87.2984 ± 0.2016% | 87.7016 ± 0.0000% |
| Macro precision | 87.4358 ± 0.2207% | 87.7169 ± 0.0000% |
| Macro recall | 87.2984 ± 0.2016% | 87.7016 ± 0.0000% |
| Macro F1 | 87.2867 ± 0.2002% | 87.7004 ± 0.0000% |
| Macro ROC-AUC | 95.8344 ± 0.0317% | 95.9591 ± 0.0122% |
| Macro average precision | 96.0210 ± 0.0308% | 96.0951 ± 0.0107% |

The primary benchmark metric in CP-03 is macro F1 on final test, **not yet measured**. These validation sets are identical across seeds; seed spread describes effect of different training sampling, not independent samples or a confidence interval. SVM validation accuracy exceeds LR by about 0.4032 percentage points; no statistical superiority claim. SVM hard predictions were identical across seeds here, while ranking scores varied slightly.

| Model | Seed | Accuracy | Macro F1 | Confusion matrix (true rows, predicted cols: anxiety/depression) |
|---|---:|---:|---:|---|
| E1 | 42 | 87.10% | 87.09% | [[209,39],[25,223]] |
| E1 | 123 | 87.50% | 87.49% | [[209,39],[23,225]] |
| E1 | 456 | 87.30% | 87.29% | [[209,39],[24,224]] |
| E2 | 42 | 87.70% | 87.70% | [[215,33],[28,220]] |
| E2 | 123 | 87.70% | 87.70% | [[215,33],[28,220]] |
| E2 | 456 | 87.70% | 87.70% | [[215,33],[28,220]] |

Per-seed actual result file: [CP-06-Dataset-A-CPU-Validation-Results.json](CP-06-Dataset-A-CPU-Validation-Results.json). Includes class-level P/R/F1, specificity, ROC-AUC, AP, confusion matrices, MCC, kappa, Jaccard, LR Brier and runtime. All outputs are aggregate; no row-level predictions, plots exposing source words or text, model weights, feature vocabulary, private IDs or row fingerprints. Synthetic results in [the preceding checkpoint](CP-06-Synthetic-Baseline-Checkpoint.md) remain separate.

## 3. Execution environment

Owner approved the existing CPU-first environment; no dependency/model installs or GPU in this milestone. Windows 11 x86-64, Python 3.13.5, scikit-learn 1.7.0, NumPy 2.3.1, SciPy 1.16.0, joblib 1.5.1, threadpoolctl 3.6.0, thread limit 4. This is a documented software deviation from paper versions (Python 3.10, sklearn 1.4). It is not a lock-validated transformer environment; no PyTorch or checkpoint loading. Observed preparation time 2.024s and shared vectorization time 2.167s, 50,000 vocabulary features; mean fit time E1 0.158s, E2 0.0645s; mean batch prediction time for 496 validation rows E1 0.00126s, E2 0.000485s. Timings are single-machine observations (not controlled speed benchmarks), fit excludes shared vectorization/cleaning. A SciPy deprecation warning was observed in previous synthetic execution; all real fits completed without convergence warning. No final model persisted. No cloud spend.

| Test/verification | Observed |
|---|---|
| CP-04 | 32 passing |
| CP-06 synthetic baseline/metric | 8 passing |
| CP-06 pinned-real runner synthetic guard tests | 4 passing |
| Combined suite | **44 passing, 0 failures/errors** |
| Compile check | Exit 0 |

Re-run from repository root only within owner-approved noncommercial local research scope. Data remains outside repository. CLI requires exact pinned bytes, explicit local research acknowledgement and verifies all split/quarantine counts before fit; the acknowledgement does not establish licensing. No arbitrary corpus or option to evaluate test labels. CP-04 fail-closed contract config remains unchanged.

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests -q
python -m prostack_mh.cp06_real_cpu --data-dir "<local author-release directory>" --acknowledge-local-research-only
```

## 4. Scope and next decision

- This is CP-06 progress, not completion: two actual classical methods; no actual transformer or ensemble performance yet.
- Preserve untouched 496-row test set. Do not evaluate on it before all registered methods/checkpoints/seeds are frozen in CP-08.
- Source class labels may have lexical shortcuts (CP-02), author and pretraining overlap unverified, alternate corpus differs from ProStack-MH; no claim of reproducing published results, no clinical validity.
- Transformer dependency lock, safe model artifact downloads and GPU availability/calibration are not approved/setup. DeBERTa/MentalBERT issues remain. No CPU-only fallback pretending full FP16 training.
- Obtain owner's next compute decision before any model downloads, GPU use or additional training beyond the approved CPU baseline run; no external source-data sharing. Clarify research authorization conditions before extending beyond the current explicitly limited local research use. CP-07 and CP-08 have not begun.

**Stop after this checkpoint.** The first genuine CPU validation metrics have been measured and the final test set remains unopened for prediction.
