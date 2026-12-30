# CP-06 — Partial checkpoint: synthetic CPU baseline implementation

**Date:** 2026-12-30  
**Scope approval:** The owner confirmed this is noncommercial student research, approved CPU-first training followed by GPU transformer work, and explicitly authorized synthetic implementation while Dataset A research-use permission is clarified.  
**Status:** E1/E2 synthetic implementation and numeric metric verification complete. **CP-06 real-data execution remains blocked; CP-06 is not complete.** No Dataset A file opened, processed or evaluated during this work, no tokenizer/model downloads, no external communications, no installation or cloud transfer. CP-05 rights and setup conditions remain authoritative.

## Implemented
- `src/prostack_mh/cp06_baselines.py` implements the E1 TF-IDF + Logistic Regression and E2 same TF-IDF + LinearSVC contracts registered in CP-03. Fit independent estimators per seed (42, 123, 456), reuse train-only unigram/bigram vectorizer (50k feature cap, sublinear TF, L2 normalization), deterministic minority upsampling after vocabulary fit, C=1.0, LR L2/LBFGS max_iter=2000. E2 supplies signed decision margins to ranking metrics rather than treating them as probabilities. Data comes only from built-in invented non-personal fantasy inventory fixtures, using the CP-04 validated synthetic preparation and fixed label order. No real data input path, serialization of fitted models, download, test inference or real-data configuration.
- `src/prostack_mh/cp06_metrics.py` implements accuracy, per-class precision/recall/F1/support/specificity, macro precision/recall/F1, per-class and macro ROC-AUC and average precision, fixed-order confusion matrix, depression-positive F1, MCC, kappa, Jaccard and LR Brier score. SVM Brier is null because margins are not probabilities. Invalid, non-finite, misaligned or one-class inputs fail. This is the metric computation foundation; CP-03's actual learning curves, bootstraps, aggregated real run manifest/chart and final benchmark reporting remain for later approved work.
- `tests/test_cp06_baselines.py` includes eight independent tests, covering hand-counted confusion and F1/AUC/AP/Brier, margins versus probabilities, score-based ranking rather than predictions, invalid inputs, training-only vocabulary and balancing, registered seed restriction and synthetic execution/reporting guardrails.

## Execution evidence

Local Python 3.13.5, scikit-learn 1.7.0, NumPy 2.3.1, SciPy 1.16.0, joblib 1.5.1, threadpoolctl 3.6.0 already installed on CPU. Used existing CPU packages only for this synthetic implementation; **not** a resolved supported target environment or dependency lock for Dataset A training. An existing scikit-learn/SciPy L-BFGS-B deprecation warning appeared; fitting succeeded. No package installation.

Run from repo root (existing environment with the above libraries):

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests -v
python -m prostack_mh.cp06_baselines
python -m compileall -q src tests
```

| Verification | Observed outcome |
|---|---|
| Existing CP-04 contract tests | 32 passed |
| CP-06 synthetic baseline tests | 8 passed |
| Combined suite | **40 passed, 0 failures/errors** |
| Built-in synthetic E1/E2 fits | 6 real estimator fits, three seeds per method |
| Train/validation fixture sizes | 17 unique train; 18 balanced presentations; 4 synthetic validation; 0 test rows scored |
| Python compile check | Exit 0 |
| Real Dataset A training/evaluation | **Not run, 0 runs; research metrics null** |

[CP-06 synthetic baseline execution evidence](CP-06-Synthetic-Baseline-Evidence.json) contains measured synthetic fit/inference timings and synthetic-only metrics, not benchmark scores. The vocabulary contains engineered color cues correlated with arbitrary fixture labels, so simple models achieved perfect toy accuracy on four fictional validation examples in this execution. This is deliberately only a test of wiring, not evidence of generalization, mental health classification performance, paper reproduction, or clinical efficacy. No synthetic result will enter the research comparison table or charts. Inference timing is tiny toy execution, not a throughput estimate. The self-authored fixture test portion is prepared for integrity checks only; no test predictions or metrics were generated.

## Remaining CP-06 gate

The selected author release is [Dataset A author repository](https://github.com/amurark/mental-health-classification) and [author-linked Drive folder](https://drive.google.com/drive/folders/11aW_fpXjA-O51uv3xYY3xj6NWGh1VYh_?usp=sharing); owner was given these links. Research invitation supports the stated purpose, but no documented applicable data-use clearance was provided; owner directed synthetic implementation while permission is clarified. Do not treat this partial checkpoint as training clearance. Preserve CP-04 configuration and CP-05 fail-closed readiness record. Real dataset processing and benchmark evaluation will resume only after documented rights/conditions and approved isolated supported environment, then the first actual validation metrics for E1/E2. No transformer work, CP-07, CP-08 or test access until their approvals.

**Stop here: partial CP-06, synthetic baseline milestone only.**
