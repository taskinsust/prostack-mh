# CP-03 — Experiment protocol, reproducibility and test gates

**Date:** 2026-12-30  
**Status:** Design-only; proposed for owner review.  
**Related design:** [CP-03-System-Architecture.md](CP-03-System-Architecture.md).  
**Previous evidence:** [CP-01 feasibility](CP-01-ProStack-MH-Reproduction-Feasibility.md), [CP-02 preparation](CP-02-Dataset-Preparation.md), [CP-02 aggregate audit](CP-02-Dataset-Audit-Results.json). CP-01/02 were accepted by the owner; CP-03 design was explicitly authorized. The CP-02 preparation rule is not yet executed. Dataset usage rights remain unverified.

## 1. Scientific objective and frozen input

Implement the two-encoder, OOF probability-stacking **method** from ProStack-MH Algorithm 1, evaluate it against single-model and classical baselines on the same authorized Dataset A post-category benchmark, and test whether aggregation helps. Do not claim exact-paper reproduction, clinical validation, author-disjoint evaluation, or out-of-platform generalization. A negative improvement is a valid experiment result; do not modify the test set or hyperparameters to recover the paper's reported 93.38% accuracy or F1 0.9302.

| Source data (combined title/body release) | Verified rows | SHA-256 |
|---|---:|---|
| `both_train.csv` | 13,727 | `f047dba091ad4a1553998a5e428d6012195296a6c1560d4411872f4027b605b2` |
| `both_val.csv` | 1,488 | `3caf0abe998f8695dedce27ee7bcd0d49ec914590fee22c8044e56815d89d678` |
| `both_test.csv` | 1,488 | `492686b8e0a425533eb4e097234bdd47035ebe252ed43bfc89566a14041eee8c` |

Read exactly these three files, not title-only and post-only copies. Verify hash, CSV schema, null fields, original class mappings, and label integrity. Downloaded total 16,703; actual binary target total 5,864 (2,918 anxiety, 2,946 depression). Keep source IDs in restricted local process only. Filter source class IDs 1 and 3 to target `anxiety=0`, `depression=1`. Apply the approved CP-02 near-duplicate connected-component rule before creating any model tensors or split manifests: quarantine each mixed-label group; keep a deterministic one record for same-label duplicates with test > validation > train precedence, stable ID tie-break. This is a lexical content audit, not evidence of author isolation.

Expected counts after applying the CP-02 rule to the pinned release (projections from real aggregate measurements, not new cleaned data exports):

| Partition | Anxiety | Depression | Total | Role |
|---|---:|---:|---:|---|
| Train | 2,419 | 2,447 | 4,866 | OOF fold fitting, OOF meta fit, final base fitting |
| Validation | 248 | 248 | 496 | Final base checkpoint selection, development diagnostics; never train meta |
| Test | 248 | 248 | 496 | Locked final evaluation only |
| **Total** | **2,915** | **2,943** | **5,858** | Six conflicting training records projected removed |

Preserve outer split assignments. Hash deterministic private split manifest and aggregate summary before fitting; verify no overlap in record IDs or flagged near-duplicate groups. Abort on unexpected count or ambiguity; record and seek owner approval of changed eligibility rules rather than silently rebuilding split. If later a validated author-group map is obtained, pre-register a new group-based benchmark separately; never infer users from IDs, text or style. No raw corpus, post IDs, private manifests or record-level predictions in GitHub. The mere fact these source files were downloadable does not establish training rights; real-data fitting stays blocked until the owner documents applicable rights and intended processing environment.

## 2. OOF stacking and anti-leakage protocol

Three independent repeat seeds: 42, 123, 456 (paper IV-F.1). Within each seed, deterministic sorted private record keys form the training pool. `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` creates five disjoint outer folds over eligible training posts; same assignments for both base learners. No author group is available, so call this **stratified post-level OOF**. Fold sizes around 973–974 posts, not author-based. Use the seed to deterministically derive all inner splits, resampling decisions, head initializations, loader order and SHAP permutation seeds; log derived seed rule (e.g., `seed*100+fold_index` for inner split, distinct namespaces for other random operations).

```mermaid
flowchart TB
    T[4,866 cleaned training posts] --> F[5 stratified folds: seeded original rows]
    F --> I[Four folds: inner fit and 15% inner selection]
    F --> O[Remaining fold: OOF prediction only]
    I --> R[Fit branch A and B independently]
    R --> C[Select checkpoints on inner selection]
    C --> O
    O --> J[Repeat for all 5 folds; align by private key]
    J --> M[4,866 x 4 OOF probability matrix]
    M --> L[Fit LR meta-learner]
    T --> P[Final A/B fit on full train pool]
    V[496 outer validation posts] --> P
    P --> B[Frozen base checkpoints plus OOF-trained LR]
    L --> B
    X[496 outer test posts] --> Z[Final evaluation]
    B --> Z
```

For each seed and fold:

1. Reserve all records in fold `k` as OOF; split the other four folds into an inner fit subset and 15% stratified inner-selection subset using the derived seed. This inner subset is the only per-fold checkpoint selection data. In particular, do not compute or compare epoch-level OOF metrics to choose checkpoints; that would leak OOF targets into selection. Do not reuse the outer validation set as inner selection for meta-feature generation.
2. On the inner **fit subset only**, balance classes via seeded random upsampling with replacement of the minority to the observed majority count (repeat real eligible rows, no synthetic examples, no SMOTE, no forced 4,000 per class, no downsampling of the nearly balanced majority). Both encoders receive the same resampled index sequence; inner selection and OOF retain their original distribution. Tokenize with fixed pretrained tokenizers and preprocessing; fit any learned transform or vocabulary solely on that model's fitting subset. The original study sampled to 4,000 per class; this is a transparent Dataset A-specific deviation to avoid excessive repeat exposure. Record original and resampled supports in each fit manifest.
3. Initialize each branch from its pinned pretrained revision and a new binary head; fit independently, select best epoch by inner-selection macro F1 (tie: lower selection cross entropy, then earliest epoch). The reserved OOF fold is not passed to trainer, early stopping, scheduler tuning, feature fitting, resampling or checkpoint choice. Predict it once using its selected branch checkpoints. Each OOF row logs fold, branch and model artifact hash locally; it receives exactly one prediction per branch and no duplicate/oversampled rows. No OOF row participates in training or selection of its prediction model.
4. Repeat five times. Check both branch sets exactly equal the eligible training ID set and have no duplicates, join by key (never positional concatenation without verifying keys), validate label agreement and class order, probability finiteness/range/sums. Build `S[N,4]` from original unique OOF rows and `Z[N,4]` from raw OOF logits. The target `y[N]` corresponds to those same records. Fail if any missing, repeated, foreign or held-out IDs. Train the fixed logistic probability stack and separate raw-logit ablation only on their respective OOF matrices. The meta learner receives original (unresampled) OOF data and `class_weight=balanced`; no OOF threshold or model selection based on apparent in-sample LR metrics. OOF branch predictions can help debug, but LR fit-set performance is not unseen performance.
5. Final fit: independently initialize both final branches from the same pinned base revisions, balance the entire 4,866 training pool to 2,447 per class (4,894 presentations per epoch, including 28 repeat rows), select best epoch via outer 496 validation posts. Freeze full-trained branches together with the seed's OOF-trained LR. This paper-compatible stacking convention supplies final branches more training examples than the inner-fold models that generated OOF; this possible distribution shift between OOF and final outputs is acknowledged. Compare calibration/branch disagreement on outer validation only; no test-driven refit. Do not use validation labels to fit the LR. Use final branch checkpoints for the single-branch and averaging ablations (no additional head training).
6. After all methods and seeds, model revisions, hyperparameters, selected checkpoints, feature order, dataset version, analysis plan and run manifests are frozen and verified, evaluate the same unchanged test set once per registered seed/model. No additional exploration/tuning using test labels. If a failed run must be repeated, log technical reason and preserve failure; use unchanged config and seed, not a different one chosen by test score. If design changes after test viewing, treat tests as development data for that new design and seek an independently held-out evaluation set instead of relabeling it untouched.

**Outer isolation invariant:** `fit_ids ∩ selection_ids = empty`, both are disjoint from `oof_ids` and outer held-out IDs; `OOF prediction IDs = original unique train IDs` per branch and seed. Full final fits use only train IDs for gradient/vocabulary/transform fit; only selection metrics on outer validation. No claim of independence among authors or pretraining/benchmark corpora.

## 3. Fixed experiment configuration (proposal, not executed)

| Parameter | Planned value | Source/decision |
|---|---|---|
| Seeds, OOF folds | 42, 123, 456; 5 folds | Paper |
| Backbone | `FacebookAI/roberta-base`, `distilbert/distilroberta-base` | Paper model families; model revisions pending lock |
| Raw input | paired sanitized title/body, max sequence length 320 incl. specials | Dataset A/Algorithm 1 adaptation |
| Optimizer and LR | AdamW, 2e-5 | Paper IV-A |
| Per-device batch / gradient accumulation | 8 / 2 (one GPU; effective 16) | Paper IV-A; if unavailable, 4 / 4 requires documented run-config approval |
| Weight decay | 0.01, exempt bias and normalization weights | Explicit reconstruction choice; paper not pinned |
| Schedule | linear decay, warm-up ratio 0.1 | Explicit reconstruction choice; paper schedule unclear |
| Dropout | classifier head 0.2; retain backbone defaults | Paper grid refers to head dropout |
| Label smoothing | 0.05 | Paper IV-A |
| Maximum epochs | 30, checkpoint every epoch; no metric-based early termination | Paper max; select best macro F1 on designated selection set |
| Checkpoint tie | lower eval loss, then earliest best epoch | Explicit reconstruction choice |
| Gradient clipping | max norm 1.0 | Paper |
| Precision | FP16 on supported GPU, FP32 metric accumulation and final probabilities; FP32 CPU synthetic tests | Paper FP16; device capability logged; no silent precision change |
| Base training | Full supervised fine-tuning, fresh head; no data augmentation | Paper algorithm family |
| Logistic regression | L2, `lbfgs`, class balanced, C=1.0, max_iter=2000, intercept | Paper IV-A |
| Prediction decision | first class argmax (0 anxiety if tie), no threshold tuning | Paper Algorithm 1 |
| Fold inner-selection ratio | 15% of four non-OOF folds | Explicit reconstruction choice |
| Near-duplicate threshold | Jaccard ≥ 0.8 on 5-word normalized body shingles, connected groups | Approved CP-02 |

The paper reports a 12-combination learning-rate/batch/head-dropout grid and a 4-value LR C search. To bound compute and preserve a comparable paper-aligned design, predeclare the paper's selected hyperparameters for the **primary** alternate benchmark; do not run a new grid or Bayesian optimization in this scope. Any secondary tuning design must be separately approved, confined to training/validation, and reported as different from the primary experiment. Record hardware, GPU/driver/CUDA, OS, Python, package lock, deterministic algorithms settings (where supported), model revisions and hashes, dataloader seeds, epoch steps, peak memory, runtime, training status and code/config/data commit IDs. Run-to-run nondeterminism can remain on GPU; report it instead of promising bitwise reproducibility of trained models.

## 4. Baselines and ablations

All compare on the identical 496-post test manifest, same target labels, text preparation, seeds and fixed task definition. The paper uses derived features; here the classical/neural representations below are explicitly raw-text substitutes. Distinct model families use their own tokenizers; do not force BPE on BERT/DeBERTa. For trainable methods, create full-train balanced sample from eligible training only; use validation for checkpoint selection where applicable. Test is never used to fit vocabulary, scaling, tuning, calibration, threshold, head or model.

| ID | Configuration | Scope |
|---|---|---|
| E1 | TF-IDF + LR: `TfidfVectorizer` unigram/bigram, 50k max features, sublinear TF, L2 norm, default token pattern; fit on original unique training text (`title + '\n\n' + body`), transform fit and held-out rows, LR L2/LBFGS C=1.0 max_iter=2000 | Classical baseline; no outer test/val fit; record library defaults explicitly |
| E2 | Same trained TF-IDF vectorizer, LinearSVC C=1.0 | Classical baseline; use decision_function for ROC/AP, not invented probabilities or unapproved test calibration |
| E3 | BiLSTM with train-only word vocabulary (≤50k; unknown/pad/field separator), max 320 tokens, learned 128-d embeddings, two bidirectional recurrent layers hidden 128/direction; pooled final hidden head, dropout 0.2, AdamW lr 1e-3, batch 16, max 30 epochs, outer-validation best macro F1 | Explicit reconstructed non-transformer baseline; paper details not fully specified; pad/mask correctly |
| E4 | RoBERTa-base final branch A | Single-transformer baseline and ablation; no additional fine-tune |
| E5 | [microsoft/deberta-base](https://huggingface.co/microsoft/deberta-base) | Transformer baseline, same common fit config where applicable, proper tokenizer |
| E6 | [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | Transformer baseline, proper tokenizer |
| E7 | [mental/mental-bert-base-uncased](https://huggingface.co/mental/mental-bert-base-uncased) | Mental-health domain baseline, card currently indicates CC BY-NC 4.0; verify access/licensing/model provenance separately, including potential Reddit pretraining overlap |
| E8 | DistilRoBERTa final branch B | Single-branch ablation; no additional fine-tune |
| E9 | Equal probability average of E4/E8 | Non-learned ablation |
| E10 | LR on both OOF raw logits | Learned logit-stack ablation |
| E11 | LR on both OOF probability vectors | Primary ProStack-MH reconstruction |

If a model is gated, incompatible, unlicensed or resource-blocked, mark that row `not_run` with reason. Do not replace it with a different model under the same name or fabricate a score. TF-IDF/LR and TF-IDF/SVM are two variants of one paper baseline family. The full experiment reports all completed registered conditions, including negative results. A limited smoke run must not be reported as the full benchmark. Pretraining data overlap with this Reddit corpus is unverified for all models, particularly MentalBERT and GoEmotions; evaluate and disclose this distinct limitation even when the supervised splits are clean.

## 5. Evaluation and inferential policy

Primary endpoint: **macro F1** on unseen test posts, arithmetic mean of the two per-class F1 scores, as declared in the paper's metric protocol. Primary comparison is E11 vs E4 (RoBERTa), specified before looking at Dataset A test results. Secondary comparisons E11 vs E8/E9/E10 and remaining baselines are descriptive. No required score or required positive improvement.

| Metric | Definition and reporting |
|---|---|
| Confusion matrix | Rows actual, columns predicted, fixed labels `[anxiety, depression]`; support count matches 496 (248 each projected) |
| Accuracy | Correct / total; counts and percentage (report denominator) |
| Precision/recall/F1 | Per class, unweighted macro, and separate depression-positive binary versions; zero-division policy 0; report undefined support if encountered |
| MCC | Binary Matthews correlation coefficient; signed [-1,1] |
| Jaccard | `TP/(TP+FP+FN)` depression-positive, plus per-class and macro; use zero-division 0 |
| Cohen kappa | Unweighted label agreement adjusted for chance |
| ROC-AUC | From real scores, one-vs-rest for both classes; report class-specific and macro, not computed from hard labels; LinearSVC uses signed margin (negate for anxiety), no fictitious probabilities |
| PR curves/AP | Per-class precision-recall curve and average precision; report macro AP and explicitly separate from trapezoidal PR-AUC if also computed; do not equate AP with arbitrary curve area |
| Calibration diagnostic | For methods with probabilities only: Brier score on depression probability, 10 equal-width reliability bins with count and mean predicted score vs observed fraction; ECE weighted absolute bin gap. These measure benchmark score calibration, not clinical confidence. SVM margin excluded unless independently calibrated under a separately approved plan |
| Branch disagreement | Fraction of posts whose branch argmax differs, support and correctness stratified counts; report as descriptive audit not a reliability guarantee |
| Learning curves | Actual epoch-level train/selection loss and F1/accuracy; no fabricated curves; compare same data roles; LR has no neural epoch learning curve |
| Shortcut sensitivity | After all models are frozen, evaluate the primary stack on the identical held-out posts with case-insensitive whole-word `anxiety`, `anxious`, `depression`, `depressed`, `depressive` replaced in title/body by a constant `[REDACTED]` marker. No refitting or result-based word-list tuning. Report paired macro-F1 change, affected support; this is a deliberate distribution-shift probe, not proof of causal shortcut reliance |

Compute complete per-seed results (not pooled predictions from three identical test sets), sample standard deviation (`ddof=1`) and mean across the three seeds. Include denominators and failure states. Store aggregate curves or safe PNG/SVG charts only; no post-level predictions in repo. Label macro and depression-positive binary values distinctly because CP-01 showed the paper's numbers appear internally consistent with positive-class rather than macro averaging. Include a separate literature-reference table of paper-reported figures explicitly marked external/other dataset, never combine them with new scores in a misleading direct head-to-head chart.

**Uncertainty:** predeclare 10,000 stratified paired bootstrap resamples of test posts (248 per true class, with replacement), deterministic audit seed 20261230. For every replicate use identical sampled post indices for E11 and E4 and across all three registered seeds; compute average of per-seed macro F1 deltas. Report point delta (mean seed difference) and percentile 95% interval. This keeps paired comparisons and seed dependence; it conditions on these trained seeds and treats posts as sampling units, not authors. Do not claim author-level inference, exact published p-value reproduction, or evidence of population/clinical validity. The paper reports paired bootstrap p < 0.01 on a different user-disjoint test; we report uncertainty on the alternate benchmark and do not force significance. If any primary run is unavailable, report incomplete instead of silently changing the primary comparison. Secondary comparisons use paired descriptive deltas, no unadjusted multiplicity claims.

**Explainability:** scope follows the architecture: model-agnostic SHAP on the actual stacked score (not surrogate weights), local additivity test, preselected 40-post class-stratified cohort for global aggregate audit, GoEmotions group by predicted category (true label secondary), 28-label sigmoid output and predeclared threshold 0.5. These audits are separate from model training; explicit authorization, model revision and source rights checks are required before applying to real text. No personal or rare source text is exposed publicly. Record unexplained cases and truncation rather than making up attribution.

## 6. Planned resource envelope and run sequence

| Workload | Per seed | Total three seeds |
|---|---:|---:|
| Two branch encoders × five fold fits | 10 | 30 |
| Two final branch fits | 2 | 6 |
| DeBERTa / DistilBERT / MentalBERT baselines | 3 | 9 |
| **Transformer fine-tunes** | **15** | **45** |
| BiLSTM baseline fits | 1 | 3 |
| Classical classifier fits | 2 | 6 |
| Meta LR (probability and raw-logit) | 2 | 6 |
| Branch-only and averaging ablations | reuse final predictions | 0 incremental base fits |

Paper IV-A describes about 40–60 minutes per fine-tune on an A100 for its own setup. If these 45 fine-tunes happened to cost that same per-run time, the rough multiplication would be 30–45 GPU-hours, excluding baseline overhead, downloads and SHAP. This is **not a runtime or cost estimate for Dataset A or the user's machine**. Actual text lengths, GPU, batch, early checkpoint behavior and software affect throughput. Full 30-epoch training is not started until a separately approved GPU/environment budget; run a small authorized throughput/memory calibration first and report measured runtime extrapolation; no cloud/raw data transfer or purchase without specific approval. Explanation budget must be measured separately. Use checkpoint/resume and manifest status so interrupted runs can resume or be marked failed; never delete failed-run evidence to make results look complete.

Execution sequence (planned later, not an approval to execute):

1. CP-04 synthetic-only scaffold and contract tests. Pin dependency/model choices in manifest, no real dataset access or training. No model downloads unless separately authorized in setup.
2. Future authorized dataset processing and preparation verification. Confirm rights and frozen inputs, materialize privately, test all invariants; owner approval after observed cleaned counts.
3. Future approved training and validation dry run/calibration, then seeded full registered run matrix if compute resources approved. Freeze manifests before test access.
4. Future approved evaluation and post-hoc explanations; write only aggregate results into repository.
5. Future approved local research prototype integration, acceptance and reproducibility guide. This sequence is a proposed checkpoint roadmap, not a change to the approved CP-03 design-only scope.

## 7. Test design and acceptance gates

These are prospective tests; none represent training runs or model accuracy results. Use self-authored synthetic fixtures exclusively in implementation/CI until rights clearance; real rows remain external and uncommitted. Tests must assert failures as well as success, and never use production/sensitive inputs.

| Test ID | Scope | Acceptance criterion |
|---|---|---|
| D01 | Source integrity | Correct fixture hashes pass, one-byte mismatch fails; wrong schemas/invalid IDs/labels, missing/blank input trigger fail-closed |
| D02 | Label mapping & filtering | `anxiety=0`, `depression=1`; other four source classes excluded; no source IDs/labels used as features |
| D03 | Deduplication | Synthetic exact, same-body/different-title, same-label cross-split, mixed-label and transitive near-duplicate groups follow CP-02 policy; holdout precedence deterministic; expected normalization and threshold boundary verified against brute-force reference |
| D04 | Data permissions | Unverified gate rejects real-corpus fit, evaluate and explain; synthetic mode rejects nonfixture sources; no raw/personal text appears in logs or aggregate artifacts |
| S01 | Split isolation | All train/val/test IDs disjoint, pinned counts, and eligible near-duplicate groups do not cross splits; note author grouping unavailable |
| S02 | Fold coverage | For each seed (three seeds, five folds per seed), every original unique training row predicted once by each branch; no overlap between inner-fit, inner-selection, OOF and outer partitions for that fold; mismatched or duplicate joins fail |
| S03 | Balanced training only | Toy imbalanced data demonstrates replacement only within fit indices; original OOF, val and test supports unaffected; paired branches share fit sequence |
| P01 | Preprocessing | Deterministic paired tokenization, model-specific special markers, bounded length/padding, field preservation, truncation diagnostic; no hidden label/ID leak; same preprocessor in training and inference |
| M01 | Branch probability shape | Toy logits yield `[B,2]` finite probabilities summing to 1, explicit mapping; reversed label map or malformed output fails |
| M02 | Meta contract | OOF keys exactly match unique train eligibility, no held-out data; `[N,4]` order stable; toy LR coefficient/intercept matches reference sigmoid and class argmax; no model available gives unavailable, not sample fallback |
| M03 | Bundle validation | Verify manifest/hash/model revision/schema/label map; reject tampering, untrusted pickle, missing model, unsupported mode; round-trip scores match numeric tolerance |
| E01 | Metric correctness | Independently authored hand-counted toy confusion matrix verifies per-class/positive/macro F1, MCC, Jaccard, kappa and score-based curve/AP calculations; high-level checks against sklearn |
| E02 | Benchmark comparisons | All model outputs align to frozen test IDs; identical class supports, no hyperparameter/test access in fit path; incomplete results clearly `not_run` with reason |
| E03 | Statistical reproducibility | Synthetic paired model outputs produce deterministic bootstrap intervals using fixed seed, unchanged pairing and stratification; identical predictions yield zero delta |
| X01 | SHAP consistency | Toy predictor with known contributions, same whole-stack all-ones score, additive masked baseline, no invalid offset mapping, truncation/hard budget behavior; explanations cannot mutate predictions |
| X02 | Emotion-audit separation | Replace GoEmotions mock outputs and prove stack output unchanged; validate multilabel sigmoid outputs and label mapping, never normalize 28 outputs as a class simplex; report group supports |
| A01 | Local demo | Explicit research/synthetic mode, only real trained artifact allowed to produce claimed benchmark output; valid fields and bounded input, no external data transmission or persistence; unavailable/error state, no diagnostic guidance |
| R01 | Research reproducibility | Versioned environment, sources and hashes, fold/config/commit/run IDs, seeds, status, actual measured curves/metrics; no fabricated results; `.gitignore` plus commit review for private data |

Documentation gates: verify these two design files are consistent with CP-02 counts, hashes and labels, with the paper's Algorithm 1 and IV-A/H; check OOF leakage controls, run cardinality, metric denominators, non-commercial/no-clinical-use limits and explainability independence. The CP-03 deliverable is specification; test implementation, execution and environment validation remain future work.

## 8. Checkpoint register and decision gate

| Checkpoint | State and evidence |
|---|---|
| CP-01 Research / feasibility | Approved. Repo `taskinsust/prostack-mh-reproduction`; source audit commit `9b7bebf` |
| CP-02 Dataset preparation | Owner approved the technical checkpoint; audit `f9be8eb`, specification `b7412c9`; data license/training authorization remains unverified |
| CP-03 architecture & experiment design | Design completed; awaiting review and acceptance; no new real records processed, no code implementation, no model/dependency downloads, no training or test evaluation |
| CP-04 | Proposed next scope: synthetic-only implementation scaffold and contract tests, documentation/commits; no real-data fitting or deployment. Requires explicit owner approval |

**Stop condition:** No CP-04 implementation until explicitly approved. No real-data model fitting until an applicable dataset-use authorization, model/dependency compatibility and compute environment are verified and authorized. No claim of full reproduction until the actual experiment is performed and its results are clearly differentiated from the original paper. Keep all project designs, scripts, test fixtures, versions, aggregate results and checkpoints in the private GitHub repository, not raw posts or restricted artifacts.

### References

- Hossain et al. (2026), final IEEE Access PDF supplied by owner: DOI [10.1109/ACCESS.2026.3706548](https://doi.org/10.1109/ACCESS.2026.3706548), III-D/H/I, IV-A/F/G/H, Algorithm 1, Tables 5–8. Documented parameters/metrics are paper claims, not measured here.
- Murarka et al. (2021): [research paper](https://aclanthology.org/2021.louhi-1.7/), [dataset README](https://github.com/amurark/mental-health-classification), pinned source details in CP-02.
- [Transformers v4.40.2 RoBERTa docs](https://huggingface.co/docs/transformers/v4.40.2/en/model_doc/roberta), [scikit-learn 1.4.2 StratifiedKFold](https://scikit-learn.org/1.4/modules/generated/sklearn.model_selection.StratifiedKFold.html), [SHAP PermutationExplainer](https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html), and model cards linked in architecture and baseline table. Model licenses, exact revision hashes and runtime compatibility must still be verified prior to implementation/usage.
