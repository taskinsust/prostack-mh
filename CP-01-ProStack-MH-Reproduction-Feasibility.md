# CP-01 — ProStack-MH: purpose, research and feasibility

**Date:** December 30, 2026  
**Purpose updated:** December 31, 2026 (see Project purpose)  
**Project:** Extension of our published ProStack-MH work to a different dataset, followed by a prototype  
**Checkpoint state:** Investigation complete with a blocking data-access dependency; awaiting owner review  
**Scope approval:** CP-01 research only. No repository creation, model training, application implementation, external contact, or data substitution was performed in this checkpoint.

## Project purpose

This project extends our own published work. Taskin Khaleque, who leads it, is a co-author of the ProStack-MH paper (section 2). It has two parts:

1. **Apply the paper's approach to a different dataset.** Use the same method, two language models combined by logistic regression, on data the paper didn't use, and report what it gives.
2. **Build a prototype.** Turn the work into something people can open and try: a page that compares questionnaire answers with a person's own words, using invented cases. ProStack-MH appears there as a second view.

It doesn't try to repeat the paper's exact numbers. The data is different, so the scores can't be compared directly. It also isn't an independent replication, because a co-author of the paper carried it out.

**What happened next:** route B in section 6 was chosen. [CP-02](CP-02-Dataset-Preparation.md) prepared the new dataset, [CP-08](CP-08-Final-Test-Checkpoint.md) reports the final result, and [CP-10](CP-10-Prototype-Checkpoint.md) covers the prototype.

> **About this update:** this section was added on December 31, 2026, after the experiments and the prototype were finished. CP-01 first described the project as an "independent reconstruction". Sections 1 to 7 are the original December 30 findings, except for the route B status in section 6. Where they say "independent", read "carried out separately from the original code and data".

## 1. Executive decision

The two-encoder probabilistic-stacking method can be reconstructed independently from the paper. Reproducing its exact published training run, user-disjoint test results, global token explanations and affective analysis is **not currently feasible** from the paper alone. The primary dataset page cited in the study currently returns a missing-page response in a browser; neither the data archive nor original trained artifacts are available to us. This is a blocking dependency, not evidence that the dataset was definitively deleted.

We should distinguish (A) same-dataset reproduction, which requires the original released features and sufficient provenance, (B) an independently measured reconstruction on a different authorized dataset if the owner separately approves that deviation, and (C) a synthetic-only engineering demonstration, which cannot validate the research. Do not present B or C as reproducing the published metrics.

## 2. Primary research specification

**Paper:** M. Hossain, T. Khaleque, M. J. Islam, S. R. Das, A. A. Noman, M. K. Morol, T. H. Liew and D. Nandi, *ProStack-MH: An Explainable Stacked Transformer Approach to Anxiety–Depression Differentiation in Real-World Mental-Health Discussions*, IEEE Access, vol. 14, pp. 112865–112890, 2026. DOI: [10.1109/ACCESS.2026.3706548](https://doi.org/10.1109/ACCESS.2026.3706548). [S1, S2]

The reconstruction target is the binary classification of English-language posts assigned to depression- or anxiety-related forum categories—not diagnosis of their authors. The intended method comprises two independent base classifiers, out-of-fold probability generation, a learned logistic regression combiner, held-out evaluation, and explanation/audit tools outside the training decision path.

### 2.1 Evidence-to-implementation mapping

| Component | Paper specification | Reproduction status / future requirement |
|---|---|---|
| Corpus | Original 28,200 posts; study reports 26,834 cleaned, multi-category records | Paper-reported; released files and actual counts not inspected |
| Binary labels | Anxiety = 0; depression = 1 | Deterministic mapping, subject to checking actual data labels |
| Group isolation | Approximately 70/15/15 train/validation/test, disjoint author groups | Requires pseudonymous group identifiers or verified pre-split assignments; row-wise random split is not equivalent |
| Cleaning | Staff/guideline exclusion, deduplication, valid feature vectors | Some operations depend on unavailable raw inputs and metadata. Feature-row validation remains possible with derived release |
| Sampling | Training-only class resampling; 4,000 observations per binary class, 8,000 total | Apply only within training folds, never before assignment to a holdout group; preserve originals in held-out folds |
| Encoder A | RoBERTa-base, ~125M parameters | Obtain a pinned official pretrained revision; independent task weights must be trained |
| Encoder B | DistilRoBERTa-base, ~82M parameters | Obtain a pinned official pretrained revision; independent task weights must be trained |
| Stacking | Five-fold OOF prediction; concatenate two 2-class softmax outputs to a four-feature vector; logistic regression | Core algorithm unambiguous; fold membership, data format and final refit details require documented reconstruction |
| Meta-learner | L-BFGS, balanced class weight, C=1.0, max iterations 2,000 | Directly implementable |
| Evaluation | Identical user-wise holdout for baselines and stack; accuracy, precision, recall, F1, MCC, Jaccard, Cohen's kappa, ROC/PR curves | Metrics can be defined explicitly; exact comparison depends on same data and splits |
| Ablation | Individual encoders; simple probability average; logit stacking; probability stacking | Directly reconstructable with the same frozen test set |
| SHAP | Local/global attribution over tokens | True source-token SHAP cannot be recovered from a dense whole-post vector; feature-group attribution is a distinct, labeled alternative |
| GoEmotions | Separate post-prediction affective audit | Tokenized text and a specified, verified GoEmotions classifier are required; it must not feed the classifier |

Source: study sections III–IV and Algorithm 1, final published-version text hosted at S1. Items in the right column are independent feasibility judgments.

### 2.2 Published experimental settings to retain if compatible with verified input format

| Parameter | Paper-reported configuration |
|---|---|
| Environment | Colab with NVIDIA A100; Python 3.10, Transformers 4.40, PyTorch 2.2, scikit-learn 1.4 |
| Base optimizer | AdamW |
| Learning rate | 0.00002 |
| Effective batch size | 16 (8/device × 2 gradient-accumulation steps) |
| Dropout | 0.2 |
| Label smoothing | 0.05 |
| Gradient clipping | 1.0 |
| Maximum raw-token sequence length | 320, applicable only if using a real token sequence |
| Precision | FP16, GPU-compatible |
| Maximum epochs | 30; use best validation-F1 checkpoint |
| Reported seeds | 42, 123, 456 |
| TF-IDF comparison protocol | Unigrams/bigrams, sublinear scaling; paper describes up to 50,000 features for baseline |

Do not assert that these settings guarantee the reported numbers. Learning-rate schedule, exact split assignment, preprocessing versions, feature scaling, pretrained revision, feature-to-encoder adapter, tuning/early-stopping details and the emotion model checkpoint remain unverified. The documented grid and training configuration should be rechecked against the source PDF tables if available.

### 2.3 Reconstructed conceptual pipeline (specification only)

1. Audit the released data and provenance; filter target labels and perform defensible deduplication. Assign each eligible author group to one outer partition before training, and retain the holdout unmodified.
2. In the training partition, create five group-disjoint folds, then resample only the fold's fitting subset. Learn every fitted transform within the fitting subset; never use held-out rows to learn preprocessing or meta-features.
3. Fit independent RoBERTa and DistilRoBERTa branches on four folds. Predict both class probabilities on the remaining fold. Repeat to obtain exactly one out-of-fold row per original training example.
4. Concatenate probabilities in a fixed order: `[P_A(anxiety), P_A(depression), P_B(anxiety), P_B(depression)]`. Fit logistic regression using these OOF rows and their labels. No held-out test probabilities may be used to fit/choose the combiner.
5. Refit the two base branches on the training pool (documented reconstruction choice unless a more specific paper procedure is recovered); use validation for selection. Freeze the complete stack and evaluate on the untouched test partition. Repeat the specified seeds and retain seed-level outputs and aggregate uncertainty.
6. Audit tokens only when actual, authorized text is available. If only numeric data exists, report numerical-feature attribution separately from token SHAP. Apply GoEmotions to authorized text as a distinct post-hoc analysis.

## 3. Dataset access investigation

| Item | Finding |
|---|---|
| Name | Mental Health Social Media Derived Features (Moinul, Kaggle) |
| Citation URL | https://www.kaggle.com/datasets/moinul23/mental-health-social-media-derived-features |
| License | CC0, stated by the study in section III-A; not independently verified against a currently downloadable dataset or license card |
| Web retrieval | Citation URL and public dataset metadata endpoint were inaccessible to the research tool |
| Direct browser observation | December 30, 2026: Kaggle displayed “We can't find that page.” No usable file listing, data card, schema or download link was exposed |
| Local metadata request | Failed at DNS lookup; no HTTP response and no dataset archive recovered |
| Additional discovery | Exact identifier and citation searches found the paper but no verified alternative copy of the original archive |
| Availability conclusion | Primary data blocked; actual dataset contents, version, size, row count, feature dimensions, user grouping identifiers and terms cannot be independently confirmed |

### 3.1 Paper-described feature groups, not verified against data bytes

- Lexical block: 1,000 TF-IDF unigram/bigram values.
- Semantic block: purported 768-dimensional Sentence-BERT values from `all-MiniLM-L6-v2`.
- Numeric block: word count, character count, sentiment polarity.
- Target: forum category.

The actual file type, data dictionary, missing-value pattern, duplicated records, per-class counts, vocabulary column names, group identifiers and fixed split assignments remain unknown. A true corpus audit is a gating dependency, not a claim of completed verification.

### 3.2 Data intake acceptance criteria (for a later approved phase)

1. Identify the exact archive, authoritative data-use terms, version/date and file SHA-256 checksums.
2. Verify shape, numeric schema, actual feature dimensions, classes, grouping/split fields, schema version and finite values; document missing or conflicting records without disclosing personal text.
3. Confirm permission to use any raw text and pseudonymous grouping fields; never attempt to recover text or identities from derived vectors.
4. Preserve source data outside Git; Git holds only code, safe aggregate metadata and non-identifying synthetic test fixtures. Do not commit raw social posts, usernames, personal identifiers or access tokens.
5. Confirm the dataset has viable grouping or documented split membership. If not, prohibit claims of author-disjoint evaluation and seek owner approval on a revised protocol.

## 4. Material reproduction gaps and interpretation decisions

| ID | Finding | Consequence | Proposed resolution (not yet executed) |
|---|---|---|---|
| G-01 | Cited Kaggle page unavailable | Cannot audit or train on the paper's cited release | Recover an authorized version through the dataset owner or a verified copy; do not silently replace |
| G-02 | Sections III-B/III-D say numerical representations replaced original text; Algorithm 1 and Fig. 3 describe raw-token processing | Input pathways differ materially | Treat III-D as the explicit experimental-data clarification; design an adapter/feature representation only after inspecting the actual release; document the token-based algorithm as an alternate route |
| G-03 | Paper describes 768-dimensional `all-MiniLM-L6-v2` vectors; its official model card documents 384 dimensions [S3] | Potential different model, concatenation, projection, or paper typo | Inspect actual stored dimensions and metadata; never pad, truncate or invent an undocumented vector transformation to match the paper |
| G-04 | Paper states metadata removed, yet claims user-wise splitting | If grouping was removed from the released dataset, leakage prevention is not independently reconstructable | Require pseudonymous group IDs or verified, fixed user-disjoint split manifest; do not infer authors by text or embeddings |
| G-05 | RoBERTa accepts token IDs or embedded sequences with expected hidden size [S4]; a pooled sentence vector is not a token sequence | How the reported derived vector was fed to the pretrained encoders is under-specified; 320 token truncation is meaningless for an already pooled vector | Evaluate and document a single approved adapter, e.g., explicit learned projection and short feature sequence; treat this as an independent implementation assumption, not original code |
| G-06 | Token SHAP and GoEmotions need actual text, but the public release is described as numerical only [S1, S5] | Cannot reproduce the paper's corpus-level text explanation and emotion analysis on numeric data alone | If authorized raw text is unavailable, conduct only numeric SHAP or omit audit; use separate authorized text for a separate evaluation after approval |
| G-07 | Exact split manifest, feature-extraction vocabulary/weights, model revisions and training checkpoints absent | Exact run reproducibility and same inference preprocessing not guaranteed | Record assumptions, checkpoint all configs and immutable inputs, seeds, metrics and model versions; independently train weights |
| G-08 | Reported metric averaging needs clarification (see section 5) | Macro and positive-class metrics could be compared incorrectly | Report both class-specific and macro scores with confusion matrix and explicit positive label; do not tune to match published results |
| G-09 | Dataset labels describe forum categories rather than independently established clinical diagnoses; single community, English and limited demographic information | No claim of clinical validity, diagnosis, individual risk prediction or untested cross-platform generalization | Research-only application and evaluation; synthetic examples for demonstrations; do not store personal/patient input |
| G-10 | A100 training used in study; earlier local runtime inspection found CPU-only PyTorch | 5 folds × 2 base encoders × 3 seeds, plus baselines/refits, may be expensive without GPU | Later obtain owner approval of GPU environment/compute budget before training; no purchase or deployment in CP-01 |

## 5. Published benchmark and metric audit

The paper reports a multi-category post split of 19,090 training, 3,889 validation and 3,855 test records (26,834 overall). It separately reports a binary test set of 2,086 records: 1,105 anxiety and 981 depression. It describes 4,000 training samples per binary class after resampling. The published headline metrics are preserved below as reported, not achieved here. [S1, IV-A/B/F/G]

| Metric | Paper-reported |
|---|---:|
| Accuracy | 0.9338 |
| Precision | 0.9228 |
| Recall | 0.9378 |
| F1 | 0.9302 |
| MCC | 0.8674 |
| Jaccard | 0.8696 |
| Cohen's kappa | 0.8673 |
| ROC-AUC | 0.98 |

The reported seed range was 0.9312–0.9351 for accuracy and 0.9271–0.9318 for F1. The paper identifies a comparison against six baseline families (TF-IDF + LR/SVM, BiLSTM, DistilBERT, MentalBERT, DeBERTa, RoBERTa); the reconstruction should include both classical variants, separate model scores and the stated ablations. Report bootstrap inference at author-group level if groups are verified, as repeated posts from individual users are dependent. Document whether test predictions are per seed or averaged and keep the baseline/test sets identical.

### 5.1 Inferential consistency check, not a transcription of Figure 9

Given the reported class supports, accuracy, positive-class precision and recall, the integer matrix below is an internally consistent reconstruction. Its values are **inferred**, not directly read from Figure 9 during this checkpoint:

| Actual / predicted | Anxiety | Depression |
|---|---:|---:|
| Anxiety | 1,028 | 77 |
| Depression | 61 | 920 |

Using depression as the positive class gives accuracy 0.9338447, precision 0.9227683, recall 0.9378186, F1 0.9302326, MCC 0.8674442, Jaccard 0.8695652 and kappa 0.8673416. All round to the reported values. The corresponding macro F1 is approximately 0.93367, not 0.9302; macro precision approximately 0.93338 and macro recall 0.93407. Although the setup refers to macro precision/recall/F1, this check suggests the reported values are numerically consistent with depression-positive binary metrics. Because the paper also describes averaging runs, the exact aggregation and plotted figure should be confirmed rather than assumed. The future evaluation must report binary-positive and macro-average metrics separately and derive ROC/PR curves from probability scores, not from the hard-label confusion matrix.

## 6. Feasibility routes — owner decision required

| Route | What it permits | What it cannot prove | Status |
|---|---|---|---|
| A — recover the cited dataset | Same-release feature audit, retraining, matched task; potentially user-wise evaluation with required group metadata | Exact results without split and adapter details; token explanations without text | Preferred; currently blocked |
| B — authorized substitute corpus with anxiety and depression labels and stable group IDs | Independent end-to-end raw-text implementation, transformer tokenization, SHAP, emotion profiling and new evaluation | Same-dataset numerical reproduction or same label/task definition | **Chosen after CP-01.** Dataset A has no author IDs, so author-separated evaluation was not possible |
| C — synthetic-only engineering fixture | Test API, input validation and user interface without personal records | Real-world accuracy, published reproduction, generalization, clinical validity | Not a replacement for A/B |

**Candidate external research resource (investigation only):** Georgetown's SMHD dataset documents anxiety and depression groups and predefined user partitions. It contains self-reported conditions rather than the study's forum post-category labels; some users report multiple conditions and source preprocessing excludes condition-referencing posts. Access requires a signed research data-use agreement and forbids reidentification, contact, linkage, and sharing data/excerpts. [S6] If separately approved, first verify institutional/contractual access, allowed processing, class overlap handling and whether the task should be user-level rather than post-level. No request form, agreement, download or author contact has been undertaken in CP-01.

Reproduction success must be judged on provenance, faithful documented methodology and valid measured results, not a forced accuracy target. If dataset A is inaccessible and B is adopted, the correct description is an **independent implementation and validation of the ProStack-MH method on a different dataset**.

## 7. CP-01 completion and review gate

| Checkpoint deliverable | Status |
|---|---|
| Identify paper, publication and primary method | Complete |
| Extract methodology, settings and benchmark targets | Complete, with ambiguity register |
| Verify cited dataset link | Complete: missing-page observation |
| Inspect dataset file/schema/license/label distribution/user IDs | Blocked: no archive available; paper-reported facts only |
| Assess reproducibility, data provenance, evaluation and explanation gaps | Complete |
| Document recommended routes and risks | Complete |
| Owner approval to advance | Pending |

**Stop here.** CP-02 planning and all subsequent checkpoints remain unstarted. The owner must determine whether to pursue recovery of the cited dataset first or separately authorize evaluation of a substitute corpus. No Git repository, commits, application modifications or training runs were created during CP-01. Earlier unapproved-for-further-development local synthetic proof-of-concept work remains separate and is not evidence of reproducing the study. No paper data will be pushed to any repository.

## References and retrieval evidence

- **S1.** Hossain et al., 2026, final publication text (sections III, IV, V, algorithm 1, tables 4–8), DOI: https://doi.org/10.1109/ACCESS.2026.3706548. Final and accepted-author copies available at https://www.researchgate.net/publication/407611371_ProStack-MH_An_Explainable_Stacked_Transformer_Approach_to_Anxiety-Depression_Differentiation_in_Real-World_Mental-Health_Discussions .
- **S2.** Multimedia University repository bibliographic record: https://shdl.mmu.edu.my/16470/ .
- **S3.** Sentence Transformers, official `all-MiniLM-L6-v2` model card: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 .
- **S4.** Hugging Face Transformers RoBERTa documentation, input embedding shapes: https://huggingface.co/docs/transformers/model_doc/roberta .
- **S5.** Google Research GoEmotions dataset, code, model card and labels: https://github.com/google-research/google-research/tree/master/goemotions .
- **S6.** Georgetown Information Retrieval Lab, SMHD resource and controlled-access terms: https://ir.cs.georgetown.edu/resources/smhd.html and https://ir.cs.georgetown.edu/resources/ .
- **S7.** Kaggle citation URL verified by direct browser navigation: https://www.kaggle.com/datasets/moinul23/mental-health-social-media-derived-features (missing-page response, December 30, 2026; archive not retrieved).
