# CP-03 — ProStack-MH reconstruction: system architecture

**Date:** 2026-12-30  
**Owner:** Taskin Khaleque  
**Approved scope:** Architecture and experiment design only.  
**Status:** Proposed design for review. No pipeline implementation, package installation, model download, fit, evaluation, website development or deployment in CP-03.

## 1. Design target and traceability

Reconstruct the research method described in Hossain et al., *ProStack-MH: An Explainable Stacked Transformer Approach to Anxiety-Depression Differentiation in Real-World Mental-Health Discussions*, IEEE Access (2026), DOI [10.1109/ACCESS.2026.3706548](https://doi.org/10.1109/ACCESS.2026.3706548). The target is prediction of **source forum category of an English-language post**, not a diagnosis, clinical screening score, user-level risk prediction, triage decision or treatment recommendation.

The final paper, Section III-D (PDF p. 8), states that the released-data experiments actually used derived numerical features, and that the raw text was not available. Algorithm 1 (PDF p. 13) presents the token-based workflow. The original release is unavailable. The owner approved Dataset A (Murarka et al., 2021), which provides title and body text. We therefore implement the token-based method from Algorithm 1 on an explicitly different benchmark, not the original feature-vector experiment or its reported metrics. CP-01 records the unresolved 768-versus-384 embedding description and adapter ambiguity. No undocumented numerical adapter, fabricated original features or forced published metric target is part of this design.

| Paper element | Planned reconstruction | Classification |
|---|---|---|
| Sec. III-D: derived features | Direct token-based title/body pair from Dataset A; no SBERT adapter | Material input deviation; approved alternative dataset |
| Algorithm 1: input cleaning / tokenization | Deterministic minimal cleaning, BPE via pinned tokenizers, max 320 tokens | Token path; preserve case/punctuation as documented adaptation |
| Sec. III-H, Figs. 4–7 | Independent RoBERTa-base and DistilRoBERTa-base, two-class heads | Retained method |
| Algorithm 1: five-fold OOF probabilities | Same deterministic folds for both encoders; inner checkpoint-selection data never includes OOF row | Retained method, leakage prevention clarified |
| Eq. 13, LR meta-layer | Fixed four-dimensional probability vector, balanced logistic regression | Retained method |
| Sec. III-I/Table 8 | Single branches, equal probability mean, raw-logit stack, probability stack | Retained ablations |
| Sec. IV-A/B | Classical and neural baselines, matched test set, explicit metrics | Retained comparison, different benchmark |
| Sec. IV-H, SHAP and GoEmotions | Whole-stack input attribution and separate emotion audit | Adapted to available text; checkpoint/model provenance explicit |
| User-wise split | Author IDs absent; CP-02 lexical duplicate checks and fixed post-level splits | Cannot recreate author-disjoint evaluation |

Primary references: user-provided final IEEE Access PDF, sections III-B–I, IV-A–H, Algorithm 1 and Tables 5–8; [Murarka et al. (2021)](https://aclanthology.org/2021.louhi-1.7/); [author dataset repository](https://github.com/amurark/mental-health-classification); approved [CP-02 dataset specification](CP-02-Dataset-Preparation.md) and [aggregate audit results](CP-02-Dataset-Audit-Results.json).

## 2. Logical architecture

```mermaid
flowchart TD
    A[Dataset A: local source CSVs] --> B[Integrity gates: hashes, schema, label map]
    B --> C[Binary filter and lexical quarantine]
    C --> D[Freeze train / validation / test manifests]
    D --> E[Train pool: seeded five-fold assignments]
    E --> F[RoBERTa fold trainers]
    E --> G[DistilRoBERTa fold trainers]
    F --> H[OOF logits and two-class probabilities]
    G --> H
    H --> I[Four-feature matrix and logistic regression]
    D --> J[Final RoBERTa and DistilRoBERTa refits]
    J --> K[Frozen model bundle]
    I --> K
    K --> L[Shared local inference service]
    D --> M[Held-out evaluation and baselines]
    L --> M
    L --> N[Whole-stack SHAP audit]
    D --> O[Separate GoEmotions audit]
    M --> P[Versioned aggregate results]
    N --> P
    O --> P
    L --> Q[Local research demonstration]
```

The test partition flows only to the **final evaluation** and predeclared post-hoc analysis; preparation and manifest construction may inspect records to check integrity and lexical overlap, but no learned preprocessing, model selection, sampling, checkpoint selection or meta-training uses test records. No GoEmotions output, SHAP attribution, record ID, source class label, subreddit metadata or evaluation score enters either base classifier or the stack at inference. The stack is not a jointly trained third transformer.

### Layer responsibilities

| Layer | Responsibility | Boundary / failure behavior |
|---|---|---|
| Source adapter | Read the three original `both_*.csv` files and compare SHA-256 with audit | Fail on version mismatch; require re-audit for another release |
| Dataset preparation | Validate schema and original labels; filter target classes; apply CP-02 quarantine; preserve source splits | Fail on unexpected counts, overlap, empty sanitized input or unsupported label; no silent drops or fill |
| Experiment manifests | Immutable data version, fold assignments per seed, config hash, status; private row-level provenance | Public/repo artifact is aggregate only; source IDs stay local |
| Text preprocessor | Normalize input deterministically, sanitize links/handles, apply pinned model tokenizer and paired input encoding | Identical code path for training/inference; fail or report bounded truncation explicitly |
| Base-model trainer | Separate encoder/tokenizer and initialized binary head; fold fit, checkpoint selection, OOF prediction and final fit | Each fold model uses only its permitted training/inner evaluation rows; never train on OOF fold or outer test |
| Stack trainer | Validate OOF coverage, label order and probabilities; fit logistic regression (and raw-logit control) | Reject missing/duplicated OOF predictions; no outer validation/test rows in meta fit |
| Artifact registrar | Persist model and tokenizer revisions, preprocessing/config, LR coefficient order, seed, run manifest, checksums | Never load a bundle whose hashes, schema or label order differ; no automatic dummy fallback |
| Shared predictor | Run both final encoders in evaluation mode and the LR head; exposes component probabilities and fused prediction | Missing or unapproved bundle yields unavailable, not fabricated scores |
| Evaluator | Scored same frozen split, baselines/ablations, confidence intervals/curves and error counts | Do not fit to held-out results; refuse partial or misaligned prediction sets |
| Explainability audit | Estimate attribution to actual stacked probability; independently compute emotion-label statistics | No diagnosis inference; no change to model scores or training |
| Local prototype | Display research input, branch and combined output, limitations and aggregate report | Offline/local research-only, synthetic examples by default, no data persistence or remote API |

## 3. Data contracts and planned model components

### 3.1 Model input

`PostInput` is a logical pair of strings: `title`, `body`. The preparation layer can use source `ID`, `class_name`, `class_id`, and split solely for label/integrity/fold purposes in restricted local manifests. The label mapping is fixed as `0 = anxiety, 1 = depression` (source IDs 1 and 3 respectively). Source descriptions, identifiers, demographics, URLs and metadata are never concatenated as predictive features.

Proposed preprocessor v1: Unicode NFKC; decode HTML entities; strip markup; normalize whitespace; replace identifiable URL/email/handle patterns with generic markers; retain meaningful punctuation, case, emoji and negation. The published pseudocode lowercases and removes noise; preserving case and affective punctuation is a deliberate raw-text adaptation given the encoders' case sensitivity (record in run manifest). No unstated stopword removal, stemming, spell correction, sentiment features or clinical lexicon injection. Do not infer identities from strings; sanitization cannot establish anonymity. Keep the two fields separately, preserving a genuine model-specific pair separator. Each fast tokenizer encodes `(title, body)` with `truncation=longest_first`, `max_length=320` including special tokens; dynamic pad within batch. Record aggregate truncation rates per class/split and include a truncation flag in local prediction output. Reject empty title and body after cleaning; individually empty fields in synthetic/interactive input can be represented, but training data that violates the pinned release audit fails the dataset gate pending review.

### 3.2 Branches and shape invariants

| Branch | Proposed pretrained repository | Model interface |
|---|---|---|
| A: RoBERTa-base | [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) (~125M parameters, 12 layers) | Pinned fast tokenizer + `AutoModelForSequenceClassification` with two logits |
| B: DistilRoBERTa-base | [distilbert/distilroberta-base](https://huggingface.co/distilbert/distilroberta-base) (~82M parameters, 6 layers) | Independent pinned tokenizer + two-logit sequence-classification model |

For each branch: `input_ids` and `attention_mask` of shape `[B,L]`, `L<=320`; any architecture-specific tokenizer fields may be passed only if supported by that checkpoint. Task head classifier dropout 0.2; keep base encoder's other pretrained dropout settings unless agreed otherwise. Initialize fresh task head and fine-tune all parameters (no freezing or LoRA in the primary benchmark). In training, use paper-aligned cross entropy with label smoothing 0.05; at evaluation use `model.eval()` and no gradients. Both heads output class order `[anxiety,depression]`; convert logits to finite FP32 softmax probability vectors `p_r` and `p_d` of shape `[B,2]`. The code must explicitly validate label order against metadata; no reliance on alphabetical order. Model repository identifiers are verified; immutable revisions, artifact licenses, dependency compatibility and actual tokenizer equivalence must be pinned and verified during approved setup. No pretrained weights have been fetched here.

### 3.3 Meta learner

For each original unique training row, exactly one OOF prediction from each branch is paired by the private record key. Fixed feature vector:

```
s = [p_roberta_anxiety, p_roberta_depression,
     p_distilroberta_anxiety, p_distilroberta_depression]
```

`LogisticRegression(solver='lbfgs', class_weight='balanced', C=1.0, max_iter=2000, penalty='l2', fit_intercept=True)`. For depression-positive binary LR, compute `q = sigmoid(b + w dot s)` and output `[1-q,q]` in that order. A tie is assigned to class 0 (first argmax). Reject non-finite values and probability row sums differing from 1 beyond `1e-6`. No hard-coded coefficients; fitted weights derive solely from OOF training data. The two probability columns per branch are collinear by construction; L2 regularization stabilizes fitting, but individual coefficient magnitudes are not causal feature importance or meaningful univariate reliability rankings. Save coefficients/intercept as validated JSON alongside the fit metadata to avoid loading untrusted pickles in the prototype. The logit-stacking ablation uses a separate LR trained on aligned OOF raw logits `[z_r0,z_r1,z_d0,z_d1]` without post-hoc test tuning. The identity probability-mean ablation is `(p_r+p_d)/2` with no learned fit.

## 4. Execution modes and boundaries

| Mode | Inputs | Outputs | Permission gate |
|---|---|---|---|
| `synthetic_contract` (future CP-04) | Independently written fictitious posts, deterministic toy tensors, dummy fixtures clearly labeled | Unit/contract test pass/fail only; toy results cannot be represented as research | Owner implementation approval; no real corpus/weights |
| `benchmark_train` | Pinned, rights-cleared Dataset A local files; pinned model and package revisions | Restricted local trained artifacts, private OOF rows, safe aggregate summary | Explicit dataset usage clearance, environment approval, and separate training approval |
| `benchmark_evaluate` | Frozen bundle and matched validation/test partitions | Aggregate numbers, confusion matrices, curves, uncertainty; restricted private row results | Training complete; no tuning after test opening |
| `explain_audit` | Same frozen bundle and preselected authorized records or clearly synthetic demonstration inputs | Restricted local token attributions and aggregate emotion profiles | Data/model permissions, separate explanation-design acceptance |
| `research_demo` | Synthetic example text by default; optionally authorized in-memory research text | Exact deployed bundle probabilities, raw sample never logged; explanations if available | Model readiness and rights gate; local-only; no clinical use |

No external hosting, automatic outreach to dataset owners, collection of live Reddit data, user account management, patient records, monitoring, or diagnostic prediction is included. A runtime `DATA_RIGHTS_STATUS=unverified` must prohibit real-data fitting/evaluation/explanation; in synthetic-test mode real data directories must not be accepted at all. Configuration may not be flipped just to bypass the rights review. Do not transmit corpus data to third-party model APIs, hosted notebooks or unapproved GPU providers. A prototype without trained models may demonstrate component wiring using a conspicuous `synthetic_contract` fixture, but must not show real-performance claims or imply model readiness. Separate test fixture namespace and model artifact manifests prevent accidental substitution.

## 5. Explainability design — audit only

### 5.1 Local whole-stack SHAP

Explain the actual stacked depression probability, not either isolated branch's output. For a sanitized raw title/body pair, obtain fast-tokenizer offsets from each branch's **same truncated token sequence** used for prediction. Build shared contiguous source-span groups (field-aware; merge overlapping offsets from both tokenizers, exclude specials/padding; require valid offset mappings; document truncation separately per branch). If mappings cannot be reliably reconciled, mark explanation unavailable rather than attach scores to incorrect tokens. For each group, use one binary inclusion variable. A perturbed sample replaces that group's content token IDs with the model-specific mask token ID in each branch, preserving fixed positions, attention masks, special tokens and padding. The function `g(m)` is the frozen normal stack scoring procedure on the masked paired inputs, with all-zero background (all visible content masked); `g(1)` must agree with the real unperturbed prediction. Use a model-agnostic [SHAP PermutationExplainer](https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html) over the inclusion variables and one all-zero background, exactly eight seed-fixed forward/reverse permutations when resource-tested (budget `8*(2*n+1)` evaluations for `n` groups; record actual evaluation count/seed); dynamic masked batches and a hard budget/time guard. If budget fails, warn/unavailable; do not invent attribution. Report probability-point contributions, base value `g(0)`, and additivity residual `g(1) - [g(0)+sum(phi)]`, with tolerance `1e-3`. Positive contributions favor category depression relative to this masked reference; negative favor anxiety. Masked sequences may be out of distribution; SHAP approximates attribution under this masking choice, not clinical rationale or causal effects. No tail tokens beyond the tokenizer truncation window receive scores; display their unscored status. Never treat branch agreement or probabilities as calibrated diagnosis confidence.

### 5.2 Global explanations

For research only after authorized evaluation, predeclare a fixed seed-42 class-stratified sample of up to 20 test posts per class, selected by pseudorandom index before looking at results, and report sample size, failures, mean absolute attribution by span/field, class-level summaries and sign distribution. Compare the same sample across models only if later approved. Do not expose rare tokens, verbatim posts or identifying phrases from real data; repository outputs are aggregate and non-identifying. Example token visualizations displayed to users must be from independently authored synthetic text, not excerpts from the dataset. Local real-text audit stays in approved restricted environment. Do not select examples because they agree with expectations.

### 5.3 Separate GoEmotions analysis

Paper identifies GoEmotions but does not pin its classifier checkpoint. Proposed independent candidate: [SamLowe/roberta-base-go_emotions](https://huggingface.co/SamLowe/roberta-base-go_emotions), whose model card describes 28 multi-label outputs and lists MIT. Confirm model/underlying data rights and revision separately, and note potential pretraining/benchmark source overlap. Feed sanitized paired fields through a documented separate serialization (title, blank line, body), max 320 tokens including specials, no hidden label or ID; use model's sigmoid multi-label outputs in `id2label` order. For authorized benchmark records, group primarily by the frozen stack's predicted forum category (matching paper Sec. IV-H); separately report true-label groups as an independent descriptive control, not mix the two. Report denominators, means for each of the 28 labels and the fraction above predeclared 0.5 threshold; frequencies need not sum to 1. Summaries are uncertain model-generated affective labels, not psychological assessment or proof of category validity. Do not tune the stack, change its prediction, or use GoEmotions output as an input. Keep source corpus rights gate in force for the audit.

## 6. Research prototype contract (design, not built)

Prefer a Python-first local research demonstrator (Streamlit, if approved for implementation) over separate hosted React/API infrastructure: one compute process loads the two branches and LR, simpler reproducibility, no external data transfer. Training CLI and predictor remain framework-independent. UI should show (1) explicit synthetic/example or authorized-research mode, (2) post-category scores for branch A, B, and LR, (3) disagreement and truncation indicators, (4) whole-stack attribution view when available, (5) links to the actual aggregate run/benchmark and limitations. A local sample such as a fictional sentence used to test routing is not evidence of clinical utility. Do not accept real patient notes, advise healthcare decisions, or retain user text. If bundle is unavailable, show no prediction; do not silently substitute synthetic scores. UI input validation: title up to 1,000 characters, body up to 20,000, at least one nonempty field, English research scope, explicit truncation disclosure; limits are engineering choices, not paper settings. No network endpoint or multi-user deployment in current scope.

Proposed internal Python contracts (names/shapes, not executable code):

- `prepare_dataset(source_paths, expected_manifest) -> PreparedDataset`: local split records + private manifest; aggregate audit output only for repo.
- `fit_base(branch_spec, fit_rows, selection_rows, seed, config) -> BaseArtifact`: model/tokenizer, best epoch, checkpoint history and hashes.
- `predict_base(artifact, text_pairs) -> {logits[B,2], probs[B,2], truncation_flags[B]}`.
- `generate_oof(train_rows, fold_manifest, branch_specs, config) -> OOFArtifact`: private one-to-one row join, training labels and data lineage; no text in OOF file.
- `fit_meta(oof_artifact, config) -> MetaArtifact`; `predict(bundle, text_pair) -> Prediction`:
  - `category` (`anxiety` or `depression`), `class_order`, `roberta_probs`, `distilroberta_probs`, `stacked_probs`, `branch_disagreement`, per-branch truncation, `run_id`, `benchmark_name`, `mode` and `limitations`.
- `evaluate(bundle_or_baseline, frozen_split, run_manifest) -> AggregateEvaluation`: schema version, fixed metric definitions, support, curve coordinates and uncertainty; no raw text or record keys.
- `explain(bundle, text_pair, config) -> Explanation` and `emotion_audit(artifact, approved_split) -> AggregateEmotionAudit`: optional, never part of prediction output requirement.

Research bundle manifest contains `schema_version`, `source_file_sha256`, `preprocessing_version`, `split_manifest_hash`, `code_commit`, `experiment_config_hash`, `seed`, `model_repo_and_revision`, `tokenizer_hash`, `label_order`, `max_length`, `selected_epochs`, `lr_coefficients_and_intercept`, `checkpoint_hashes`, `dependencies_lock_hash`, device and approved data/model-rights record. Private local fold manifests, weights and per-record outputs are not repository deliverables unless a separate rights/privacy review expressly permits them. Re-usable aggregate outputs include dimensions, counts, metrics, curve points and version identifiers. No passwords/access tokens in manifests. An unverified artifact fails closed.

## 7. Dependencies, structure, and security

The paper reports Python 3.10, Transformers 4.40, PyTorch 2.2, scikit-learn 1.4. Planned compatibility target (not installed or lock-tested): Python 3.10.x, PyTorch 2.2.x with matching CUDA build, transformers 4.40.x, scikit-learn 1.4.x, NumPy 1.26.x, pandas 2.2.x, SciPy 1.12.x, accelerate 0.29.x, tokenizers 0.19.x, safetensors 0.4.x, SHAP 0.45.x, pytest 8.x; optional Streamlit/Plotly versions to be selected in CP-04 with compatibility review. Use official packages and model cards, stable pinned patches and permitted artifacts; build lockfiles with checksums, vulnerability scan and `pip check` in an isolated environment before loading weights. These historical version families aid alignment with the paper, not a claim that unsupported or vulnerable releases are suitable today; any required security or compatibility change must be recorded and approved. `trust_remote_code=False`, prefer `safetensors`, validate file metadata; no executing arbitrary model repository code. Do not install dependencies or alter environment for this design checkpoint. CPU can run synthetic tests; real full fine-tuning is expected to need approved GPU compute. Do not purchase, rent or deploy without approval.

Proposed future repository layout (no files/directories implemented here beyond design docs; CP-01/02 history remains unchanged):

```
README.md                     # project scope, reproduction caveats
CP-01-*.md                    # existing research records
CP-02-*.md/json/py            # existing evidence and audit
CP-03-*.md                    # this design and experiment protocol
configs/                      # versioned run settings, no secrets
src/prostack_mh/
  data/                       # read/validate/clean/split contract
  models/                     # branch, stack and artifact contracts
  training/                   # fold, final and baseline execution
  evaluation/                 # metric and comparison reports
  explainability/             # SHAP and separate emotion audit
  inference/                  # framework-independent predictor
tests/                        # independently authored synthetic fixtures
app/                          # local research demonstration only
reports/                      # safe aggregate run manifests and plots
```

The raw CSVs and restricted outputs stay outside GitHub, e.g. an explicitly owner-approved local research directory. GitHub keeps code, designs, dependency locks, synthetic fixtures, aggregate results, and checkpoint history. Extend the existing `.gitignore` during implementation to cover all model caches, weights, private manifests/record-level outputs, temporary data, environment files and logs; `.gitignore` is not access control. Verify `git status` and staged content before each commit. Secrets use local environment configuration and are excluded from logs or commits. No personal or clinical text in GitHub issues, reports, traces, tests, screenshots or examples.

## 8. CP-03 boundary and acceptance

Companion file [CP-03-Experiment-Protocol.md](CP-03-Experiment-Protocol.md) specifies exact folds, balancing, metrics, baselines, ablations, run matrix and test gates. CP-03 provides a complete proposed architecture and experiment design, not implemented or executed software. The owner has approved CP-01 and CP-02 and authorized this design checkpoint; owner review/acceptance of CP-03 and subsequent CP-04 scope are still required. Actual data-training permission is unresolved. Do not run the prototype training pipeline, alter prior checkpoints, upload raw data or start CP-04 without approval.
