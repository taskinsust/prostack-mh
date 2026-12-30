# CP-04 — Synthetic-only implementation scaffold and contract tests

**Date:** 2026-12-30  
**Scope approval:** Owner explicitly approved CP-04.  
**Status:** Implementation and synthetic validation complete; awaiting owner review. No real-data training clearance. The project remains a research scaffold, not a trained classifier or clinical tool.

## 1. Implemented scope

| Deliverable | Implementation |
|---|---|
| Python scaffold and dependency/configuration management | `pyproject.toml` (Python >=3.10, no runtime dependencies for contract tests), `cp04-contract-config.json`, `src/prostack_mh/`, `tests/`, `README.md`, expanded `.gitignore` |
| Fail-closed mode | `config.py`: only `synthetic_contract`, unverified data rights, fixed label order/seeds/fold count/length/model IDs; rejects unknown config keys, real execution modes and attempts to mark data rights approved |
| Dataset validation/preparation | `data.py`, `fixtures.py`: bounded in-memory self-authored CSV fixtures, checksum, schema, label and key validation, binary filter, connected exact/near-duplicate quarantine and same-label retention with split precedence; no real file loader or downloader |
| Split and balance contracts | Seeded stratified synthetic folds, inner selection vs. fit vs. OOF separation, global key uniqueness and coverage checks, fit-only minority resampling |
| Text preprocessing/tokenizer contract | `preprocessing.py`: paired title/body, minimal sanitization, length validation, synthetic deterministic encode and longest-first truncation, field/mask/length checks; not real RoBERTa BPE |
| Model/stack interfaces | `stacking.py`: typed branch prediction port, stable softmax, label and branch order, four OOF probability/logit features, key/fold/label alignment and coverage validation, explicit hand-authored toy sigmoid LR test coefficients, fail if unavailable; no learned/fitted weights or model loader |
| Executable smoke contract | `__main__.py`: loads config, constructs fictional in-memory fixtures, validates folds/OOF and toy forward contracts, prints only synthetic counts/status; no research metrics |
| Automated tests | `tests/test_contracts.py`: 32 independent Python standard-library `unittest` tests |

The proposed CP-03 package tree is intentionally collapsed into a small flat package for this checkpoint (`data.py`, `preprocessing.py`, `stacking.py`, `config.py`, `fixtures.py`) rather than implementing unused training/evaluation/application directories. This is a scaffolding choice, not a change to the scientific experiment design. The configured model names are design identifiers, not downloaded or validated checkpoint revisions.

## 2. Executed evidence

Actual local environment: Windows; Python **3.13.5**. The paper uses Python 3.10 and historical ML package versions. No new runtime package or model was installed/downloaded in CP-04. Standard-library tests are compatible by design with Python 3.10+, but actual execution was only verified on Python 3.13.5; paper-aligned dependency locking, CUDA and compatibility verification remain pending. `unittest` is used instead of adding pytest at this milestone.

Commands from repository root (PowerShell):

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -v
python -m prostack_mh
python -m compileall -q src tests
```

| Verification | Observed outcome |
|---|---|
| Configuration tests | 4 passed |
| Data and deduplication tests | 11 passed |
| Fold/isolation/resampling tests | 5 passed |
| Preprocessing/encoding tests | 4 passed |
| Stacking/OOF/smoke tests | 8 passed |
| Total | **32 passed, 0 failures/errors** |
| `compileall` | Exit 0 |
| CLI smoke | `synthetic_contract_passed`; 17 unique toy training records, 4 OOF columns, 13 synthetic token IDs, 0 real training runs, research metric `null` |

Synthetic fixture counts: 8/9 training and 2/2 each validation/test by arbitrary binary labels, 25 rows total. Labels were assigned to invented non-personal fantasy-object text to exercise interface mechanics, not to create a simulated mental-health dataset. Fixed logits and coefficients are hand-authored test values. They do not constitute model predictions or evidence of model quality. Tests exercise count and hash mismatches, wrong schema/label, foreign/repeated IDs, transitive near duplicates including conflicting labels, held-out leakage, fold determinism, fit-only resampling, mask/length errors, probability and OOF mismatches and absence of trained models. No native dataset files, author-group information, training artifacts, or external services were read or exercised by these tests.

## 3. Limitations and explicit deferrals

- The fixture checksum validation proves consistency of synthetic bytes against their declared hash, not authorship or legal rights. The synthetic fixture marker/ID prefix and absence of real-data loader are programmatic scope guardrails, not a tamper-resistant security sandbox. Do not tamper with the marker to pass real text.
- The synthetic bounded exact pairwise deduplication join is a correctness reference, not a scalable real-data processor; CP-02's measured corpus results and pinned hashes remain authoritative. Source classes, lexical Jaccard threshold and quarantine precedence follow CP-02. Prepared real dataset counts have not been reprocessed or materialized here.
- The synthetic fold assignment uses the Python standard library and deterministic stratification; this is not the paper-aligned final `StratifiedKFold` implementation. CP-03 specifies the latter for the eventual benchmark. The fit-only resampling function expects the caller's validated fold-fit IDs; it is not a real training pipeline.
- The toy tokenizer uses hashes and paired markers solely for contract testing; the actual model-specific tokenizers, fast-token offsets, reproducibility and production bundle validation are not implemented. The toy coefficients implement a mathematical sigmoid interface but are never fitted, and there is no real trained model, Transformers/PyTorch integration, or fallback to fake model outputs.
- No actual evaluation metrics, calibration/uncertainty, SHAP, GoEmotions, learning curves, GPU tests, app/UI or deployment were implemented; CP-03 acceptance tests for these later components remain **not run**. No result compares against reported original-paper performance. No author-disjoint or clinical validity claim.
- The default repository package metadata and config declare only synthetic scope. Resolving real-data training permission requires documented authorization and owner approval, plus model/dependency compatibility and approved execution environment. No live Reddit access, model service or cloud transfer in this checkpoint.

## 4. Checkpoint status and next approval gate

| Checkpoint | Status |
|---|---|
| CP-01 research/feasibility | Approved (repo commit `9b7bebf`) |
| CP-02 data audit | Approved (audit `f9be8eb`, spec `b7412c9`); usage rights unresolved |
| CP-03 architecture and experiment design | Approved to proceed with CP-04; architecture `51003bf`, protocol `dce44db` |
| CP-04 synthetic scaffold and contract tests | Complete; review requested. Commit history is tracked in GitHub. |
| CP-05 proposed | Environment and dataset-use readiness review: confirm training rights and approved computing environment, pin dependency/model revision plan, verify compatibility. Design/readiness only unless separately authorized. |

**Stop here.** Do not fit or evaluate models using Dataset A, create a running clinical application, start CP-05, download pretrained weights, or spend money on compute without explicit subsequent approval and verified applicable data-use rights. Keep all project code, checkpoints and aggregate evidence inside the private GitHub repository; raw data and restricted artifacts stay outside it.
