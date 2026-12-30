# prostack-mh-reproduction

Independent reconstruction of ProStack-MH with a separate documented research benchmark, experiment tracking, and reproducible checkpoints.

## Current checkpoint: CP-06 (partial — first measured CPU validation)

The two registered classical baselines E1 (TF-IDF + Logistic Regression) and E2 (TF-IDF + LinearSVC) have been evaluated on the **actual alternative Dataset A validation split**, 496 posts, following the owner's local noncommercial student-research instruction and the authors' research invitation. The absence of a verified explicit dataset license and underlying third-party rights remains a limitation. No test records were scored. See the [actual validation checkpoint](CP-06-Dataset-A-CPU-Validation-Checkpoint.md) and [aggregate results](CP-06-Dataset-A-CPU-Validation-Results.json). No transformer trained, no ensemble evaluated, and no final test or paper-equivalent performance claimed. The CPU run outputs aggregate metrics only. No raw data or learned weights are committed.

### Historical CP-04 synthetic-only contract

This is a research engineering scaffold, not a trained classifier or a medical application. The source paper's original dataset cannot be recovered at present; alternative Dataset A has been audited, but model-training permission remains unverified. No real corpus, model weights, per-record predictions, diagnosis or research accuracy is included in CP-04. The CLI runs only independently authored in-memory synthetic fixtures, toy tokenizer output and hand-authored numeric coefficients. It reports contract-check status, not benchmark performance.

### Run locally without installing ML dependencies

From the repository root, on Python 3.10 or later (tested with Python 3.13.5):

PowerShell:

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -p test_contracts.py -v
python -m prostack_mh --config cp04-contract-config.json
```

macOS/Linux:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_contracts.py -v
PYTHONPATH=src python -m prostack_mh --config cp04-contract-config.json
```

The smoke command prints `synthetic_contract_passed`, `oof_columns: 4`, `research_metric: null`, and `real_training_runs: 0`. It has no real-data path or model-weights loader. Model repositories in config are identifiers from CP-03, not installed artifacts. PyTorch/Transformers/scikit-learn and other paper-aligned dependency versions, immutable model revisions, licenses, GPU configuration and lockfiles are pending approved setup. No dependency downloads are necessary for this contract-test checkpoint.

## Checkpoint documents

- [CP-01 feasibility](CP-01-ProStack-MH-Reproduction-Feasibility.md) and [dataset source audit](CP-01-Addendum-Dataset-Source-Audit.md)
- [CP-02 dataset preparation](CP-02-Dataset-Preparation.md) and [aggregate audit](CP-02-Dataset-Audit-Results.json)
- [CP-03 architecture](CP-03-System-Architecture.md) and [experiment protocol](CP-03-Experiment-Protocol.md)
- [CP-04 implementation checkpoint](CP-04-Implementation-Checkpoint.md)
- [CP-05 data-use readiness](CP-05-Dataset-Use-Readiness.md), [environment and model manifest](CP-05-Environment-and-Model-Manifest.json), and [readiness checkpoint](CP-05-Readiness-Checkpoint.md)
- [CP-06 synthetic baseline checkpoint](CP-06-Synthetic-Baseline-Checkpoint.md) and [toy diagnostics](CP-06-Synthetic-Baseline-Evidence.json)
- [CP-06 actual Dataset A CPU validation checkpoint](CP-06-Dataset-A-CPU-Validation-Checkpoint.md) and [aggregate results](CP-06-Dataset-A-CPU-Validation-Results.json)

GitHub stores code, synthetic fixtures, documentation, and safe aggregate evidence. Never commit real raw posts, personal identifiers, row-level data, or model weights until applicable rights and privacy conditions are verified. `.gitignore` is a precaution, not access control. Do not use the project for diagnosis or clinical decisions.
