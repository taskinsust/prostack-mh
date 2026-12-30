# CP-05 — Environment, model and dataset readiness checkpoint

**Date:** 2026-12-30  
**Owner approval:** Start CP-05.  
**Status:** Readiness review complete; **NO-GO for CP-06 real-data training.** Dataset authorization, supported execution environment, and resource approval remain outstanding. No real-data access, processing, model download, fitting, test evaluation, installation, cloud transfer or expenditure was performed.

## 1. Deliverables and acceptance

| Approved CP-05 task | Outcome |
|---|---|
| Review Dataset A use permission | Completed research; unresolved applicable training rights. See [dataset-use readiness](CP-05-Dataset-Use-Readiness.md). |
| Examine available compute/runtime | Completed local read-only probe; CPU-only PyTorch, no demonstrated CUDA device, Python 3.13.5. Not a validated training environment. |
| Paper-aligned dependency plan | Historical direct-version candidates recorded; separate supported-runtime candidate proposed. Not a resolved environment lock or installation. |
| Pretrained models and immutable revisions | Exact revisions recorded for both core branches and E5/E6, plus GoEmotions candidate. Gated MentalBERT revision pending; DeBERTa safe weight artifact unavailable on pinned inventory. |
| Document compatibility/next gate | Import and pip consistency checks passed for installed packages only; full GPU, model/tokenizer and package resolution tests deferred. |

The machine-readable [CP-05 environment and model manifest](CP-05-Environment-and-Model-Manifest.json) records observed versions, all candidate-only settings, official upstream sources, full revisions, reported weight hashes and blockers. It is intentionally separate from the fail-closed CP-04 execution config and cannot authorize training. No change to the preregistered CP-03 experiment design, model choices, labels, splits, seeds, hyperparameters or metrics has been made.

## 2. Observed environment

| Item | Actual result |
|---|---|
| Platform | Windows 11 x86-64 |
| Python | 3.13.5; `py -0p` reported no registered Pythons, and no separate 3.10 installation was demonstrated |
| Logical processors | 22 |
| Physical RAM | 33,832,394,752 bytes (~31.5 GiB), ~5.6 GiB available at probe |
| Workspace disk free | 506,339,532,800 bytes (~471.6 GiB) at probe |
| PyTorch | 2.7.1+cpu |
| CUDA | No CUDA in installed torch; CUDA available false; device count 0; nvidia-smi absent from PATH |
| Core scientific stack | Transformers 4.53.1, sklearn 1.7.0, NumPy 2.3.1, SciPy 1.16.0, pandas 2.3.1, tokenizers 0.21.2, safetensors 0.5.3 |
| Missing packages | Accelerate, SHAP, pytest, Streamlit and Plotly not installed |
| Read-only compatibility checks | Imports for torch, Transformer auto classes and Trainer/TrainingArguments, sklearn splitter/metrics/LR, SciPy, pandas and safetensors succeeded. `python -m pip check`: no broken requirements found. |

This demonstrates only that specified APIs import in an existing CPU environment. It does not demonstrate Trainer instantiation, pretrained artifact loading, GPU support, throughput, reproducibility of another environment, or any dataset performance. OS CIM hardware queries were denied; physical GPU presence is unconfirmed, not a claim that the machine contains no GPU. No other project artifacts or data were loaded.

Representative read-only commands for reproduction of this probe:

```powershell
python --version
py -0p
python -c "import sys, platform, os; print(sys.version, platform.platform(), os.cpu_count())"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments; from sklearn.model_selection import StratifiedKFold; from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,average_precision_score; from sklearn.linear_model import LogisticRegression; import scipy,pandas; from safetensors.torch import load_file"
python -m pip check
```

Installed distribution versions were queried with `importlib.metadata.version`; free space with `shutil.disk_usage`; RAM with Windows GlobalMemoryStatusEx. Outputs are summarized in the manifest without host usernames or paths. No training or even toy classification metric was run to imply benchmark performance.

## 3. Dependency decision

The paper-aligned target is Python 3.10, PyTorch 2.2, Transformers 4.40 and scikit-learn 1.4. The manifest provides exact historical patch-version candidates (including torch 2.2.2, transformers 4.40.2, sklearn 1.4.2 and numpy 1.26.4); patch choices do not claim to reproduce unknown author versions. Official release metadata confirms those core packages exist; the [PyTorch historical installation matrix](https://pytorch.org/get-started/previous-versions/) lists CPU, CUDA 11.8 and 12.1 builds for 2.2.2. Full transitive resolution, wheel checksums and actual runtime tests were not performed. **Do not install these historical candidates as an approved runtime.**

Important compatibility/security constraints:

- The [Python release status](https://devguide.python.org/versions/) lists 3.10 end of life on 2026-10-01. The historical platform is no longer supported.
- PyTorch's [2025 advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6) identifies a checkpoint-loading issue fixed in 2.6.0; [2026 advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p) describes a separate issue addressed at 2.10.0. The historical release and installed CPU torch are affected by at least one of these issues. A version addressing these named advisories is not automatically secure against others.
- Therefore propose an isolated, supported Python 3.12.x training environment, vetted patched PyTorch (2.10.0 or newer as a starting candidate), Transformers 4.57.6 candidate, Accelerate 1.12.0 candidate, sklearn 1.7.2 candidate and compatible dependencies recorded in the manifest. The supported runtime choice is a **proposed, owner-approved-only deviation** from paper software versions; never silently replace model or training hyperparameter settings. Direct pinned candidates were checked for release existence; final compatibility and security not guaranteed.
- Before training, confirm exact host OS, GPU and driver; select official matching CUDA wheel; resolve exact Python patch and all transitive dependencies in an isolated environment with hashes, archive the lock in GitHub, review current security advisories and licenses, check installed dependencies, run synthetic import, tokenizer/shape and deterministic metric checks. No pickle or untrusted remote code; model weights verified by checksum and immutable commit, then only safe local files loaded. If a model cannot be safely obtained, mark that registered condition unavailable with reason (not a replacement or invented metric).
- No modification to global Python or package installation in CP-05. No pip package lock generated for a nonexistent approved target; the manifest is a plan, not a lockfile.

## 4. Model revisions

| Model | Exact revision status | Card license and availability |
|---|---|---|
| RoBERTa-base (A, E4) | `e2da8e2f811d1448a5b465c236feacd80ffbac7b` | MIT; safetensors pointer checked at pinned revision |
| DistilRoBERTa-base (B, E8) | `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b` | Apache-2.0; public safetensors pointer; verify file at exact revision before download |
| DeBERTa-base (E5) | `0d1b43ccf21b5acd9f4e5f7b077fa698f05cf195` | MIT; pinned publisher inventory has no safetensors; blocked until safe authorized artifact verified |
| DistilBERT-base (E6) | `12040accade4e8a0f71eabdb258fecc2e7e948be` | Apache-2.0; safetensors pointer checked at pinned revision |
| MentalBERT-base (E7) | Not accessible for full pinning | CC BY-NC 4.0; gated access conditions and provenance/safe artifact pending; no account request/acceptance |
| GoEmotions audit candidate | `d75048347613a25d77de8cf6412eaae9fa7b26be` | MIT card; safetensors pointer; exact-file hash and underlying-data use review pending, 28 multilabel scores, not a classifier input |

All revisions are public metadata from model publisher repositories, not actual weights. The manifest supplies provenance links and published hashes where available; none of those hashes was calculated locally because nothing was downloaded. RoBERTa and DistilRoBERTa parameters total roughly 207.46 million upstream and their two reported weight files total about 830 MB decimal before heads, optimizer state, activations or checkpoints. These are pretraining artifacts, not trained research classifiers. The use of a separate model's weights does not grant rights to Dataset A. Model card licenses are publisher claims, not verification of pretraining-data rights; MentalBERT and GoEmotions Reddit-related pretraining/training overlap warrants separate disclosure.

## 5. Compute decision

CP-03 prescribes 3 seeds, 5 OOF folds, final independent fits and baseline models: 36 primary branch fits (30 fold + 6 final), 9 other transformer fits, 3 BiLSTM fits, classical baselines, and downstream explanation audits. Effective batch 16 (8 per device, accumulation 2), max length 320, up to 30 epochs, FP16 on supported GPU; no change approved here. The CP-03 arithmetic analogy of 30–45 GPU-hours for 45 transformer fits uses the paper's per-fit A100 estimate, **not measured on this corpus or target GPU**. Actual implementation speed, memory and time are unknown.

Recommend access to one trusted local or institution-approved private NVIDIA GPU, preferably at least 24 GB VRAM (16 GB may be feasible but must first be calibrated), at least 32 GB RAM and an initial 100 GB restricted working volume, with checkpoint retention estimated before runs. No guarantee that these resources suffice. A clinician/public-facing deployment or hosted data transfer is not part of this scope. Do not select cloud GPU, upload sensitive data, or incur cost without separate approval, applicable rights and privacy review. An approved small synthetic memory/throughput check precedes any real training; record measured peak memory and steps/sec, then extrapolate full runtime for owner budget review. If only CPU is available and data rights are resolved, E1/E2 classical baselines can be the first actual benchmark validation runs on a separately approved isolated CPU environment; do not relabel a CPU/FP32 or abbreviated transformer run as the registered full FP16 experiment.

## 6. When measured performance will appear

The already-approved CP-03 experiment design stays authoritative. Keep the 496-post test set untouched until all methods/seeds/checkpoints are frozen; no premature test evaluation. Once the gate is cleared and CP-06 individually approved, the first actual validation metrics can come from E1 (TF-IDF + logistic regression) and E2 (TF-IDF + LinearSVC), then the two primary transformer models and remaining available baselines following CP-03. Report accuracy, per-class and macro precision/recall/F1, ROC-AUC and average precision from valid scores, confusion matrix, plus duration and environment evidence. Include class supports and name the split. LinearSVC uses margins for ranking metrics, not fictional probabilities. CP-07 will assemble the LR stack from held-out OOF features, report its validation metrics and comparison to frozen branch models; CP-08 holds the final untouched test evaluation, uncertainty, and descriptive paper comparison. Do not show development metrics as final generalization evidence.

| Checkpoint | Metric split and deliverable | Status |
|---|---|---|
| CP-05 | Environment readiness, source review | No performance measurements; null |
| CP-06 | First measured validation/base model performance and runtime; complete required per-fold/final branch fits and availability | Blocked until permissions, environment and separate owner approval |
| CP-07 | Stacking OOF alignment/fitting and actual validation comparison | Not started |
| CP-08 | Frozen 496-post test evaluation, registered metrics, confidence intervals, confusion matrices and charts; paper results labeled different dataset | Not started |

For every run, version code/config/environment hashes, model revisions, dataset version, seed, method, split, denominator, elapsed time, memory and failure states. Keep only safe aggregate metrics/logs and charts in GitHub. No raw text, individual predictions, training checkpoints or PII in repository. No synthetic score in benchmark table.

## 7. Decision and owner review

**CP-05 review completed, execution clearance blocked.** Conditions required to proceed:
1. Document verified permission for the intended exact Dataset A use, including restrictions and any ethics/IRB review; owner approval not a substitute for rights.
2. Owner selects approved computing environment. Propose local CPU baseline route for earliest validation metrics once data rights and isolated supported runtime are cleared; select an approved private GPU for transformer fits. No unapproved cloud transfer or spending.
3. Approve supported-runtime deviation and validate lock/wheel/artifact hashes, licenses, device/batch/memory and synthetic smoke checks; all model availability issues disclosed. The optional blocked baselines remain in the register with unavailable status until resolved.
4. Separately approve CP-06 real-data preparation validation, first training and baseline evaluation. No test access or metric-driven design change.

No data rights flag has been elevated and no CP-06 code or training work was commenced. Stop at this checkpoint and seek the owner's instructions on the remaining prerequisites. Performance metrics are still **not measured** on Dataset A; do not imply a successful paper reproduction.

