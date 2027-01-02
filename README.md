# ProStack-MH: extension to a new dataset, with a prototype

This project extends our published work on **ProStack-MH** (Hossain, Khaleque et al., IEEE Access 2026), a method that combines two language models to tell whether an English post came from an **anxiety** or a **depression** forum. It predicts the forum category. It does not diagnose anyone.

It has two parts:

1. **A new dataset.** The paper's approach is applied to a different public dataset, with the rules fixed in advance and one final test.
2. **A prototype.** A web page compares questionnaire answers with a person's own words, using invented cases.

It is led by Taskin Khaleque, a co-author of the paper, so it is an extension and not an independent replication. The data is different, so the scores can't be compared directly with the paper's.

> **Result:** the method works on the new data, but combining the two models did not beat RoBERTa alone. The difference on the final test was **-0.07 points of macro F1** (95% interval -0.94 to +0.74).

**Not for clinical use.** Do not use this code or these results for diagnosis, screening, triage or treatment decisions.

## Use this repository

- **Try the prototype, Mental Health Score Check:** [open the live page](https://taskinsust.github.io/prostack-mh/). Its cases are invented and no clinician has reviewed them.
- **Run the prototype yourself:** it needs only Python. See the [prototype guide](prototype/README.md).
- **Repeat the experiments:** you need your own copy of the dataset and a GPU. See [Running it](#running-it).
- **Reuse the code:** it is under the [Apache 2.0 license](LICENSE). The [notice](NOTICE) lists what that doesn't cover, and [CITATION.cff](CITATION.cff) says how to cite it.
- **Report a problem or suggest a change:** open an issue. Please don't post anything about a real patient.

## Final test results

496 unseen posts, 248 per class. Mean ± standard deviation over three training seeds, in percent. Full details are in the [CP-08 checkpoint](CP-08-Final-Test-Checkpoint.md).

| Model | Macro F1 | ROC-AUC |
|---|---:|---:|
| Stack on raw scores | 93.08 ± 0.65 | 96.48 ± 0.94 |
| Simple average of both models | 92.88 ± 0.31 | 96.51 ± 1.19 |
| **RoBERTa alone** | **92.81 ± 0.42** | 96.08 ± 0.32 |
| **ProStack-MH (stack on probabilities)** | **92.74 ± 0.81** | 96.55 ± 1.11 |
| DistilRoBERTa alone | 91.87 ± 0.31 | 94.11 ± 2.79 |
| TF-IDF + logistic regression | 89.44 ± 0.12 | 96.50 ± 0.01 |
| DistilBERT | 89.38 ± 0.12 | 95.47 ± 1.66 |
| TF-IDF + linear SVM | 88.91 ± 0.00 | 96.27 ± 0.01 |
| BiLSTM | 85.53 ± 0.47 | 92.34 ± 0.69 |

**What we learned**

- **Stacking added little.** The two models mostly make the same mistakes: they disagreed on 26–33 of the 496 test posts and were both wrong on 22–24.
- **Obvious words matter a lot.** Hiding "anxiety", "depressed" and similar words lowered ProStack-MH from 92.7% to 84.5% macro F1.
- **Combining made the probabilities more reliable** than RoBERTa's, but simple averaging did about as well as the trained stack.
- **Simple models rank posts well.** TF-IDF + logistic regression came close to ProStack-MH on ROC-AUC, although it made more classification errors.

The paper reports 93.4% accuracy on its own data. That number and the ones above come from different datasets and cannot be compared directly.

## How the method works

```mermaid
flowchart LR
    P[Post: title and body] --> A[RoBERTa]
    P --> B[DistilRoBERTa]
    A --> F[Four probabilities]
    B --> F
    F --> L[Logistic regression]
    L --> O[Anxiety or depression forum]
```

The logistic regression learns only from **out-of-fold** predictions: each training post is scored by models that never saw it. This stops the combiner from learning from leaked answers.

## The journey

| Checkpoint | What happened | Outcome |
|---|---|---|
| [CP-01](CP-01-ProStack-MH-Reproduction-Feasibility.md), [source audit](CP-01-Addendum-Dataset-Source-Audit.md) | Set the purpose, studied the paper and looked for data | The paper's Kaggle page was gone, so the approach was taken to a different dataset. Several gaps in the paper's description were recorded |
| [CP-02](CP-02-Dataset-Preparation.md) | Chose and audited a replacement, "Dataset A" | Checked labels, duplicates and leakage. Set a rule to remove six conflicting training posts, leaving 5,858 |
| CP-03 [architecture](CP-03-System-Architecture.md), [protocol](CP-03-Experiment-Protocol.md) | Fixed the design before training | Seeds, folds, settings, metrics and the main comparison were set in advance |
| [CP-04](CP-04-Implementation-Checkpoint.md) | Built the scaffold | Leakage and data checks, tested only on invented text |
| CP-05 [data use](CP-05-Dataset-Use-Readiness.md), [environment](CP-05-Readiness-Checkpoint.md) | Reviewed readiness | Real training was put on hold: usage rights were unverified and no GPU was available |
| CP-06 [CPU](CP-06-Dataset-A-CPU-Validation-Checkpoint.md), [GPU](CP-06-GPU-Validation-Checkpoint.md) | Trained the models | The owner approved local and then private Kaggle processing. Two CPU baselines, then 42 GPU training runs in 8.1 hours with no failures |
| [CP-07](CP-07-Stacking-Validation-Checkpoint.md) | Combined the two models | No macro F1 gain on validation. Nothing was tuned in response |
| [CP-08](CP-08-Final-Test-Checkpoint.md) | Ran the final test once | Code and models were frozen first. Stacking and RoBERTa alone were effectively tied |
| [CP-09](CP-09-Explanation-Checkpoint.md) | Examined what the model relies on | In 40 sampled posts, words like "anxiety" were about 2% of the words but 31% of the attribution, in posts that contain them |
| [CP-10](CP-10-Prototype-Checkpoint.md) | Built a [web prototype](prototype/README.md) that compares questionnaire scores with a person's words | On invented cases it caught more than scores alone, but only 6 of 15 in everyday typing. Not reviewed by a clinician |

**Not done yet:** a clinician review of the prototype's cases. DeBERTa and MentalBERT were registered but could not be run, because of a file-safety rule and gated access.

## Data

Dataset A is the public release by [Murarka, Radhakrishnan and Ravichandran (2021)](https://aclanthology.org/2021.louhi-1.7/), from the [authors' repository](https://github.com/amurark/mental-health-classification). Only its anxiety and depression posts are used.

| Split | Anxiety | Depression | Total |
|---|---:|---:|---:|
| Train | 2,419 | 2,447 | 4,866 |
| Validation | 248 | 248 | 496 |
| Test | 248 | 248 | 496 |

**Rights and privacy**

- The authors invite further research, but no explicit dataset license or third-party content rights have been verified. The owner approved noncommercial student research use. That is not legal clearance.
- This repository holds no posts, post IDs, per-post scores or ProStack-MH weights. The only model weights here belong to the prototype: a public sentence model, and small classifiers trained on invented text. Keep it that way: `.gitignore` helps, but it is not access control.
- The Kaggle dataset, notebooks and outputs must stay private.

## Repository guide

| Path | Contents |
|---|---|
| `CP-*.md` | Checkpoint notes, in order |
| `CP-*-Results.json` | Totals-only results behind each table |
| `src/prostack_mh/` | Data checks, preprocessing, metrics and the CPU baselines |
| `kaggle/` | GPU training, stacking and final-test code, with the notebooks that ran it |
| `prototype/` | The Mental Health Score Check website, its invented cases and its training code |
| `tests/` | Unit tests on invented data |

## Running it

**Synthetic contract tests** (Python 3.10 or later, no other packages):

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_contracts.py -v
PYTHONPATH=src python -m prostack_mh --config cp04-contract-config.json
```

In PowerShell, run `$env:PYTHONPATH = 'src'` first and leave out the `PYTHONPATH=src` prefix.

**CPU baselines.** These need scikit-learn and threadpoolctl, plus your own copy of the three Dataset A files. Read the [CP-06 CPU checkpoint](CP-06-Dataset-A-CPU-Validation-Checkpoint.md) first:

```bash
PYTHONPATH=src python -m prostack_mh.cp06_real_cpu --data-dir "<folder>" --acknowledge-local-research-only
```

**GPU training and evaluation.** Import the notebooks in `kaggle/` as private Kaggle notebooks and run them in order: CP-06, CP-07, CP-08. Each notebook lists its inputs and settings. The CP-06 and CP-08 notebooks do nothing with real data until their approval setting is switched on.

The final test has been used. A changed model needs new held-out data; it must not be tuned against these test posts.

## Limits

- One dataset, one platform, English only, 496 test posts.
- Labels are forum categories, not clinical assessments.
- Author IDs are missing, so the same person may appear in more than one split.
- The models may have seen similar Reddit text during pretraining.

## References

- M. Hossain et al., "ProStack-MH: An Explainable Stacked Transformer Approach to Anxiety–Depression Differentiation in Real-World Mental-Health Discussions," *IEEE Access*, vol. 14, 2026. [doi:10.1109/ACCESS.2026.3706548](https://doi.org/10.1109/ACCESS.2026.3706548)
- A. Murarka, B. Radhakrishnan and S. Ravichandran, "Classification of mental illnesses on social media using RoBERTa," LOUHI 2021. [ACL Anthology](https://aclanthology.org/2021.louhi-1.7/)
