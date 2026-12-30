# CP-02 — Dataset preparation and leakage assessment

**Date:** 2026-12-30  
**Owner approval:** Dataset A selected; CP-02 explicitly approved.  
**Checkpoint:** Technical audit complete. Training authorization/licensing remains unresolved; dataset preparation policy is proposed, not applied. Awaiting owner review before the next phase.

## 1. Provenance and use constraints

- Dataset A: Murarka, Radhakrishnan and Ravichandran (2021), *Classification of mental illnesses on social media using RoBERTa*, [ACL Anthology](https://aclanthology.org/2021.louhi-1.7/), [paper](https://aclanthology.org/2021.louhi-1.7.pdf), especially Section 3 and Table 1.
- [Author-maintained repository](https://github.com/amurark/mental-health-classification) and [linked shared data folder](https://drive.google.com/drive/folders/11aW_fpXjA-O51uv3xYY3xj6NWGh1VYh_?usp=sharing). The folder was accessible and displayed nine split-specific files (both, titles, posts). All three combined title-and-body files downloaded successfully on 2026-12-30. Only the combined files were audited; the other six are alternative text representations, not additional observations to concatenate.
- The authors describe a public corpus intended to support further research and explain removal of usernames and URLs. Their repository contains only a README and does not identify a dataset-specific license. The shared folder lists CSVs, not a license document. An invitation to research is not proof of permission from all relevant rightsholders to train or redistribute. [Reddit's current Data API Terms, section 3.2](https://redditinc.com/policies/data-api-terms) and [Developer Terms, section 5.2](https://redditinc.com/policies/developer-terms) expressly address AI/ML training permission for user content in their scope. The downloaded legacy release is from 2020; the applicability of these current provisions to this copy and its intended use has not been established. Do not treat the audit as a legal clearance or license grant.
- Original ProStack-MH data is not available; this is an alternative benchmark, not a recreation of the original sample, splits, or reported scores. CP-02 is aggregate-only research inspection; no model training, raw text, personal identifiers, or record-level fingerprints are committed. The three downloaded files remain local, not inside GitHub. The private repository is the authoritative location for the research code, checksums, aggregate evidence and checkpoints, not a redistribution channel for third-party posts. Do not upload them, release post-level predictions, or publish trained artifacts until rights and privacy requirements are verified. No attempt will be made to identify post authors or infer individual diagnoses.

## 2. Actual release inventory

The audit parsed the actual CSVs with Python's standard-library CSV parser (UTF-8 with optional BOM), rather than counting lines, which can overcount multiline bodies. The original byte hashes are in `CP-02-Dataset-Audit-Results.json`; these pin the inspected version.

| File | Bytes | Rows |
|---|---:|---:|
| both_train.csv | 16,328,006 | 13,727 |
| both_val.csv | 1,756,246 | 1,488 |
| both_test.csv | 1,803,070 | 1,488 |
| **Total** | **19,887,322** | **16,703** |

The release has five columns: `ID`, `title`, `post`, `class_name`, `class_id`. Each ID is generated for a record, not a user. Every row had the documented label-to-ID mapping; no missing ID, title or body was found. No author ID, time, or original subreddit identifier is included beyond category label. Do not infer a user identity from the text or substitute record IDs for author IDs.

| Label | Source class_id | Paper Table 1 | Downloaded train | Downloaded val | Downloaded test | Downloaded total | Observed minus paper |
|---|---:|---:|---:|---:|---:|---:|---:|
| ADHD | 0 | 3,082 | 2,465 | 248 | 248 | 2,961 | -121 |
| Anxiety | 1 | 3,027 | 2,422 | 248 | 248 | 2,918 | -109 |
| Bipolar | 2 | 3,009 | 2,407 | 248 | 248 | 2,903 | -106 |
| Depression | 3 | 3,062 | 2,450 | 248 | 248 | 2,946 | -116 |
| PTSD | 4 | 2,501 | 2,001 | 248 | 248 | 2,497 | -4 |
| None | 5 | 2,478 | 1,982 | 248 | 248 | 2,478 | 0 |
| **Total** | — | **17,159** | **13,727** | **1,488** | **1,488** | **16,703** | **-456** |

The release is 456 rows smaller than the publication reports. Its binary subset has **5,864**, not the 6,089 implied by the paper's anxiety/depression counts. The cause is unknown; no missing rows are invented or replaced. The target class mapping for ProStack-MH reconstruction differs from the source class IDs: anxiety → 0, depression → 1; preserve the original mapping only in provenance and exclude four other classes.

## 3. Binary split before proposed cleaning

| Split | Anxiety | Depression | Total |
|---|---:|---:|---:|
| Training | 2,422 | 2,450 | 4,872 |
| Validation | 248 | 248 | 496 |
| Test | 248 | 248 | 496 |
| **Total** | **2,918** | **2,946** | **5,864** |

The author-provided validation and test sets are each balanced and much smaller than the original ProStack-MH holdout. The approximately 83/8.5/8.5 binary proportions differ from ProStack-MH's 70/15/15 protocol. Preserve the independently supplied split boundaries rather than inventing the original user-disjoint split. The original 4,000-per-class training sampling target cannot be interpreted as unique records here.

## 4. Leakage and data-quality audit

All-data scope: no repeated record ID; six exact title/body duplicate groups, three of which cross train/test; two contain mixed labels. This shows why filtering to the intended binary scope and auditing actual text matter. Binary-specific findings:

| Check | Result | Interpretation |
|---|---|---|
| Missing ID / title / post | 0 / 0 / 0 | Structural validation passes |
| Duplicate record IDs | 0 | Record-level checks pass, not author-level verification |
| Exact or normalized combined title/body duplicates | 0 groups | No detected combined-text exact overlap |
| Normalized body duplicates | 1 group (2 training rows, conflicting labels) | Same body, different labels; quarantine both as part of connected near-duplicate groups |
| Normalized title duplicates | 13 groups (31 rows); 3 cross-split groups, 6 mixed-label groups | Titles alone do not identify duplicate posts; retain unless body comparison establishes overlap |
| Near-duplicate body pairs | 7 training pairs, 5 conflicting-label pairs; 0 cross-split pairs | Two connected mixed-label groups encompass 6 training rows |
| Author overlap | Unmeasurable | No author ID or author-group map supplied; original paper's user-disjoint claim cannot be recreated |
| Label-word shortcut | Anxiety term: 1,884/2,918 anxiety vs 250/2,946 depression. Depression term: 272/2,918 anxiety vs 990/2,946 depression | Category-specific terms may be useful semantic cues or shortcut features; plan a sensitivity analysis, not assume diagnoses |

Exact normalization: Unicode NFKC, casefolding, collapse whitespace. Near-duplicate criterion: body tokenization via Unicode word regex, sets of five consecutive word shingles, Jaccard ≥ 0.8. A prefix-filtered exact similarity join enumerated qualifying pairs at that threshold (no bodies shorter than five tokens). Semantic paraphrases and repeated authors cannot be excluded. Short or generic shared titles are not sufficient evidence of duplicate content. Neither original post text nor record-level hashes enter outputs.

The aggregate-only audit is reproducible: `CP-02-audit-dataset.py` ran successfully on actual release, was checked against brute-force similarity joining on 90 synthetic rows, and produced byte-identical JSON on repeated execution. The JSON is an observed audit result; future training preparation is not executed here.

## 5. Proposed preparation specification (approval gate)

1. Confirm rights/terms governing this dataset and intended non-commercial research use before training or disseminating data/weights. Pin all three exact files by their SHA-256 and retain access information only in the repository. Keep raw CSVs, row-level data, and secrets outside version control (`.gitignore` is a precaution, not access control).
2. Parse CSV with explicit schema and original class mapping checks; retain `ID` solely for integrity, never as a model input or group ID. Keep anxiety/depression and map to 0/1. Drop blank or malformed records if any future release contains them, reporting counts. Use the text pair (title, body) as the benchmark input; do not include ID, category labels, or source metadata as features. Both encoders use identical records and documented tokenization.
3. Freeze author-provided split assignments. Before training, quarantine all records in any connected near-duplicate-body group containing conflicting labels (including the exact normalized-body conflict); within a same-label group, keep one record deterministically with test > validation > training precedence and generated ID tie-break. If future inputs modify holdout counts, record and freeze them before any model fitting. Present this as a lexical deduplication audit, not user-level isolation.
4. Projected result on the pinned data: remove 3 anxiety and 3 depression training records (six total). No validation/test removal is projected. **After this proposed rule**, train 2,419 anxiety + 2,447 depression = 4,866; val 248 + 248 = 496; test 248 + 248 = 496; total 5,858. These are projections from aggregate group analysis, not exported cleaned data. Do not create unverified real or synthetic records to meet the paper's original training count.
5. For the approved later modeling phase only: fit transformations and sampling within training folds, use deterministic stratified five-fold out-of-fold probabilities for stacking, maintain the held-out validation and test roles, and clearly label results *post-level alternative benchmark* rather than user-disjoint reproduction. The exact training-fold resampling policy and label-word sensitivity experiment require definition at the next design gate. Do not tune on test data.

## 6. Acceptance and checkpoint state

- [x] Verified author-linked download and actual three-file release inventory.
- [x] Audited structure, all class distributions, existing split counts and exact file hashes.
- [x] Identified binary classes and explicit target mapping.
- [x] Measured exact, normalized and high lexical near-duplicate overlaps; flagged absent author grouping and label shortcut risk.
- [x] Defined proposed cleaning and data-handling specification; produced reproducible aggregate evidence.
- [ ] Dataset-specific permission/license for training and any redistribution confirmed. Unresolved; do not assert rights merely from public availability.
- [ ] User acceptance of the proposed dataset deviations and preparation specification; subsequent implementation approval required.

**Stop at CP-02.** No model, inference UI, deployment or training has been started. The different release counts, missing author grouping, class sizes, proposed six-row quarantine and usage-rights uncertainty must be disclosed in any later evaluation.
