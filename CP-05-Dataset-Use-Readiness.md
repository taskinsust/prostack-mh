# CP-05 — Dataset A use and privacy readiness

**Review date:** 2026-12-30  
**Scope:** Owner-approved CP-05 readiness review, after CP-04 (`29c67b4`).  
**Decision: NO-GO for real Dataset A training/evaluation — rights not verified.** This is the project's conservative, previously agreed gate, not a legal determination that the proposed research is prohibited.

## 1. Evidence reviewed

| Evidence | Finding | Implication |
|---|---|---|
| [Murarka, Radhakrishnan and Ravichandran (2021), ACL paper](https://aclanthology.org/2021.louhi-1.7/), [PDF](https://aclanthology.org/2021.louhi-1.7.pdf) (abstract, §3.1) | Authors explicitly encourage further research on the public release; describe scraping Reddit and removing usernames/URLs. Paper footnote points to an older repository URL, which was not accessible in this review. | Strong indication of intended academic reuse; not an explicit dataset license or proof that all underlying rights were cleared. Removal of those fields does not guarantee text cannot identify someone. |
| [Author-maintained repository](https://github.com/amurark/mental-health-classification) | Public README documents generated record IDs, post/title, labels, and title/body train/val/test CSVs linked from Drive. Only README shown; no LICENSE file or dataset usage grant located. | Author-source provenance verified; specific permission to train, retain derivatives and publish aggregate results remains undocumented. No raw CSV opened, downloaded or reprocessed in CP-05. |
| [CP-02 audit](CP-02-Dataset-Audit-Results.json), [preparation specification](CP-02-Dataset-Preparation.md) | Pinned actual release 16,703 rows (5,864 binary); projected quarantined split below. | Reuse CP-02 aggregate evidence; do not substitute the paper's counts or re-audit real text in this checkpoint. |
| [Reddit Data API Terms](https://redditinc.com/policies/data-api-terms), §§2.4, 3.2 | Current terms limit API use and explicitly address the need for rightsholder permission for model training. | These terms govern API activity in their scope. Whether and how they apply to this independently downloaded historical 2020 release is not established. No current Reddit API use was performed. |
| [Reddit for Researchers program](https://support.reddithelp.com/hc/en-us/articles/49381918834964-Reddit-for-Researchers-Program) | Current program provides a route to approved noncommercial academic research, with institutional sponsorship and ethics-review requirements and conditions on use/retention/sharing. | Potential route for clarification or a separately approved acquisition; not an automatic grant for Dataset A, not a replacement or new dataset approval. Whether owner qualifies is unknown. No application submitted. |

Paper authors and repository maintainers may have authority over portions they created, but their invitation alone does not establish rights in every third-party post. Seek a clear written basis for the proposed use, including any applicable Reddit terms, restrictions, ethics/IRB review or exemption, and authors' scope of authority. If necessary consult the institution or qualified counsel. The review did not find a verified blanket license; it did not conclusively establish that no other lawful basis exists.

## 2. Fixed intended benchmark (from CP-02; not materialized by CP-05)

| Split | Anxiety (0) | Depression (1) | Total |
|---|---:|---:|---:|
| Train | 2,419 | 2,447 | 4,866 |
| Validation | 248 | 248 | 496 |
| Test | 248 | 248 | 496 |
| Total | 2,915 | 2,943 | 5,858 |

Remove six training rows in two mixed-label connected near-duplicate groups per CP-02; preserve held-out assignments, no real data processing until approval. Counts are projected from the prior audit, not a newly prepared corpus. Labels represent source forum categories rather than clinical diagnoses. Author-level disjointness and pretraining-text overlap cannot be verified. Keep private raw inputs, record IDs, per-post metrics and trained weights outside GitHub; never re-identify authors, serve clinical judgments or transfer data to an unapproved third party. Repository may contain safe aggregate statistics and provenance only.

## 3. Information needed to close the gate

- Written clarification from the dataset authors/maintainer identifying governing license(s), release version and whether the exact published combined train/val/test CSVs may be used to fit research classifiers and publish non-identifying aggregate results.
- Clarification of collection terms and any permissions/constraints applicable to third-party posts, handling/retention/deletion, derivative models, and whether ethics/IRB review, exemption or institutional sponsorship is needed. An answer from the authors does not by itself establish rights they do not hold.
- If applicable, separate documented authorization from relevant rightsholders or authorized institutional/legal review, and a separate decision on any hosted processing or redistribution.
- Store only a permission summary/reference in this private repo; do not expose personal contact info, correspondence, raw data, or credentials. Owner approval and verified applicable authorization are both required to unlock real-data code paths.

Suggested outreach questions (draft only; NOT sent):

1. Which license and usage terms govern the original research corpus, specifically the combined title/post train/validation/test files distributed through your repository?
2. Is local, noncommercial fine-tuning and evaluation of RoBERTa, DistilRoBERTa and classical classifiers, and publication of non-identifying aggregate research metrics, an authorized use?
3. Are there collection or user-content restrictions, ethics conditions, retention/deletion requirements, or restrictions on derivative checkpoints? Is additional permission from Reddit or any other rightsholders necessary for the intended use?
4. Is there documentation we can cite to substantiate permission and the exact released dataset version?

No contact was made, no access request submitted, and no license accepted in CP-05.

## 4. Stop condition

Dataset A remains selected; do not implement a real-data loader, prepare its real records, train on it, generate validation/test metrics or change data rights status merely because CP-05 was approved. Preserve CP-04 synthetic-only config. If clarification is unavailable, report the blocker and seek explicit approval for a revised data strategy; do not unilaterally substitute another corpus or represent synthetic results as reproduction performance.
