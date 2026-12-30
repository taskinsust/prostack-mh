# CP-01 Addendum — Dataset source audit

**Date:** December 30, 2026  
**Status:** Same-data reproduction remains blocked; alternative datasets identified for owner review. CP-01 only; no development, repository creation, training, raw-post download, or dataset substitution performed.

## 1. Primary source in the final paper

Reviewed the supplied final IEEE Access PDF (article 11576042, DOI 10.1109/ACCESS.2026.3706548; 26 PDF pages).

- PDF page 6 (journal page 112870), Section III-A, identifies the original corpus and its derived-feature release: 28,200 source posts, with raw text and identifying metadata removed. It identifies the link below and reports a CC0 license.
- PDF page 25 (journal page 112889), Reference [50], identifies Moinul's *Mental Health Social Media Derived Features* and repeats the identical link.
- URL/reference and dataset-availability review yielded no separately identified data archive, supplementary data DOI, source-community address, or second download location for the original corpus. PDF page 8 mentions CLEF eRisk as a future research possibility, not the source of the published measurements.

Original: https://www.kaggle.com/datasets/moinul23/mental-health-social-media-derived-features

The page returned a missing-page response in the earlier browser check. Searches for the dataset title, slug, uploader, article title/DOI and distinctive corpus size across web-indexed repositories did not identify a verified equivalent copy. Archive and Kaggle metadata routes could not be verified via the available web tool. This does not prove deletion or rule out an unindexed copy.

## 2. Separately sourced candidates (not the original dataset)

### A. Murarka et al. (2021): Reddit mental-health classification corpus

- Publication: https://aclanthology.org/2021.louhi-1.7/
- Author-maintained repository and documentation: https://github.com/amurark/mental-health-classification
- Dataset folder linked by repository: https://drive.google.com/drive/folders/11aW_fpXjA-O51uv3xYY3xj6NWGh1VYh_?usp=sharing
- 17,159 posts from 13 subreddits; six classes, including anxiety and depression. Title and body text; generated record ID; documented train, validation and test CSVs.
- The GitHub documentation and linked Google Drive folder landing page are reachable. Individual files, sample counts in the two target classes, license/terms, and availability of author-group IDs have not been verified. Generated record IDs are not author identifiers. This source is appropriate for investigating a new binary benchmark and text-based explanation, subject to provenance, access and ethical review.

### B. Saeed & Cha (2025), cited as Reference [44]: Mental Disorders Identification Reddit NLP

- Published paper: https://doi.org/10.1038/s41598-025-19141-0
- Data availability statement: https://www.nature.com/articles/s41598-025-19141-0.pdf#page=16
- Dataset link: https://www.kaggle.com/datasets/kamaruladha/mental-disorders-identification-reddit-nlp
- The publication reports 701,809 rows, including anxiety and depression categories, post title/body, timestamp, NSFW indicator and subreddit label. A separate 2026 study describes a slightly different row count, so the exact downloaded version would require verification.
- The published data-availability statement confirms the URL; the current Kaggle download, terms and author-level grouping are not verified.

## 3. Checkpoint decision

The original source has one identified URL and no independently verified mirror. Candidate A has a directly documented link and a relatively manageable corpus; Candidate B offers a much larger corpus and a direct citation chain to ProStack-MH's related-work reference [44]. Neither is equivalent to the paper's original dataset, labels, splits or released features. Do not claim recovery of the original data or reproduction of the paper's reported scores.

Recommended next step, subject to Taskin's approval, is to choose whether to continue seeking the original through the data uploader/coauthors or assess Candidate A and/or B as a separate benchmark. Before any alternate-dataset use, verify access, terms, row counts, label mapping, deduplication, author-group availability or limitations, and appropriate data handling. The repository-first and incremental-commit requirements remain unchanged; development remains paused.
