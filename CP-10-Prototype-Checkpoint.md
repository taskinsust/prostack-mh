# CP-10 — Mental Health Score Check prototype

**Date:** 2026-12-31  
**Full title:** Checking depression and anxiety scores against what people say  
**Name changed:** January 2, 2027. It was first called "Words and scores", and older commits use that name  
**Status:** Working prototype. No clinician has reviewed the cases or the expected answers.  
**Main result:** On 100 invented test cases, reading the words as well caught 48 of the 60 that needed follow-up, against 34 for scores alone. On 30 statements in an everyday typing style, it caught only **6 of 15**.  
**Code:** [prototype](prototype/README.md)

## 1. What it is

A web page that compares invented PHQ-9 and GAD-7 answers with the person's own words. It has three separate parts:

| Part | What it does |
|---|---|
| Phrase checklist 0.1 | Looks for listed phrases and applies fixed limits. Locked before any case was written |
| Trained model 0.3 | Small classifiers on top of a public sentence model (all-MiniLM-L6-v2). Runs in the browser and checks typed statements |
| ProStack-MH | Says whether wording sounds more like anxiety or depression forum posts. Saved answers for the first 20 cases only. It never sees scores and was not retrained |

ProStack-MH's answer is held back when the text is unfamiliar, its two models disagree, its confidence is under 89%, or it flips when category words are hidden. This gate is adapted from TSD-Net, a method for medical images. TSD-Net itself is not used.

## 2. Results

"Caught" means flagged among cases needing follow-up. The needs were set by the case author.

| Statements | Method | Caught | False alarms | Match result: right / wrong / not sure |
|---|---|---:|---:|---:|
| 100 test cases | Scores alone | 34 of 60 | 0 of 40 | – |
| | Phrase checklist 0.1 | 35 of 60 | 2 of 40 | 51 / 29 / 20 |
| | Trained model 0.3 | 48 of 60 | 0 of 40 | 74 / 5 / 21 |
| 30 typed statements | Scores alone | 0 of 15 | 0 of 15 | – |
| | Phrase checklist 0.1 | 3 of 15 | 0 of 15 | 14 / 5 / 11 |
| | Trained model 0.3 | 6 of 15 | 0 of 15 | 21 / 5 / 4 |
| First 20 cases | Scores alone | 5 of 12 | 0 of 6 | – |
| | Phrase checklist 0.1 | 7 of 12 | 2 of 6 | 10 / 9 / 1 |
| | Trained model 0.3 | 8 of 12 | 0 of 6 | 12 / 6 / 2 |

Self-harm wording was noticed in 5 of the 7 test cases that had it. ProStack-MH's answer was held back in 13 of the first 20 cases.

## 3. Order of work

1. The checklist was locked, then the first 20 cases were written, then the checklist was run once. It has not been changed since.
2. The 500 cases were assembled by a program from a sentence bank: 400 for training and 100 for testing, with no shared sentences.
3. Model 0.2 was frozen and scored: 49 of 60 with 1 false alarm on the test cases, and 4 of 15 on the typed statements.
4. The typed statements were written after 0.2 was frozen. Then 62 training sentences were added, 0.3 was frozen, and both sets were scored again. Tuning stopped there.

The version 0.3 numbers are therefore not from a completely fresh test, least of all for the typed statements. The commit history of `prototype/` records each step.

## 4. Limits

- Every case is invented, and no real patient data was used in this prototype. The rules, cases, training sentences and expected answers share one source. The results show how the software behaves, not that it works on real patients.
- Test cases were built the same way as training cases, so they are easier than real speech. Some read oddly.
- Scores alone miss 26 of the 60 by design, because those cases were built with low scores.
- The model often picks a neighbouring topic, and its confidence is often too high on typed text.
- It must not be relied on for safety. The page shows crisis contacts throughout.

## 5. Next

A clinician should review the first 20 cases with the blinded review page. Statements written by other people are needed for a fair test of everyday language.
