# CP-09 — What the model relies on

**Date:** 2026-12-31  
**Status:** Complete. No model was changed and no new performance score was produced.  
**Main result:** In the sampled posts that contain them, category words such as "anxiety" and "depressed" are about **2% of the words but 31% of the attribution**.  
**Code:** [module](kaggle/cp09_explain.py) and [notebook](kaggle/prostack-cp09-kaggle.ipynb), corrected in `0ccec0e` before the final run  
**Source of the numbers:** the log of private Kaggle notebook `notebookf5b6a77d93`, Version 2. Its aggregate JSON files have not been added to this repository.

## 1. Procedure

- SHAP was applied to the whole frozen seed-42 stack, on a fixed random sample of 40 test posts (20 per class). Values are changes in depression probability relative to a fully masked post.
- A separate, pretrained emotion classifier scored all 496 test posts. Its scores were never model inputs.
- Both describe a model that was already frozen and tested. Neither was used to change it.

**One correction was made.** The first run used half precision, and only 29 of 40 posts met the set tolerance of 0.001. The calculation was switched to full precision and rerun with the same posts, seed and tolerance. All 40 then passed (largest gap 0.00097). The first run also gave about 30% for the main result.

## 2. Reliance on category words

| Posts | With category words | Share of words | Share of attribution |
|---|---:|---:|---:|
| All | 26 of 40 | 2.0% | 30.5% |
| True anxiety | 14 of 20 | 2.6% | 39.4% |
| True depression | 12 of 20 | 1.3% | 20.1% |

Shares cover only posts that contain such words. The model classified 39 of the 40 sampled posts correctly.

- A title word mattered more than a body word on average (mean absolute attribution 0.022 against 0.008).
- "Anxiety" was the strongest word found in at least 10 posts, moving the prediction by 0.26 towards anxiety on average.
- This agrees with CP-08, where hiding category words lowered macro F1 from 92.74 to 84.46. The model uses other language too, but forum vocabulary is a large part of what it learned.

## 3. Emotion scores by predicted forum

Mean score, and share of posts scoring above 0.5.

| Emotion | Predicted anxiety (244) | Predicted depression (252) |
|---|---:|---:|
| Nervousness | 0.209 (10.2%) | 0.029 (0.4%) |
| Fear | 0.172 (13.5%) | 0.026 (0.8%) |
| Sadness | 0.097 (2.5%) | 0.227 (17.1%) |
| Disappointment | 0.061 (0.4%) | 0.192 (2.8%) |
| Annoyance | 0.044 (1.2%) | 0.148 (5.6%) |

The pattern is what the forum topics would suggest. Most posts score low on every emotion.

## 4. Limits

- Forty posts from one seed is a small sample, and no uncertainty interval was calculated.
- SHAP describes what moves this model's output. It does not show what causes anxiety or depression.
- Labels are forum names, not diagnoses. The emotion classifier was not checked on these posts.
- No post text, identifiers or per-post values are included here.
