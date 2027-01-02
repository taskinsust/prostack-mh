# Mental Health Score Check: research prototype

*Checking depression and anxiety scores against what people say*

A static web page that puts an invented person's PHQ-9 and GAD-7 answers beside their own words and shows when the two don't match.

> Every case is invented and no clinician has reviewed them. This is not a medical device and must not be used for patient care. If you are struggling, call or text 988 in the US, or your local emergency number.

Results, limits and version history are in [CP-10](../CP-10-Prototype-Checkpoint.md).

## Folders

| Path | Contents |
|---|---|
| `site/` | The complete website. Any static host can serve this folder |
| `rules/` | Tests for the phrase checklist 0.1, and its first recorded run |
| `training/` | Sentence bank, case builder, model training and scoring |
| `prostack_view/` | How ProStack-MH's saved answers for the first 20 cases were produced |
| `tests/` | Browser checks |

## Run it

```bash
cd site
python -m http.server 8123
```

Open `http://localhost:8123`. Opening `index.html` directly works too, except for "Try your own", which has to download the model.

## Publish it

GitHub Pages serves the `gh-pages` branch, which holds only `site/`. After changing the site on `main`:

```bash
git push origin "$(git subtree split --prefix=prototype/site)":refs/heads/gh-pages
```

## Rebuild it

Needs Python with NumPy and scikit-learn, and Node. From `training/`, in this order:

```bash
python build.py     # 500 cases and the train/test split
python train.py     # site/learned.json
node test.js        # test_results_0.3.json
node export.js      # site/cases500.js
```

On 2026-12-31 this reproduced the committed cases, model and results exactly. Other library versions may differ slightly.

The browser checks need Playwright and Chrome, with the site running on port 8123: `python tests/check_pages.py` and `python tests/check_review.py`.

## Third-party model

`site/minilm.bin` and `site/minilm.json` are the public sentence model [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), under the [Apache 2.0 license](site/minilm-LICENSE.txt). The weights were changed: stored as 8-bit numbers and limited to 160 positions by `training/pack.py`.
