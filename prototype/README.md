# Words and scores: research prototype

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
| `google-forms/` | Script that makes the two Google Forms and emails each data request |
| `collection/` | Checks and scores the statements people send |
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

## Data requests

The "Request the data" page links to a Google Form for a packaged test kit: the 150 cases, their draft answers and a scoring program. Each request is emailed to the owner, who replies by hand. The form checks that the email address is well formed, not who owns it.

The kit itself isn't in this repository, but its cases are: 120 are on the site and 30 are in `training/typed.js`. The form shows who is interested. It doesn't keep these cases secret.

To set it up, follow the steps at the top of `google-forms/make_forms.gs`, then put the two links in `site/forms.js`. Until then both pages are closed and hidden from the menu. `node google-forms/test.js` tests the script with stand-ins for Google's services.

## Collected statements

The "Write a case" page asks people to invent a statement from a random idea. Half the ideas are people who struggle and half are people who are well, and the idea sets the expected answer. The page turns away contact details and any mention of self-harm. It then opens the second Google Form with the text filled in, and the writer presses Submit there. This site saves nothing.

To score the answers, open them in Google Sheets, add a column named `Keep`, and write `yes` beside each statement you have read and accept. Save the sheet as CSV in `collection/`, where git ignores it, and run:

```bash
cd collection
node score.js responses.csv
```

Each statement gets the same low scores as the 30 typed ones, so the results can be compared. Limits: writers label their own cases, no clinician checks them, and nobody can verify that the text is invented or written without AI. Anyone working through a university should ask its ethics board before using these answers in research.

## Rebuild it

Needs Python with NumPy and scikit-learn, and Node. From `training/`, in this order:

```bash
python build.py     # 500 cases and the train/test split
python train.py     # site/learned.json
node test.js        # test_results_0.3.json
node export.js      # site/cases500.js
```

On 2026-12-31 this reproduced the committed cases, model and results exactly. Other library versions may differ slightly.

The browser checks need Playwright and Chrome, with the site running on port 8123: `python tests/check_pages.py`, `python tests/check_review.py`, `python tests/check_request.py` and `python tests/check_write.py`.

## Third-party model

`site/minilm.bin` and `site/minilm.json` are the public sentence model [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), under the [Apache 2.0 license](site/minilm-LICENSE.txt). The weights were changed: stored as 8-bit numbers and limited to 160 positions by `training/pack.py`.
