"""Scores the prototype's invented statements with the frozen seed-42 ProStack-MH stack.
Also sets the confidence limit for the "not sure" gate from saved validation predictions. No test posts are used."""
import json
from pathlib import Path
import numpy as np
import cp06_kaggle as cp06
import cp07_stack as cp07
import cp08_test as cp08
import cp09_explain as cp09
from prostack_mh.preprocessing import clean_text

TARGET = 0.95  # accuracy wanted on validation posts the gate accepts; the lowest limit reaching it is used


def choose_limit(frozen):
    d = cp07.load_seed(frozen.state, 42); z = {(b, 42): d[b]["val"]["logits"] for b in ("E4", "E8")}
    p = frozen.combine(z, 42)["E11"]; y = d["E4"]["val"]["labels"]
    agree = z["E4", 42].argmax(1) == z["E8", 42].argmax(1); conf = np.maximum(p, 1 - p); right = (p > 0.5) == y
    for limit in np.round(np.arange(0.50, 0.96, 0.01), 2):
        ok = agree & (conf >= limit)
        if ok.any() and right[ok].mean() >= TARGET: break
    return {"limit": float(limit), "validation_accuracy_accepted": float(right[ok].mean()), "validation_accepted": int(ok.sum()), "validation_posts": len(y),
            "accuracy_without_gate": float(right.mean()), "agree_only_accuracy": float(right[agree].mean()), "max_confidence": float(conf.max())}


def run(cfg, pins, statements):
    device = cp06.get_device(cfg); cfg = {**cfg, "seeds": [42]}
    data = cp06.Data({"data": "real", "data_dir": cfg["data_dir"]}); frozen = cp08.Frozen(cfg, pins, data, device); frozen.check_validation_only()
    limit = choose_limit(frozen); scorer = cp09.StackScorer(frozen); pairs = [("", clean_text(s["text"])) for s in statements]
    masked = [("", cp08.SHORTCUT.sub("[REDACTED]", b)) for _, b in pairs]
    z, zm = frozen.logits(("E4", "E8"), pairs), frozen.logits(("E4", "E8"), masked); p, pm = frozen.combine(z, 42)["E11"], frozen.combine(zm, 42)["E11"]; out = []
    for i, (s, pair) in enumerate(zip(statements, pairs)):
        r = cp09.explain(scorer, pair, p[i])
        out.append({"id": s["id"], "same_text": pair[1] == s["text"], "stack": round(float(p[i]), 4), "roberta": round(float(cp06.softmax(z["E4", 42])[i, 1]), 4),
                    "distil": round(float(cp06.softmax(z["E8", 42])[i, 1]), 4), "masked": round(float(pm[i]), 4), "base": round(r["base"], 4), "residual": r["residual"],
                    "words": [[st, w, round(v, 4)] for (f, st), (w, v) in sorted(cp09.word_values(pair, r).items())]})
    return limit, out
