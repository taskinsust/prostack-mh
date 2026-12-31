"""CP-07: out-of-fold stacking of RoBERTa (E4) and DistilRoBERTa (E8). Validation only.

Feature order is fixed: [E4 anxiety, E4 depression, E8 anxiety, E8 depression].
Outputs are aggregate: no record keys, text or per-post scores.
"""
import json
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from prostack_mh.config import ContractError
from prostack_mh.cp06_metrics import binary_summary

FOLDS, BRANCHES = 5, ("E4", "E8")
SUPPORT = {"train": (2419, 2447), "val": (248, 248)}
NAMES = {"E4": "RoBERTa alone", "E8": "DistilRoBERTa alone", "E9": "Equal average", "E10": "Stack on logits", "E11": "Stack on probabilities"}
META = {"C": 1.0, "class_weight": "balanced", "max_iter": 2000, "solver": "lbfgs", "fit_intercept": True}


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in ("keys", "labels", "logits", "probs")}
    n = len(d["keys"])
    if d["logits"].shape != (n, 2) or d["probs"].shape != (n, 2) or len(d["labels"]) != n:
        raise ContractError("Misaligned prediction file")
    if not (np.isfinite(d["logits"]).all() and np.isfinite(d["probs"]).all()) or np.abs(d["probs"].sum(1) - 1).max() > 1e-6:
        raise ContractError("Invalid probabilities")
    e = np.exp(d["logits"].astype(np.float64) - d["logits"].max(1, keepdims=True))
    if np.abs(e / e.sum(1, keepdims=True) - d["probs"]).max() > 1e-6:
        raise ContractError("Probabilities do not match logits")
    return d


def _sorted(parts, split):
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(d["keys"]); d = {k: v[order] for k, v in d.items()}
    if len(set(d["keys"].tolist())) != len(d["keys"]):
        raise ContractError("A record was predicted more than once")
    if tuple(int((d["labels"] == c).sum()) for c in (0, 1)) != SUPPORT[split]:
        raise ContractError(f"Unexpected {split} class counts")
    return d


def load_seed(state, seed):
    private, out = Path(state) / "private", {}
    fold_keys = {}
    for b in BRANCHES:
        parts = [_load(private / f"{b}-s{seed}-fold{k}-oof.npz") for k in range(FOLDS)]
        fold_keys[b] = [set(p["keys"].tolist()) for p in parts]
        out[b] = {"oof": _sorted(parts, "train"), "val": _sorted([_load(private / f"{b}-s{seed}-final-val.npz")], "val")}
    if fold_keys["E4"] != fold_keys["E8"]:
        raise ContractError("Branches used different folds")
    for part in ("oof", "val"):
        a, b = (out[x][part] for x in BRANCHES)
        if not (np.array_equal(a["keys"], b["keys"]) and np.array_equal(a["labels"], b["labels"])):
            raise ContractError("Branch records do not align")
    if set(out["E4"]["oof"]["keys"].tolist()) & set(out["E4"]["val"]["keys"].tolist()):
        raise ContractError("Validation records found in the stacking training data")
    return out


def _calibration(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1); rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b; n = int(m.sum())
        rows.append({"bin": b, "count": n, "mean_score": float(p[m].mean()) if n else None, "observed_depression": float(y[m].mean()) if n else None})
        if n: ece += n / len(y) * abs(p[m].mean() - y[m].mean())
    return {"ece_10_bins": float(ece), "bins": rows}


def run_seed(state, seed):
    d = load_seed(state, seed); y, yv = d["E4"]["oof"]["labels"], d["E4"]["val"]["labels"]
    stack = lambda part, kind: np.hstack([d[b][part][kind].astype(np.float64) for b in BRANCHES])
    p1 = {b: d[b]["val"]["probs"][:, 1] for b in BRANCHES}
    p1["E9"] = (p1["E4"] + p1["E8"]) / 2
    meta = {}
    for cond, kind in (("E10", "logits"), ("E11", "probs")):
        lr = LogisticRegression(random_state=seed, **META)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            lr.fit(stack("oof", kind), y)
        if lr.classes_.tolist() != [0, 1]:
            raise ContractError("Unexpected label order")
        p1[cond] = lr.predict_proba(stack("val", kind))[:, 1]
        meta[cond] = {"feature_order": [f"{b}_{c}" for b in BRANCHES for c in ("anxiety", "depression")], "input": kind,
                      "coefficients": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "fit_rows": len(y)}
    pred = {c: (p > 0.5).astype(int) for c, p in p1.items()}   # ties go to class 0
    base = pred["E4"] == yv; out = {"seed": seed, "meta_learners": meta, "conditions": {}}
    for c in NAMES:
        right = pred[c] == yv
        out["conditions"][c] = {"metrics": binary_summary(yv.tolist(), pred[c].tolist(), p1[c].tolist(), score_kind="probability"),
                                "calibration": _calibration(yv, p1[c]),
                                "versus_roberta": {"fixed": int((right & ~base).sum()), "broken": int((~right & base).sum())}}
    dis = pred["E4"] != pred["E8"]
    out["branch_disagreement"] = {"posts": int(dis.sum()), "rate": float(dis.mean()), "both_wrong": int((~base & (pred["E8"] != yv)).sum()),
                                  "stack_correct_when_branches_disagree": int((dis & (pred["E11"] == yv)).sum())}
    # The branch scores must reproduce CP-06 exactly.
    for b in BRANCHES:
        old = json.loads((Path(state) / "jobs" / f"{b}-s{seed}-final" / "result.json").read_text())["metrics"]["macro_f1"]
        if abs(old - out["conditions"][b]["metrics"]["macro_f1"]) > 1e-9:
            raise ContractError("Branch score differs from CP-06")
    return out


def run(state, seeds):
    runs = [run_seed(state, s) for s in seeds]; summary = {}
    for c in NAMES:
        summary[c] = {"name": NAMES[c]}
        for m in ("accuracy", "macro_f1", "macro_roc_auc", "macro_average_precision", "mcc", "brier_depression_probability"):
            v = [r["conditions"][c]["metrics"][m] for r in runs]
            summary[c][m] = {"mean": float(np.mean(v)), "sample_sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}
        v = [r["conditions"][c]["calibration"]["ece_10_bins"] for r in runs]
        summary[c]["ece"] = {"mean": float(np.mean(v)), "sample_sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}
        v = [r["conditions"][c]["metrics"]["macro_f1"] - r["conditions"]["E4"]["metrics"]["macro_f1"] for r in runs]
        summary[c]["macro_f1_minus_roberta_by_seed"] = v
    return {"checkpoint": "CP-07 stacking validation", "dataset": "Dataset A (alternative benchmark)", "split": "validation, 496 posts",
            "test_rows_scored": 0, "seeds": list(seeds), "meta_settings": {**META, "penalty": "l2 (library default)"}, "summary": summary, "runs": runs,
            "runtime": {"python": sys.version.split()[0], "scikit-learn": version("scikit-learn"), "numpy": version("numpy")},
            "notice": "Validation posts also selected the branch epochs, so scores are optimistic. Not test results; no significance claim; not for diagnosis."}


def show(report):
    f = lambda m, k=100: f"{k * m['mean']:.2f}" + (f" +/- {k * m['sample_sd']:.2f}" if m["sample_sd"] is not None else "")
    print(f"{'Validation, 496 posts':<25}{'Accuracy %':<17}{'Macro F1 %':<17}{'ROC-AUC %':<17}{'Brier':<18}ECE")
    for c, s in report["summary"].items():
        print(f"{s['name']:<25}{f(s['accuracy']):<17}{f(s['macro_f1']):<17}{f(s['macro_roc_auc']):<17}{s['brier_depression_probability']['mean']:<18.4f}{s['ece']['mean']:.4f}")
    print("\nMacro F1 minus RoBERTa, in points, by seed:")
    for c, s in report["summary"].items():
        if c != "E4": print(f"  {s['name']:<25}" + "  ".join(f"{100 * v:+.2f}" for v in s["macro_f1_minus_roberta_by_seed"]))
    print("\nPer seed:")
    for r in report["runs"]:
        d, v = r["branch_disagreement"], r["conditions"]["E11"]["versus_roberta"]
        print(f"  {r['seed']}: branches disagree on {d['posts']}, both wrong on {d['both_wrong']}, stack right on {d['stack_correct_when_branches_disagree']} of the disagreements; vs RoBERTa fixed {v['fixed']}, broke {v['broken']}")
        print("       E11 weights " + " ".join(f"{w:+.2f}" for w in r["meta_learners"]["E11"]["coefficients"]) + f" intercept {r['meta_learners']['E11']['intercept']:+.2f}")
