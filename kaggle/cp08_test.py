"""CP-08: one-time final evaluation on the held-out test split, as registered in CP-03.

Order matters: frozen weights, combiners and baselines must first reproduce their recorded
validation behaviour. Only then is the test file parsed. No model is trained or selected on
test records. Row-level scores go to a private folder; the report is aggregate only.
"""
import csv
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

import cp06_kaggle as cp06
import cp07_stack as cp07
from prostack_mh import cp06_real_cpu as real
from prostack_mh.config import ContractError
from prostack_mh.cp06_metrics import binary_summary
from prostack_mh.preprocessing import clean_text

NAMES = {"E1": "TF-IDF + logistic regression", "E2": "TF-IDF + linear SVM", "E3": "BiLSTM", "E4": "RoBERTa",
         "E6": "DistilBERT", "E8": "DistilRoBERTa", "E9": "Equal average", "E10": "Stack on logits", "E11": "Stack on probabilities (ProStack-MH)"}
NEURAL = ("E3", "E4", "E6", "E8")
BOOTSTRAP = {"resamples": 10000, "seed": 20261230}
SHORTCUT = re.compile(r"\b(?:anxiety|anxious|depression|depressed|depressive)\b", re.I)


def pairs_of(rows):
    out = [(clean_text(r.title), clean_text(r.body)) for r in rows]
    if any(not t or not b for t, b in out):
        raise ContractError("A field became empty after sanitization; stop")
    return out


def load_test(data_dir, train_val_rows):
    """Pinned test file; same filter and near-duplicate rule as CP-02."""
    pin = real.PINS["test"]; payload = (Path(data_dir) / pin[0]).read_bytes()
    real._verify_payload(payload, pin)
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(reader.fieldnames or ()) != real.SCHEMA:
        raise ContractError("Unexpected test schema")
    rows, seen, n = [], {r.key for r in train_val_rows}, 0
    for row in reader:
        n += 1
        if None in row or any(not isinstance(row[k], str) or not row[k].strip() for k in real.SCHEMA):
            raise ContractError("Malformed test row")
        if row["ID"] in seen or real.LABEL_IDS.get(row["class_name"]) != row["class_id"]:
            raise ContractError("Repeated ID or wrong label mapping in test")
        seen.add(row["ID"])
        if row["class_name"] in real.TARGET:
            rows.append(real.PrivateRow(row["ID"], row["title"], row["post"], real.TARGET[row["class_name"]], "test"))
    if n != pin[3] or Counter(r.label for r in rows) != {0: 248, 1: 248}:
        raise ContractError("Unexpected test counts")
    # Any near-duplicate link to training or validation posts would appear here.
    kept, audit = real._lexical_quarantine(list(train_val_rows) + rows)
    if audit["cross_split_shingle_pairs"] or audit["rows_removed"] or sum(r.split == "test" for r in kept) != 496:
        raise ContractError("Test posts overlap with training or validation posts")
    return sorted(rows, key=lambda r: r.key)


class Frozen:
    """All registered conditions with fixed weights. No method here fits on validation or test."""
    def __init__(self, cfg, pins, data, device):
        self.cfg, self.pins, self.data, self.device = cfg, pins, data, device
        self.state = Path(cfg["state_dir"]); self.seeds = cfg["seeds"]
        self.net = {c: cp06.BiLSTM(data.pairs["train"]) if c == "E3" else cp06.Transformer(c, cfg["models_dir"]) for c in NEURAL}
        self.meta = {}
        for s in self.seeds:
            d = cp07.load_seed(self.state, s); y = d["E4"]["oof"]["labels"]
            for cond, kind in (("E10", "logits"), ("E11", "probs")):
                lr = LogisticRegression(random_state=s, **cp07.META).fit(self._stack(d, "oof", kind), y)
                got = np.r_[lr.coef_[0], lr.intercept_]
                if np.abs(got - np.array(pins["meta"][f"{cond}-s{s}"])).max() > 1e-3:
                    raise ContractError("Combiner differs from the recorded CP-07 coefficients")
                self.meta[cond, s] = lr
        with threadpool_limits(limits=4):
            self.vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True, norm="l2", lowercase=True,
                                       token_pattern=r"(?u)\b\w\w+\b")
            X = self.vec.fit_transform([t + "\n\n" + b for t, b in data.pairs["train"]]); y = data.y["train"]
            self.classic = {}
            for s in self.seeds:
                idx = cp06.balance(range(len(y)), y, s)
                self.classic["E1", s] = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=s).fit(X[idx], y[idx])
                self.classic["E2", s] = LinearSVC(C=1.0, random_state=s).fit(X[idx], y[idx])

    @staticmethod
    def _stack(d, part, kind):
        return np.hstack([d[b][part][kind].astype(np.float64) for b in ("E4", "E8")])

    def logits(self, conds, pairs):
        out = {}
        for c in conds:
            seqs, _ = self.net[c].encode(pairs)
            for s in self.seeds:
                f = self.state / "jobs" / f"{c}-s{s}-final" / "model.safetensors"
                if cp06.sha256_file(f) != self.pins["weights"][f"{c}-s{s}"]:
                    raise ContractError(f"{c} seed {s}: weights differ from the recorded CP-06 hash")
                model = self.net[c].build(); model.load_state_dict(load_file(str(f)), strict=True)
                out[c, s] = cp06.predict(self.net[c], model.to(self.device), seqs, self.device)
                del model
        return out

    def combine(self, z, s):
        """Depression scores for the ensembles, from both branches' logits."""
        p = {b: cp06.softmax(z[b, s]) for b in ("E4", "E8")}
        return {"E9": (p["E4"][:, 1] + p["E8"][:, 1]) / 2,
                "E10": self.meta["E10", s].predict_proba(np.hstack([z[b, s].astype(np.float64) for b in ("E4", "E8")]))[:, 1],
                "E11": self.meta["E11", s].predict_proba(np.hstack([p["E4"], p["E8"]]))[:, 1]}

    def score(self, pairs):
        """{condition, seed: (prediction, score, kind)}; the decision rule is fixed, ties go to anxiety."""
        z = self.logits(NEURAL, pairs); X = self.vec.transform([t + "\n\n" + b for t, b in pairs]); out = {}
        for s in self.seeds:
            p = {c: cp06.softmax(z[c, s])[:, 1] for c in NEURAL}; p.update(self.combine(z, s))
            p["E1"] = self.classic["E1", s].predict_proba(X)[:, 1]
            for c, v in p.items():
                out[c, s] = ((v > 0.5).astype(int), v, "probability")
            m = self.classic["E2", s].decision_function(X); out["E2", s] = ((m > 0).astype(int), m, "margin")
        return out, z

    def check_validation(self):
        y = self.data.y["val"]; res, z = self.score(self.data.pairs["val"])
        for c in NEURAL:
            for s in self.seeds:
                with np.load(self.state / "private" / f"{c}-s{s}-final-val.npz", allow_pickle=False) as old:
                    same = np.array_equal(old["keys"], self.data.keys["val"])
                    gap = float(np.abs(old["logits"] - z[c, s]).max()) if same else None
                    flips = int((old["logits"].argmax(1) != z[c, s].argmax(1)).sum()) if same else None
                if not same or gap > 0.05 or flips:
                    raise ContractError(f"{c} seed {s}: saved validation predictions not reproduced (gap {gap}, flips {flips})")
        for (c, s), (pred, _, _) in res.items():
            want = self.pins["val_accuracy"].get(f"{c}-s{s}"); got = float((pred == y).mean())
            if want is not None and abs(got - want) > (0.0041 if c in ("E1", "E2") else 1e-9):
                raise ContractError(f"{c} seed {s}: validation accuracy {got:.4f} instead of {want:.4f}")
        print("Frozen models reproduce their recorded validation results; opening the test split", flush=True)


def _macro_f1(h0, h1, n=248):
    wrong = 2 * n - h0 - h1
    return (2 * h0 / (2 * h0 + wrong) + 2 * h1 / (2 * h1 + wrong)) / 2


def bootstrap(y, a, b):
    """Paired, class-stratified resampling of posts. a, b: predictions per seed. Same posts for both models and all seeds."""
    rng = np.random.default_rng(BOOTSTRAP["seed"]); B = BOOTSTRAP["resamples"]
    groups = [np.flatnonzero(y == c) for c in (0, 1)]; n = len(groups[0])
    if n != len(groups[1]):
        raise ContractError("Equal class supports expected")
    draws = [g[rng.integers(0, n, (B, n))] for g in groups]
    def delta(p, q, d0, d1):
        f = lambda r: _macro_f1((r[d0] == 0).sum(-1), (r[d1] == 1).sum(-1), n)
        return f(p) - f(q)
    reps = np.mean([delta(p, q, *draws) for p, q in zip(a, b)], axis=0)
    point = float(np.mean([delta(p, q, *groups) for p, q in zip(a, b)]))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"point_delta": point, "ci95_percentile": [float(lo), float(hi)], **BOOTSTRAP, "unit": "post, stratified by class (248 each)",
            "conditional_on": "the three trained seeds; authors are not modelled"}


def _agg(v):
    return {"mean": float(np.mean(v)), "sample_sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "by_seed": [float(x) for x in v]}


def evaluate(frozen, test_rows, private_dir):
    y = np.array([r.label for r in test_rows]); pairs = pairs_of(test_rows); seeds = frozen.seeds
    res, z = frozen.score(pairs)
    private = Path(private_dir); private.mkdir(parents=True, exist_ok=True)
    np.savez(private / "test-scores.npz", keys=np.array([r.key for r in test_rows]), labels=y, **{f"{c}-s{s}": v[1] for (c, s), v in res.items()})

    masked = [(SHORTCUT.sub("[REDACTED]", t), SHORTCUT.sub("[REDACTED]", b)) for t, b in pairs]
    hit = np.array([m != p for m, p in zip(masked, pairs)])
    zm = frozen.logits(("E4", "E8"), masked)
    short = {s: (frozen.combine(zm, s)["E11"] > 0.5).astype(int) for s in seeds}
    f1 = lambda p: _macro_f1(int(((p == 0) & (y == 0)).sum()), int(((p == 1) & (y == 1)).sum()))

    cond, summary = {}, {}
    for c in NAMES:
        cond[c] = []
        for s in seeds:
            pred, score, kind = res[c, s]
            r = {"seed": s, "metrics": binary_summary(y.tolist(), pred.tolist(), score.tolist(), score_kind=kind)}
            if kind == "probability": r["calibration"] = cp07._calibration(y, score)
            cond[c].append(r)
        summary[c] = {"name": NAMES[c], **{m: _agg([r["metrics"][m] for r in cond[c]]) for m in
                      ("accuracy", "macro_precision", "macro_recall", "macro_f1", "depression_positive_f1", "macro_roc_auc", "macro_average_precision", "mcc", "cohen_kappa", "macro_jaccard")}}
        if c != "E2":
            summary[c]["brier"] = _agg([r["metrics"]["brier_depression_probability"] for r in cond[c]])
            summary[c]["ece_10_bins"] = _agg([r["calibration"]["ece_10_bins"] for r in cond[c]])
        summary[c]["e11_minus_this_macro_f1"] = _agg([f1(res["E11", s][0]) - f1(res[c, s][0]) for s in seeds])
    dis = []
    for s in seeds:
        a, b, e = (res[c, s][0] for c in ("E4", "E8", "E11")); d = a != b
        dis.append({"seed": s, "posts": int(d.sum()), "both_wrong": int(((a != y) & (b != y)).sum()), "stack_correct_when_branches_disagree": int((d & (e == y)).sum()),
                    "e11_fixed_vs_e4": int(((e == y) & (a != y)).sum()), "e11_broke_vs_e4": int(((e != y) & (a == y)).sum())})
    trunc = {c: {str(k): float(frozen.net[c].encode(pairs)[1][y == k].mean()) for k in (0, 1)} for c in NEURAL}
    return {"checkpoint": "CP-08 final test", "dataset": "Dataset A (alternative benchmark)", "split": "test, 496 posts (248 per class)",
            "seeds": list(seeds), "primary_endpoint": "macro F1", "primary_comparison": {"E11_minus_E4": bootstrap(y, [res["E11", s][0] for s in seeds], [res["E4", s][0] for s in seeds])},
            "summary": summary, "conditions": cond, "branch_disagreement": dis,
            "shortcut_sensitivity": {"condition": "E11", "words": ["anxiety", "anxious", "depression", "depressed", "depressive"], "replacement": "[REDACTED]",
                                     "affected_posts": int(hit.sum()), "affected_by_class": {str(k): int(hit[y == k].sum()) for k in (0, 1)},
                                     "macro_f1_original": _agg([f1(res["E11", s][0]) for s in seeds]), "macro_f1_masked": _agg([f1(short[s]) for s in seeds]),
                                     "macro_f1_change": _agg([f1(short[s]) - f1(res["E11", s][0]) for s in seeds]),
                                     "predictions_changed": [int((short[s] != res["E11", s][0]).sum()) for s in seeds]},
            "truncation_rate": trunc, "not_run": cp06.NOT_RUN, "runtime": cp06.runtime(frozen.device),
            "notice": "Single registered test evaluation. Not comparable to the paper's scores (different data), no author-disjoint guarantee, forum categories rather than diagnoses, dataset license unverified."}


def run(cfg, pins):
    device = cp06.get_device(cfg)
    if Path(cfg["results_file"]).exists():
        raise ContractError("A test result already exists; the test is scored once")
    data = cp06.Data({"data": "real", "data_dir": cfg["data_dir"]})
    frozen = Frozen(cfg, pins, data, device)
    frozen.check_validation()
    report = evaluate(frozen, load_test(cfg["data_dir"], data.rows["train"] + data.rows["val"]), cfg["private_dir"])
    cp06.write_json(cfg["results_file"], report)
    return report


def show(r):
    f = lambda m: f"{100 * m['mean']:.2f}" + (f" +/- {100 * m['sample_sd']:.2f}" if m["sample_sd"] is not None else "")
    print(f"\n{'TEST, 496 posts':<38}{'Accuracy %':<17}{'Macro F1 %':<17}{'ROC-AUC %':<17}{'ECE':<8}E11 minus this, F1 points")
    for c, s in r["summary"].items():
        print(f"{s['name']:<38}{f(s['accuracy']):<17}{f(s['macro_f1']):<17}{f(s['macro_roc_auc']):<17}{(format(s['ece_10_bins']['mean'], '.4f') if 'ece_10_bins' in s else '-'):<8}{100 * s['e11_minus_this_macro_f1']['mean']:+.2f}")
    p = r["primary_comparison"]["E11_minus_E4"]
    print(f"\nPrimary: E11 minus E4 macro F1 = {100 * p['point_delta']:+.2f} points, 95% interval {100 * p['ci95_percentile'][0]:+.2f} to {100 * p['ci95_percentile'][1]:+.2f}")
    q = r["shortcut_sensitivity"]
    print(f"Shortcut check: {q['affected_posts']} posts affected; E11 macro F1 {f(q['macro_f1_original'])} -> {f(q['macro_f1_masked'])}")
    print("Branch disagreement:", r["branch_disagreement"])
