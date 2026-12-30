"""Exercise registered E1/E2 CPU model fitting ONLY on built-in fictional fixtures.

No file/data arguments, dataset loader, network calls, model serialization, test
evaluation or real research metric. CP-04 fail-closed scope remains unchanged.
"""
from collections import Counter
import json
from importlib.metadata import version
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .config import ContractConfig, ContractError
from .data import prepare_fixture, balance_fit
from .fixtures import fixture_csv
from .preprocessing import TextPair, prepare_pair
from .cp06_metrics import binary_summary


def _fictional_fixtures():
    """Independent fantasy inventory text. Category labels are arbitrary toy assignments."""
    fixtures = []
    colors = {0: ("copper", "amber", "bronze"), 1: ("silver", "violet", "pearl")}
    objects = ("lantern", "ribbon", "compass", "mirror", "key", "cup", "map", "coin", "bell")
    for split in ("train", "val", "test"):
        rows = []
        for label, source, sid in ((0, "anxiety", "1"), (1, "depression", "3")):
            size = (8 if label == 0 else 9) if split == "train" else 2
            for i in range(size):
                marker = f"{split}fixture{label}item{i}"
                a, b, c = colors[label]
                # No source posts; unique interleaved markers avoid accidental five-shingle matches.
                title = f"{a} {objects[i]} {marker}"
                body = f"catalogue {marker} {b} object {objects[i]} {marker} {c} shelf"
                rows.append((f"synthetic-{marker}", title, body, source, sid))
        fixtures.append(fixture_csv(split, rows))
    return tuple(fixtures)


def _text(record):
    pair = prepare_pair(TextPair(record.title, record.body))
    if not pair.title or not pair.body:
        raise ContractError("Both fields are required for this registered benchmark contract")
    return pair.title + "\n\n" + pair.body


def _prepare():
    return prepare_fixture(ContractConfig(), _fictional_fixtures())


def _design_matrices(seed):
    """Fixed built-in fixtures only. Return no test matrix and fit nothing on validation."""
    cfg = ContractConfig()
    if seed not in cfg.seeds or type(seed) is not int:
        raise ContractError("Only registered seeds permitted")
    prepared = _prepare()
    train = sorted((r for r in prepared.records if r.split == "train"), key=lambda r:r.key)
    val = sorted((r for r in prepared.records if r.split == "val"), key=lambda r:r.key)
    if not train or not val:
        raise ContractError("Missing training or validation fixture rows")
    index = {r.key:i for i,r in enumerate(train)}
    if len(index) != len(train) or set(index) & {r.key for r in val}:
        raise ContractError("Duplicate or overlapping train/validation keys")
    fit_ids = balance_fit(prepared, tuple(index), seed)
    vectorizer = TfidfVectorizer(
        ngram_range=(1,2), max_features=50000, sublinear_tf=True, norm="l2",
        lowercase=True, token_pattern=r"(?u)\b\w\w+\b",
    )
    start = perf_counter()
    unique_x = vectorizer.fit_transform([_text(r) for r in train])
    fit_idx = [index[k] for k in fit_ids]
    x_fit = unique_x[fit_idx]
    y_fit = [train[i].label for i in fit_idx]
    x_val = vectorizer.transform([_text(r) for r in val])
    y_val = [r.label for r in val]
    elapsed = perf_counter() - start
    if set(Counter(y_fit)) != {0,1} or len(set(Counter(y_fit).values())) != 1:
        raise ContractError("Fit-only balance invariant failed")
    return vectorizer, x_fit, y_fit, x_val, y_val, {
        "unique_train_rows": len(train), "balanced_train_presentations": len(fit_idx),
        "balanced_train_support": {str(k):int(v) for k,v in sorted(Counter(y_fit).items())},
        "validation_rows": len(val), "test_rows_scored": 0,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "vectorization_seconds": elapsed,
    }


def run_synthetic_baselines():
    """Run two registered classical estimator types, three seeds, synthetic validation only."""
    results = []
    for seed in ContractConfig().seeds:
        vec, xfit, yfit, xval, yval, data = _design_matrices(seed)
        candidates = (
            ("E1", LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=2000, random_state=seed), "probability"),
            ("E2", LinearSVC(C=1.0, random_state=seed), "margin"),
        )
        for condition, model, kind in candidates:
            start = perf_counter()
            model.fit(xfit,yfit)
            fit_elapsed = perf_counter()-start
            if model.classes_.tolist() != [0,1]:
                raise ContractError("Estimator class order differs from registered labels")
            start = perf_counter()
            predictions = model.predict(xval)
            if kind == "probability":
                probs = model.predict_proba(xval)
                if probs.shape != (len(yval),2) or any(
                    abs(float(row.sum())-1) > 1e-8 or min(row) < 0 or max(row) > 1
                    for row in probs
                ):
                    raise ContractError("Invalid LR probability matrix")
                scores = probs[:,1]
            else:
                scores = model.decision_function(xval)
            inference_elapsed = perf_counter()-start
            results.append({
                "condition":condition, "seed":seed, "split":"fictional_validation_only",
                "fixture":data, "fit_seconds":fit_elapsed, "inference_seconds":inference_elapsed,
                "synthetic_diagnostics":binary_summary(yval,predictions,scores,score_kind=kind),
            })
    return {
        "checkpoint":"CP-06 synthetic baseline implementation",
        "status":"synthetic_baseline_execution_passed",
        "notice":"Invented non-personal fantasy inventory only; diagnostic metrics are NOT Dataset A performance or clinical evidence.",
        "data_rights_status":"unverified", "real_dataset_accessed":False, "real_training_runs":0,
        "research_metrics":None, "gpu_required":False, "test_scored":False,
        "synthetic_fit_count":len(results),
        "packages":{name:version(name) for name in ("scikit-learn","numpy","scipy","joblib","threadpoolctl")},
        "runs":results,
    }


def main():
    import sys
    if len(sys.argv) != 1:
        raise SystemExit("This CP-06 implementation accepts no input paths or arguments.")
    print(json.dumps(run_synthetic_baselines(),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
