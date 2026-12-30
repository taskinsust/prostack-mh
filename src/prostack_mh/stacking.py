"""OOF and binary stack contracts. No trained model, fitting or network API."""
from dataclasses import dataclass
import math
from typing import Protocol

from .config import BRANCHES, LABEL_ORDER, ContractConfig, ContractError, UnsupportedMode
from .data import Fold, PreparedFixture, validate_folds
from .preprocessing import TextPair


def _finite(values, length):
    if not isinstance(values, (tuple, list)) or len(values) != length or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ContractError("Non-finite or incorrectly shaped numeric vector")
    return tuple(float(v) for v in values)


def probabilities(values):
    p = _finite(values, 2)
    if any(not 0 <= v <= 1 for v in p) or abs(sum(p) - 1.0) > 1e-6:
        raise ContractError("Invalid two-class probability vector")
    return p


def softmax(logits):
    z = _finite(logits, 2)
    exp = [math.exp(v - max(z)) for v in z]
    return probabilities(tuple(v / sum(exp) for v in exp))


@dataclass(frozen=True)
class BranchPrediction:
    branch: str
    logits: tuple[float, float]
    probs: tuple[float, float]
    label_order: tuple[str, str] = LABEL_ORDER
    mode: str = "synthetic_contract"

    def __post_init__(self):
        if self.branch not in BRANCHES or self.label_order != LABEL_ORDER or self.mode != "synthetic_contract":
            raise ContractError("Wrong branch, class order or execution mode")
        p, ref = probabilities(self.probs), softmax(self.logits)
        if any(abs(x - y) > 1e-6 for x, y in zip(p, ref)):
            raise ContractError("Probabilities do not match logits")
        object.__setattr__(self, "probs", p)
        object.__setattr__(self, "logits", _finite(self.logits, 2))


class BaseModelPort(Protocol):
    def predict(self, pair: TextPair, config: ContractConfig) -> BranchPrediction: ...


def stack_features(roberta: BranchPrediction, distilroberta: BranchPrediction):
    if (type(roberta) is not BranchPrediction or type(distilroberta) is not BranchPrediction or
            roberta.branch != "roberta" or distilroberta.branch != "distilroberta"):
        raise ContractError("Branch order must be RoBERTa then DistilRoBERTa")
    return probabilities(roberta.probs) + probabilities(distilroberta.probs)


@dataclass(frozen=True)
class OOFRow:
    key: str
    label: int
    fold: int
    prediction: BranchPrediction


@dataclass(frozen=True)
class OOFMatrix:
    keys: tuple[str, ...]
    labels: tuple[int, ...]
    probabilities: tuple[tuple[float, ...], ...]
    logits: tuple[tuple[float, ...], ...]


def assemble_oof(prepared: PreparedFixture, folds: tuple[Fold, ...], rows: tuple[OOFRow, ...], config: ContractConfig) -> OOFMatrix:
    if type(config) is not ContractConfig or type(prepared) is not PreparedFixture:
        raise UnsupportedMode("Synthetic contracts only")
    validate_folds(prepared, folds, config.fold_count)
    labels = {r.key: r.label for r in prepared.records if r.split == "train"}
    expected = {key: fold.index for fold in folds for key in fold.oof_ids}
    seen = {}
    for row in rows:
        if type(row) is not OOFRow or type(row.prediction) is not BranchPrediction:
            raise ContractError("Invalid OOF row")
        if (type(row.label) is not int or type(row.fold) is not int or row.key not in labels or
                row.label != labels[row.key] or row.fold != expected[row.key]):
            raise ContractError("Foreign record, incorrect label or incorrect OOF fold")
        slot = (row.key, row.prediction.branch)
        if slot in seen:
            raise ContractError("Repeated branch prediction for OOF record")
        seen[slot] = row.prediction
    if set(seen) != {(key, branch) for key in labels for branch in BRANCHES}:
        raise ContractError("Incomplete OOF coverage")
    keys = tuple(sorted(labels))
    matrix, logits = [], []
    for key in keys:
        r, d = (seen[key, b] for b in BRANCHES)
        matrix.append(stack_features(r, d))
        logits.append(_finite(r.logits, 2) + _finite(d.logits, 2))
    return OOFMatrix(keys, tuple(labels[k] for k in keys), tuple(matrix), tuple(logits))


@dataclass(frozen=True)
class ToyMetaCoefficients:
    """Hand-authored numeric test coefficients, not trained LR parameters."""
    weights: tuple[float, float, float, float]
    intercept: float
    provenance: str = "synthetic-hand-authored"

    def __post_init__(self):
        object.__setattr__(self, "weights", _finite(self.weights, 4))
        _finite((self.intercept,), 1)
        if self.provenance != "synthetic-hand-authored":
            raise UnsupportedMode("No trained model bundle is supported in CP-04")

    def score(self, features):
        s = _finite(features, 4)
        probabilities(s[:2]); probabilities(s[2:])
        z = self.intercept + sum(w * x for w, x in zip(self.weights, s))
        if not math.isfinite(z):
            raise ContractError("Non-finite meta score")
        q = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
        return probabilities((1 - q, q))


def category_index(p):
    a, d = probabilities(p)
    return 1 if d > a else 0  # first argmax on tie


def synthetic_stack(meta: ToyMetaCoefficients | None, roberta: BranchPrediction, distilroberta: BranchPrediction):
    if type(meta) is not ToyMetaCoefficients:
        raise UnsupportedMode("No approved synthetic coefficients/model available; no fallback prediction")
    return meta.score(stack_features(roberta, distilroberta))
