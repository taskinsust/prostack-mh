"""Binary metric contract for CP-06. Numeric inputs only; no corpus IO."""
from math import isfinite
from numbers import Real, Integral

from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    cohen_kappa_score, confusion_matrix, f1_score, jaccard_score,
    matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
)

from .config import ContractError, LABEL_ORDER


def binary_summary(truth, prediction, positive_scores, *, score_kind):
    """Use actual probability (LR) or signed margin (SVM); never hard labels for ranking."""
    y, pred, score = list(truth), list(prediction), list(positive_scores)
    if not y or not (len(y) == len(pred) == len(score)):
        raise ContractError("Truth, prediction and scores must be aligned and nonempty")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v not in (0, 1)
           for v in y + pred) or set(y) != {0, 1}:
        raise ContractError("Binary labels require both true classes and fixed 0/1 order")
    if score_kind not in ("probability", "margin"):
        raise ContractError("Explicit score kind required")
    if any(isinstance(v, bool) or not isinstance(v, Real) for v in score):
        raise ContractError("Scores must be numeric")
    try:
        score = [float(v) for v in score]
    except (OverflowError, ValueError) as exc:
        raise ContractError("Score conversion failed") from exc
    if not all(isfinite(v) for v in score):
        raise ContractError("Scores must be finite")
    if score_kind == "probability" and any(not 0 <= v <= 1 for v in score):
        raise ContractError("Probability outside [0,1]")
    p, r, f, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y, pred, labels=[0, 1])
    per_class = {}
    for i, label in enumerate(LABEL_ORDER):
        one_vs_rest = [int(v == i) for v in y]
        ranking = score if i == 1 else (
            [1-v for v in score] if score_kind == "probability" else [-v for v in score]
        )
        per_class[label] = {
            "support": int(support[i]),
            "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
            "roc_auc": float(roc_auc_score(one_vs_rest, ranking)),
            "average_precision": float(average_precision_score(one_vs_rest, ranking)),
            "specificity": float(cm[1-i, 1-i] / support[1-i]),
        }
    return {
        "n": len(y), "label_order": list(LABEL_ORDER), "score_kind": score_kind,
        "confusion_matrix_true_rows_predicted_columns": cm.tolist(),
        "accuracy": float(accuracy_score(y, pred)),
        "per_class": per_class,
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "macro_roc_auc": sum(v["roc_auc"] for v in per_class.values()) / 2,
        "macro_average_precision": sum(v["average_precision"] for v in per_class.values()) / 2,
        "depression_positive_f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "cohen_kappa": float(cohen_kappa_score(y, pred)),
        "macro_jaccard": float(jaccard_score(y, pred, labels=[0,1], average="macro", zero_division=0)),
        "depression_positive_jaccard": float(jaccard_score(y, pred, pos_label=1, zero_division=0)),
        "brier_depression_probability": float(brier_score_loss(y, score)) if score_kind == "probability" else None,
    }
