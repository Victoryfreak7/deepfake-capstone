from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class EvaluationMetrics:
    accuracy: float
    roc_auc: float
    precision: float
    recall: float
    specificity: float
    f1: float
    threshold: float
    ece: float
    confusion_matrix: List[List[int]]
    support_real: int
    support_fake: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform confidence bins."""
    if len(y_true) == 0:
        return 0.0
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    criterion: str = "f1",
) -> float:
    """
    Choose decision threshold strictly on validation predictions.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5

    candidates = np.linspace(0.10, 0.90, 81)
    best_thr = 0.5
    best_score = -1.0

    for thr in candidates:
        y_pred = (y_prob >= thr).astype(np.int32)
        if criterion == "youden":
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            sens = tp / max(tp + fn, 1)
            spec = tn / max(tn + fp, 1)
            score = sens + spec - 1.0
        else:
            score = float(f1_score(y_true, y_pred, zero_division=0))

        # Tie-break toward 0.5 for stability
        if score > best_score + 1e-9 or (abs(score - best_score) <= 1e-9 and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_score = score
            best_thr = float(thr)

    return round(best_thr, 4)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> EvaluationMetrics:
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (y_prob_arr >= threshold).astype(np.int32)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    specificity = float(tn / max(tn + fp, 1))

    try:
        auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    except ValueError:
        auc = 0.0

    return EvaluationMetrics(
        accuracy=float(accuracy_score(y_true_arr, y_pred)),
        roc_auc=auc,
        precision=float(precision_score(y_true_arr, y_pred, zero_division=0)),
        recall=float(recall_score(y_true_arr, y_pred, zero_division=0)),
        specificity=specificity,
        f1=float(f1_score(y_true_arr, y_pred, zero_division=0)),
        threshold=float(threshold),
        ece=compute_ece(y_true_arr, y_prob_arr),
        confusion_matrix=[[tn, fp], [fn, tp]],
        support_real=int((y_true_arr == 0).sum()),
        support_fake=int((y_true_arr == 1).sum()),
    )


def summarize_reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> List[Dict[str, float]]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, float]] = []
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (y_prob >= lo) & (y_prob <= hi if idx == n_bins - 1 else y_prob < hi)
        count = int(mask.sum())
        bins.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "count": count,
                "mean_confidence": float(y_prob[mask].mean()) if count else (lo + hi) / 2.0,
                "empirical_accuracy": float(y_true[mask].mean()) if count else 0.0,
            }
        )
    return bins


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -50.0, 50.0)))
