from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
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


def compute_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Precision-Recall AUC (Average Precision); returns 0.0 when single-class or empty."""
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_true_arr) == 0 or len(np.unique(y_true_arr)) < 2:
        return 0.0
    return float(average_precision_score(y_true_arr, y_prob_arr))


def select_threshold_for_target_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 0.95,
) -> Dict[str, float | bool]:
    """
    Choose the HIGHEST validation threshold achieving fake recall >= target_recall
    (minimizing false-positive rate at fixed recall).
    """
    if not (0.0 < target_recall <= 1.0):
        raise ValueError("target_recall must be in (0.0, 1.0].")
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_true_arr) == 0 or len(np.unique(y_true_arr)) < 2:
        return {
            "threshold": 0.5,
            "target_recall": float(target_recall),
            "achieved_recall": 0.0,
            "achieved_fpr": 0.0,
            "achieved_specificity": 0.0,
            "target_met": False,
        }

    # Exact unique fake scores are the tightest thresholds where recall drops.
    fake_scores = np.sort(np.unique(y_prob_arr[y_true_arr == 1]))
    grid = np.unique(np.concatenate([np.array([0.0]), fake_scores]))
    best: Dict[str, float | bool] | None = None
    for thr in reversed(grid):
        y_pred = (y_prob_arr >= thr).astype(np.int32)
        tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()]
        rec = tp / max(tp + fn, 1)
        if rec + 1e-12 >= target_recall:
            spec = tn / max(tn + fp, 1)
            fpr = fp / max(fp + tn, 1)
            best = {
                "threshold": round(float(thr), 6),
                "target_recall": float(target_recall),
                "achieved_recall": float(rec),
                "achieved_fpr": float(fpr),
                "achieved_specificity": float(spec),
                "target_met": True,
            }
            break

    if best is None:
        return {
            "threshold": 0.0,
            "target_recall": float(target_recall),
            "achieved_recall": 1.0,
            "achieved_fpr": 1.0,
            "achieved_specificity": 0.0,
            "target_met": False,
        }
    return best


def bootstrap_stratified_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_resamples: int = 2000,
    seed: int = 42,
    ci: float = 0.95,
) -> Dict[str, Dict[str, float]]:
    """
    Compute stratified bootstrap confidence intervals preserving real/fake counts.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    real_idx = np.flatnonzero(y_true_arr == 0)
    fake_idx = np.flatnonzero(y_true_arr == 1)
    if len(real_idx) == 0 or len(fake_idx) == 0 or n_resamples < 1:
        return {}

    rng = np.random.default_rng(seed)
    alpha = (1.0 - ci) / 2.0
    lo_q, hi_q = alpha * 100.0, (1.0 - alpha) * 100.0

    keys = ("roc_auc", "pr_auc", "f1", "specificity", "fpr", "recall", "accuracy")
    samples: Dict[str, List[float]] = {k: [] for k in keys}

    for _ in range(n_resamples):
        r_draw = rng.choice(real_idx, size=len(real_idx), replace=True)
        f_draw = rng.choice(fake_idx, size=len(fake_idx), replace=True)
        idx = np.concatenate([r_draw, f_draw])
        yt = y_true_arr[idx]
        yp = y_prob_arr[idx]
        pred = (yp >= threshold).astype(np.int32)

        tn = int(((yt == 0) & (pred == 0)).sum())
        fp = int(((yt == 0) & (pred == 1)).sum())
        fn = int(((yt == 1) & (pred == 0)).sum())
        tp = int(((yt == 1) & (pred == 1)).sum())

        samples["roc_auc"].append(float(roc_auc_score(yt, yp)))
        samples["pr_auc"].append(float(average_precision_score(yt, yp)))
        samples["accuracy"].append(float((tp + tn) / max(len(yt), 1)))
        rec = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        samples["recall"].append(float(rec))
        samples["specificity"].append(float(spec))
        samples["fpr"].append(float(fp / max(fp + tn, 1)))
        prec = tp / max(tp + fp, 1)
        samples["f1"].append(float((2.0 * prec * rec) / max(prec + rec, 1e-12)) if (prec + rec) > 0 else 0.0)

    point_m = compute_classification_metrics(y_true_arr, y_prob_arr, threshold=threshold)
    point_map = {
        "roc_auc": point_m.roc_auc,
        "pr_auc": compute_pr_auc(y_true_arr, y_prob_arr),
        "f1": point_m.f1,
        "specificity": point_m.specificity,
        "fpr": 1.0 - point_m.specificity,
        "recall": point_m.recall,
        "accuracy": point_m.accuracy,
    }
    return {
        k: {
            "point": float(point_map[k]),
            "low": float(np.percentile(samples[k], lo_q)),
            "high": float(np.percentile(samples[k], hi_q)),
            "n_resamples": int(n_resamples),
            "ci": float(ci),
        }
        for k in keys
    }


KNOWN_MANIPULATION_TAGS = (
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
    "FaceShifter",
    "Celeb-synthesis",
    "Celeb-real",
    "YouTube-real",
    "original_sequences",
)


def infer_manipulation_type(video_path: str, label: int) -> str:
    """Infer manipulation category from dataset folder structure without exposing full paths."""
    parts = Path(video_path).parts
    for tag in KNOWN_MANIPULATION_TAGS:
        if tag in parts:
            return "original" if tag == "original_sequences" else tag
    return "real" if int(label) == 0 else "fake"


def _metrics_with_pr_and_fpr(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, object]:
    m = compute_classification_metrics(y_true, y_prob, threshold=threshold).to_dict()
    m["pr_auc"] = compute_pr_auc(y_true, y_prob)
    m["fpr"] = float(1.0 - float(m["specificity"]))
    return m


def compute_system_level_report(
    records: Sequence[Dict[str, object]],
    threshold_f1: float,
    threshold_recall_target: float,
    target_recall: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Compute full system-level evaluation report from per-video records:
      each record has keys {label: int, status: "ok"|"no_face"|"error", prob: float|None, manipulation_type: str}.
    Never silently drops no_face/error records.
    """
    total = len(records)
    scored = [r for r in records if r.get("status") == "ok" and r.get("prob") is not None]
    no_face_count = sum(1 for r in records if r.get("status") == "no_face")
    error_count = sum(1 for r in records if r.get("status") not in {"ok", "no_face"})

    y_true = np.array([int(r["label"]) for r in scored], dtype=np.int32)
    y_prob = np.array([float(r["prob"]) for r in scored], dtype=np.float64)

    metrics_f1 = _metrics_with_pr_and_fpr(y_true, y_prob, threshold=threshold_f1) if len(scored) else {}
    metrics_rec = _metrics_with_pr_and_fpr(y_true, y_prob, threshold=threshold_recall_target) if len(scored) else {}
    ci_f1 = bootstrap_stratified_ci(y_true, y_prob, threshold=threshold_f1, n_resamples=n_bootstrap, seed=seed)
    ci_rec = bootstrap_stratified_ci(
        y_true, y_prob, threshold=threshold_recall_target, n_resamples=n_bootstrap, seed=seed
    )

    # Per-manipulation-type breakdown comparing each fake subset against ALL scored real clips.
    real_scored = [r for r in scored if int(r["label"]) == 0]
    fake_types = sorted({str(r.get("manipulation_type") or "fake") for r in scored if int(r["label"]) == 1})
    per_manip: Dict[str, Dict[str, object]] = {}
    for mtype in fake_types:
        m_total = sum(1 for r in records if int(r["label"]) == 1 and str(r.get("manipulation_type") or "fake") == mtype)
        m_scored = [r for r in scored if int(r["label"]) == 1 and str(r.get("manipulation_type") or "fake") == mtype]
        m_no_face = sum(
            1
            for r in records
            if int(r["label"]) == 1
            and str(r.get("manipulation_type") or "fake") == mtype
            and r.get("status") == "no_face"
        )
        if m_scored and real_scored:
            comb_y = np.array([0] * len(real_scored) + [1] * len(m_scored), dtype=np.int32)
            comb_p = np.array([float(r["prob"]) for r in real_scored + m_scored], dtype=np.float64)
            per_manip[mtype] = {
                "total_fake_videos": m_total,
                "scored_fake_videos": len(m_scored),
                "no_face_fake_videos": m_no_face,
                "roc_auc": float(roc_auc_score(comb_y, comb_p)),
                "pr_auc": compute_pr_auc(comb_y, comb_p),
                "recall_at_f1_thr": float(recall_score(comb_y, (comb_p >= threshold_f1).astype(np.int32), zero_division=0)),
                "recall_at_target_thr": float(
                    recall_score(comb_y, (comb_p >= threshold_recall_target).astype(np.int32), zero_division=0)
                ),
            }
        else:
            per_manip[mtype] = {
                "total_fake_videos": m_total,
                "scored_fake_videos": len(m_scored),
                "no_face_fake_videos": m_no_face,
                "roc_auc": None,
                "pr_auc": None,
                "recall_at_f1_thr": None,
                "recall_at_target_thr": None,
            }

    return {
        "metrics_scope": "conditional_on_scored_videos",
        "total_videos": total,
        "scored_videos": len(scored),
        "no_face_count": no_face_count,
        "decode_error_count": error_count,
        "coverage_rate": float(len(scored) / max(total, 1)),
        "no_face_rate": float(no_face_count / max(total, 1)),
        "target_recall": float(target_recall),
        "threshold_f1": float(threshold_f1),
        "threshold_recall_target": float(threshold_recall_target),
        "metrics_at_f1_threshold": metrics_f1,
        "metrics_at_recall_target": metrics_rec,
        "bootstrap_95_ci_at_f1_threshold": ci_f1,
        "bootstrap_95_ci_at_recall_target": ci_rec,
        "per_manipulation_type": per_manip,
    }
