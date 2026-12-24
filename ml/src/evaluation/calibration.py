from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_curve

from ml.src.evaluation.metrics import (
    compute_classification_metrics,
    compute_ece,
    logits_to_probs,
    summarize_reliability_bins,
)


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on validation logits by minimizing binary NLL."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.float64)
    if len(logits) == 0:
        return 1.0

    def _nll(log_t: np.ndarray) -> float:
        temp = float(np.exp(log_t[0]))
        scaled = np.clip(logits / temp, -50.0, 50.0)
        probs = 1.0 / (1.0 + np.exp(-scaled))
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)))

    res = minimize(_nll, x0=np.array([0.0]), bounds=[(-3.0, 3.0)], method="L-BFGS-B")
    return float(np.exp(res.x[0]))


def plot_reliability_diagram(
    y_true: np.ndarray,
    probs_before: np.ndarray,
    probs_after: np.ndarray,
    out_path: Path,
) -> None:
    bins_b = summarize_reliability_bins(y_true, probs_before, n_bins=10)
    bins_a = summarize_reliability_bins(y_true, probs_after, n_bins=10)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(
        [b["mean_confidence"] for b in bins_b if b["count"] > 0],
        [b["empirical_accuracy"] for b in bins_b if b["count"] > 0],
        marker="o",
        label=f"Before (ECE={compute_ece(y_true, probs_before):.4f})",
    )
    ax.plot(
        [b["mean_confidence"] for b in bins_a if b["count"] > 0],
        [b["empirical_accuracy"] for b in bins_a if b["count"] > 0],
        marker="s",
        label=f"After T-scaling (ECE={compute_ece(y_true, probs_after):.4f})",
    )
    ax.set_xlabel("Predicted Probability (Fake)")
    ax.set_ylabel("Empirical Fake Fraction")
    ax.set_title("Reliability Diagram (Test Split)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_and_confusion(
    y_true: np.ndarray,
    probs: np.ndarray,
    cm: list[list[int]],
    roc_path: Path,
    cm_path: Path,
) -> None:
    roc_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    if len(np.unique(y_true)) >= 2:
        fpr, tpr, _ = roc_curve(y_true, probs)
        ax.plot(fpr, tpr, label="Model ROC")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Test Split)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    arr = np.array(cm, dtype=np.int32)
    ax.imshow(arr, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Real", "Pred Fake"])
    ax.set_yticklabels(["True Real", "True Fake"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black")
    ax.set_title("Confusion Matrix (Test Split)")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)


def run_calibration_from_report(run_json_path: Path, results_dir: Path) -> Tuple[Dict[str, object], float]:
    data = json.loads(run_json_path.read_text(encoding="utf-8"))
    val_out = data.get("validation_outputs", {})
    test_out = data.get("test_outputs", {})

    val_logits = np.array(val_out.get("logits", []), dtype=np.float64)
    val_labels = np.array(val_out.get("labels", []), dtype=np.int32)
    test_logits = np.array(test_out.get("logits", []), dtype=np.float64)
    test_labels = np.array(test_out.get("labels", []), dtype=np.int32)
    threshold = float(data.get("threshold", 0.5))

    temperature = fit_temperature_scaling(val_logits, val_labels)
    probs_before = logits_to_probs(test_logits)
    probs_after = logits_to_probs(test_logits / temperature)

    ece_before = compute_ece(test_labels, probs_before)
    ece_after = compute_ece(test_labels, probs_after)
    metrics_after = compute_classification_metrics(test_labels, probs_after, threshold=threshold)

    results_dir.mkdir(parents=True, exist_ok=True)
    rel_plot = results_dir / "reliability_diagram.png"
    roc_plot = results_dir / "roc_curve.png"
    cm_plot = results_dir / "confusion_matrix.png"

    plot_reliability_diagram(test_labels, probs_before, probs_after, rel_plot)
    plot_roc_and_confusion(test_labels, probs_after, metrics_after.confusion_matrix, roc_plot, cm_plot)

    payload: Dict[str, object] = {
        "source_run_json": str(run_json_path),
        "fitted_on": "validation_only",
        "temperature": round(temperature, 6),
        "test_ece_before": round(ece_before, 6),
        "test_ece_after": round(ece_after, 6),
        "threshold": threshold,
        "test_metrics_after_scaling": metrics_after.to_dict(),
        "plots": {
            "reliability_diagram": str(rel_plot),
            "roc_curve": str(roc_plot),
            "confusion_matrix": str(cm_plot),
        },
    }
    (results_dir / "calibration.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, temperature


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit validation temperature scaling and plot calibration")
    parser.add_argument("--run-json", type=str, required=True, help="JSON output from train_vtt.py")
    parser.add_argument("--results-dir", type=str, default="ml/results")
    args = parser.parse_args()

    payload, _temp = run_calibration_from_report(Path(args.run_json), Path(args.results_dir))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
