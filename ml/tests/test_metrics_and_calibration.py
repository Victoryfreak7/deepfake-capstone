from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.src.evaluation.calibration import fit_temperature_scaling, run_calibration_from_report
from ml.src.evaluation.metrics import compute_classification_metrics, select_optimal_threshold


def test_threshold_selection_and_metrics() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    y_prob = np.array([0.1, 0.2, 0.6, 0.7, 0.85, 0.9], dtype=np.float64)
    thr = select_optimal_threshold(y_true, y_prob, criterion="f1")
    assert 0.6 < thr <= 0.7
    m = compute_classification_metrics(y_true, y_prob, threshold=thr)
    assert m.accuracy == 1.0
    assert m.specificity == 1.0
    assert m.recall == 1.0
    assert m.roc_auc == 1.0
    assert m.confusion_matrix == [[3, 0], [0, 3]]


def test_temperature_scaling_and_plots(tmp_path: Path) -> None:
    # Overconfident validation logits
    val_logits = np.array([-8.0, -6.0, -0.5, 0.5, 6.0, 8.0, -2.0, 2.0])
    val_labels = np.array([0, 0, 1, 0, 1, 1, 0, 1])

    t = fit_temperature_scaling(val_logits, val_labels)
    assert t > 1.0

    run_json = tmp_path / "run.json"
    run_json.write_text(
        json.dumps(
            {
                "threshold": 0.5,
                "validation_outputs": {
                    "logits": val_logits.tolist(),
                    "labels": val_labels.tolist(),
                },
                "test_outputs": {
                    "logits": [-6.0, -1.0, 1.0, 6.0],
                    "labels": [0, 0, 1, 1],
                },
            }
        ),
        encoding="utf-8",
    )

    payload, fitted_t = run_calibration_from_report(run_json, results_dir=tmp_path / "results")
    assert abs(fitted_t - t) < 1e-5
    assert Path(payload["plots"]["reliability_diagram"]).exists()
    assert Path(payload["plots"]["roc_curve"]).exists()
    assert Path(payload["plots"]["confusion_matrix"]).exists()
    assert (tmp_path / "results" / "calibration.json").exists()
