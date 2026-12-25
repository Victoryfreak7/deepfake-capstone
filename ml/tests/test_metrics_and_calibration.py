from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pytest
import torch

from ml.src.config import ModelConfig
from ml.src.data.face_detection import FaceBox, HaarFaceDetector
from ml.src.evaluation.calibration import (
    compute_clip_saliency,
    fit_temperature_scaling,
    run_calibration_from_report,
    save_saliency_examples,
)
from ml.src.evaluation.metrics import compute_classification_metrics, select_optimal_threshold
from ml.src.models.vtt_detector import DualStreamVTT


def _write_synthetic_video(path: Path, num_frames: int = 16, size: tuple[int, int] = (80, 80), val: int = 90) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size)
    for i in range(num_frames):
        frame = np.full((size[1], size[0], 3), (val + i * 7) % 255, dtype=np.uint8)
        cv2.rectangle(frame, (18, 18), (60, 60), (200, 140, 100), thickness=2)
        writer.write(frame)
    writer.release()


class _StubFaceDetector(HaarFaceDetector):
    def __init__(self, fail_for_prefix: Optional[str] = None) -> None:
        self.fail_for_prefix = fail_for_prefix

    def detect_largest_face(self, frame_bgr: np.ndarray) -> Optional[FaceBox]:
        if self.fail_for_prefix == "always":
            return None
        return FaceBox(x=10, y=10, w=56, h=56)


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
    assert payload["threshold_unscaled"] == 0.5
    assert "test_metrics_before_scaling" in payload
    assert "threshold" in payload
    assert Path(payload["plots"]["reliability_diagram"]).exists()
    assert Path(payload["plots"]["roc_curve"]).exists()
    assert Path(payload["plots"]["confusion_matrix"]).exists()
    assert (tmp_path / "results" / "calibration.json").exists()


def test_calibration_reselects_threshold_on_scaled_val_logits(tmp_path: Path) -> None:
    # Unscaled threshold 0.11 collapses to all-fake after high-temperature scaling;
    # re-selection on scaled val logits must raise the threshold above 0.11.
    val_logits = np.array([-5.0, -4.5, -4.0, -3.5, 4.5, 5.0, 5.5, 6.0])
    val_labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # Force an extreme overconfident mismatch so fitted T > 1
    noisy_val_logits = np.array([-10.0, -9.0, -8.0, 2.0, -1.0, 9.0, 10.0, 11.0])
    run_json = tmp_path / "run_scaled_thr.json"
    run_json.write_text(
        json.dumps(
            {
                "threshold": 0.11,
                "validation_outputs": {
                    "logits": noisy_val_logits.tolist(),
                    "labels": val_labels.tolist(),
                },
                "test_outputs": {
                    "logits": val_logits.tolist(),
                    "labels": val_labels.tolist(),
                },
            }
        ),
        encoding="utf-8",
    )
    payload, fitted_t = run_calibration_from_report(run_json, results_dir=tmp_path / "results_thr")
    assert fitted_t > 1.0
    assert payload["threshold_unscaled"] == 0.11
    assert payload["threshold"] > 0.25
    assert payload["test_metrics_after_scaling"]["specificity"] > 0.0


@pytest.mark.parametrize("mode", ["fused", "appearance_only", "motion_only"])
def test_compute_clip_saliency_all_modes(mode: str) -> None:
    cfg = ModelConfig(
        mode=mode,
        appearance_backbone="patch_vit",
        pretrained_appearance=False,
        embed_dim=32,
        patch_size=16,
        spatial_depth=1,
        temporal_depth=1,
        num_heads=2,
    )
    model = DualStreamVTT(cfg, image_size=64, num_frames=8)
    app = torch.randn(1, 8, 3, 64, 64)
    res = torch.randn(1, 8, 3, 64, 64)

    sal, logit = compute_clip_saliency(model, app, res)
    assert sal.shape == (8, 64, 64)
    assert np.isfinite(sal).all()
    assert np.isfinite(logit)
    assert float(sal.min()) >= 0.0
    assert float(sal.max()) <= 1.0
    assert float(sal.max()) > 0.0
    assert all(p.grad is None for p in model.parameters())


def test_save_saliency_examples_limits_and_calibration_integration(tmp_path: Path, monkeypatch) -> None:
    mcfg = ModelConfig(
        mode="fused",
        appearance_backbone="patch_vit",
        pretrained_appearance=False,
        embed_dim=32,
        patch_size=16,
        spatial_depth=1,
        temporal_depth=1,
        num_heads=2,
    )
    model = DualStreamVTT(mcfg, image_size=64, num_frames=8)

    # Create 4 correct and 4 wrong examples (plus 1 missing file that should be skipped gracefully)
    paths: list[str] = []
    labels: list[int] = []
    probs: list[float] = []

    specs = [
        ("c1", 0, 0.05),
        ("c2", 1, 0.96),
        ("c3", 0, 0.12),
        ("c4", 1, 0.80),
        ("w1", 0, 0.95),
        ("w2", 1, 0.04),
        ("w3", 0, 0.82),
        ("w4", 1, 0.35),
    ]
    for idx, (name, lbl, prob) in enumerate(specs):
        vp = tmp_path / f"{name}.mp4"
        _write_synthetic_video(vp, num_frames=10, val=50 + idx * 15)
        paths.append(str(vp))
        labels.append(lbl)
        probs.append(prob)

    # Prepend a non-existent path as the highest-error wrong candidate to verify fallback skipping
    paths.insert(0, str(tmp_path / "missing_wrong.mp4"))
    labels.insert(0, 0)
    probs.insert(0, 0.99)

    out_dir = tmp_path / "saliency"
    report = save_saliency_examples(
        model=model,
        video_paths=paths,
        labels=labels,
        probs=probs,
        out_dir=out_dir,
        threshold=0.5,
        num_frames=8,
        image_size=64,
        detector=_StubFaceDetector(),
        max_correct=3,
        max_wrong=3,
    )

    assert len(report["correct"]) == 3
    assert len(report["wrong"]) == 3
    assert len(report["examples"]) == 6
    assert report["grid_path"] is not None and Path(str(report["grid_path"])).exists()
    for ex in report["examples"]:
        assert Path(str(ex["image_path"])).exists()
    # Worst wrong valid candidate w2 (prob=0.04, label=1, err=0.96) comes before w4 (err=0.65)
    wrong_names = [Path(str(ex["video_path"])).stem for ex in report["wrong"]]
    assert "w2" in wrong_names and "w1" in wrong_names and "w3" in wrong_names
    assert "w4" not in wrong_names

    # Now test run_calibration_from_report integration with checkpoint_path + test_outputs.paths
    ckpt_path = tmp_path / "vtt_tiny.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": mcfg.__dict__,
            "image_size": 64,
            "num_frames": 8,
        },
        ckpt_path,
    )

    from ml.src.evaluation import calibration as cal_mod

    monkeypatch.setattr(cal_mod, "build_face_detector", lambda *_a, **_kw: _StubFaceDetector())

    run_json = tmp_path / "vtt_run.json"
    run_json.write_text(
        json.dumps(
            {
                "threshold": 0.5,
                "checkpoint_path": str(ckpt_path),
                "validation_outputs": {
                    "logits": [-4.0, -2.0, 2.0, 4.0],
                    "labels": [0, 0, 1, 1],
                },
                "test_outputs": {
                    "paths": paths[1:7],
                    "logits": [-3.0, 3.0, -2.0, -2.0, 3.0, -3.0],
                    "labels": labels[1:7],
                },
            }
        ),
        encoding="utf-8",
    )

    cal_payload, _temp = run_calibration_from_report(run_json, results_dir=tmp_path / "cal_results")
    assert "saliency" in cal_payload
    assert len(cal_payload["saliency"]["examples"]) > 0
    assert Path(str(cal_payload["plots"]["saliency_examples"])).exists()
