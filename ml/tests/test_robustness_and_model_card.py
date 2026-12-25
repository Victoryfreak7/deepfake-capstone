from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from ml.src.config import load_config
from ml.src.data.make_splits import ManifestRow
from ml.src.evaluation.build_model_card import generate_model_card
from ml.src.evaluation.eval_robustness import build_degradation_specs, evaluate_robustness


def _write_clip(path: Path, num_frames: int = 16) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (96, 96))
    for i in range(num_frames):
        frame = np.full((96, 96, 3), 40 + i * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_robustness_suite_runs_and_counts_no_face(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml")
    # Limit to clean + one crf + one height + rotation for fast unit test
    cfg.robustness.crf_levels = [32]
    cfg.robustness.heights = [240]

    v_real = tmp_path / "real.mp4"
    v_fake = tmp_path / "fake.mp4"
    _write_clip(v_real)
    _write_clip(v_fake)

    rows = [
        ManifestRow(str(v_real), "dfdc", 0, "r0", "test"),
        ManifestRow(str(v_fake), "dfdc", 1, "f0", "test"),
    ]

    def stub_scorer(video_path: Path) -> Tuple[bool, float]:
        # Simulate no_face on height_240 and normal scores otherwise
        if "height_240" in video_path.name:
            return False, 0.0
        is_fake = "_1." in video_path.name or "fake" in video_path.name
        return True, 0.85 if is_fake else 0.15

    specs = build_degradation_specs(cfg)
    assert any(s.name == "crf_32" for s in specs)
    assert any(s.name == "rotate_5deg" for s in specs)

    res_dir = tmp_path / "results"
    report = evaluate_robustness(cfg, rows, scorer=stub_scorer, threshold=0.5, results_dir=res_dir)
    assert (res_dir / "robustness.json").exists()
    assert (res_dir / "robustness.md").exists()
    assert (res_dir / "robustness_plot.png").exists()

    h240 = next(c for c in report["conditions"] if c["condition"] == "height_240")
    assert h240["face_detection_failures"] == 2
    assert h240["face_failure_rate"] == 1.0


def test_model_card_reads_only_saved_json(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "baseline.json").write_text(
        json.dumps(
            {
                "model": "efficientnet_b0_frame_avg",
                "seed": 42,
                "threshold": 0.55,
                "test_metrics": {
                    "accuracy": 0.77,
                    "roc_auc": 0.81,
                    "precision": 0.75,
                    "recall": 0.80,
                    "specificity": 0.74,
                    "f1": 0.774,
                    "confusion_matrix": [[14, 5], [4, 16]],
                },
            }
        ),
        encoding="utf-8",
    )

    out_md = tmp_path / "MODEL_CARD.md"
    content = generate_model_card(res_dir, out_md)
    assert "0.8100" in content
    assert "Pending 3-seed GPU ablation run" in content
    assert "Uses This Model Must NOT Be Trusted For" in content


def test_model_card_v2_yunet_and_ood_section(tmp_path: Path) -> None:
    res_v1 = tmp_path / "results"
    res_v2 = tmp_path / "results_v2"
    res_v1.mkdir()
    res_v2.mkdir()

    (res_v2 / "baseline.json").write_text(
        json.dumps(
            {
                "threshold": 0.21,
                "val_metrics": {"roc_auc": 0.9333},
                "test_metrics": {
                    "accuracy": 0.9167,
                    "roc_auc": 0.9556,
                    "precision": 0.9,
                    "recall": 1.0,
                    "specificity": 0.6667,
                    "f1": 0.9474,
                    "ece": 0.0866,
                },
                "val_no_face_count": 0,
                "test_no_face_count": 0,
            }
        ),
        encoding="utf-8",
    )
    (res_v2 / "onnx_benchmark.json").write_text(
        json.dumps(
            {
                "hardware": "Darwin arm64 (arm)",
                "fp32_size_mb": 15.2935,
                "int8_size_mb": 4.1908,
                "parity_max_abs_diff": 4.136e-5,
                "fp32_benchmark": {
                    "profiles": {
                        "5s_clip_batch": {"batch_clips": 2, "p50_ms": 110.0, "p95_ms": 120.0},
                    }
                },
                "int8_benchmark": {
                    "profiles": {
                        "5s_clip_batch": {"batch_clips": 2, "p50_ms": 95.0, "p95_ms": 105.0},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    out_md = tmp_path / "MODEL_CARD.md"
    content = generate_model_card(res_v1, out_md, results_v2_dir=res_v2)
    assert "v2 YuNet Benchmark" in content
    assert "0.9556" in content
    assert "15.2935" in content
    assert "0.4665" in content
    assert "48 real training videos" in content
