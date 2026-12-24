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
