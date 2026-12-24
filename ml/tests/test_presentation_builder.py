from __future__ import annotations

import json
from pathlib import Path

from scripts.build_presentation import build_presentation


def test_build_presentation_pending_and_populated(tmp_path: Path) -> None:
    empty_res = tmp_path / "empty_results"
    empty_res.mkdir()
    pdf_pending = tmp_path / "pending.pdf"
    build_presentation(empty_res, pdf_pending)
    assert pdf_pending.exists()
    assert pdf_pending.read_bytes().startswith(b"%PDF-")

    pop_res = tmp_path / "pop_results"
    pop_res.mkdir()
    (pop_res / "baseline.json").write_text(
        json.dumps(
            {
                "test_metrics": {
                    "accuracy": 0.75,
                    "roc_auc": 0.80,
                    "precision": 0.74,
                    "recall": 0.78,
                    "specificity": 0.72,
                    "f1": 0.76,
                }
            }
        ),
        encoding="utf-8",
    )
    (pop_res / "ablation.json").write_text(
        json.dumps(
            {
                "summary": {
                    "appearance_only": {
                        "roc_auc": {"mean": 0.81, "std": 0.01},
                        "f1": {"mean": 0.77, "std": 0.02},
                        "recall": {"mean": 0.79, "std": 0.02},
                        "specificity": {"mean": 0.75, "std": 0.01},
                    },
                    "fused": {
                        "roc_auc": {"mean": 0.83, "std": 0.01},
                        "f1": {"mean": 0.79, "std": 0.01},
                        "recall": {"mean": 0.82, "std": 0.01},
                        "specificity": {"mean": 0.76, "std": 0.02},
                    },
                },
                "fusion_beats_appearance_only": True,
                "delta_roc_auc_fused_vs_appearance": 0.02,
            }
        ),
        encoding="utf-8",
    )
    pdf_pop = tmp_path / "populated.pdf"
    build_presentation(pop_res, pdf_pop)
    assert pdf_pop.exists()
    assert pdf_pop.stat().st_size > 2000
