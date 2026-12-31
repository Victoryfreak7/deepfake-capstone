from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.api.v1.benchmarks import get_repo_root
from backend.app.main import create_app


def _walk_strings(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk_strings(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_strings(item)


def test_get_benchmarks_unauthenticated_real_repo_artifacts(test_env) -> None:
    client, _Session, _storage, _enqueued, _settings = test_env

    resp = client.get("/v1/benchmarks")
    assert resp.status_code == 200
    data = resp.json()

    assert set(data.keys()) == {"protocol_v1", "image_v1", "v1", "v2", "ood_webcam_check"}
    assert set(data["image_v1"].keys()) == {"baseline", "onnx_benchmark", "distill_v2"}
    assert data["image_v1"]["baseline"]["experiment"] == "image_protocol_v1_140k_genimage_b0"
    assert data["image_v1"]["baseline"]["external_test_metrics"]["n"] == 2000
    assert data["image_v1"]["onnx_benchmark"]["parity_passed"] is True
    assert data["image_v1"]["distill_v2"]["probes"]["teacher_ensemble"]["external_test_metrics"]["roc_auc"] > 0.95
    assert set(data["protocol_v1"].keys()) == {
        "release_manifest",
        "aggregate",
        "onnx_benchmark",
        "ffpp_val_summary",
        "celebdf_eval_lock",
    }
    assert data["protocol_v1"]["release_manifest"]["release_id"] == "baseline-v3-ffpp-celebdf"
    assert data["protocol_v1"]["aggregate"]["celebdf_external_once"]["scored_videos"] == 518
    assert data["protocol_v1"]["onnx_benchmark"]["fp32_size_mb"] > 0
    assert set(data["v1"].keys()) == {
        "baseline",
        "ablation",
        "robustness",
        "calibration",
        "onnx_benchmark",
        "cross_dataset",
    }
    assert set(data["v2"].keys()) == {
        "baseline",
        "vtt_appearance_only_seed42",
        "vtt_fused_seed42",
        "onnx_benchmark",
    }

    ood = data["ood_webcam_check"]
    assert ood["faces_detected"] == "16/16 (v1/v2) · 32/32 overlapping clips (v3)"
    assert ood["detectors_tested"] == ["haar", "yunet"]
    assert ood["scores"] == {
        "v1_fused_seed999_haar": 0.9924,
        "v1_baseline_haar": 0.8566,
        "v2_baseline_yunet": 0.4665,
        "v2_appearance_only_yunet": 0.9913,
        "v2_fused_yunet": 0.7534,
        "v3_baseline_ffpp_yunet_top_k": 0.6262,
        "v3_baseline_ffpp_yunet_mean": 0.3114,
        "v3_vtt_fused_ffpp_yunet_top_k": 0.4380,
        "v3_vtt_fused_ffpp_yunet_mean": 0.1157,
    }
    assert "statistical domain-shift check" in ood["note"]

    # Verify real saved v1 and v2 JSON artifacts loaded cleanly
    assert data["v1"]["baseline"]["test_metrics"]["roc_auc"] > 0.9
    assert "appearance_only" in data["v1"]["ablation"]["summary"]
    assert len(data["v1"]["robustness"]["conditions"]) > 0
    assert data["v1"]["calibration"]["temperature"] > 1.0
    assert data["v1"]["onnx_benchmark"]["fp32_size_mb"] > 0
    assert data["v2"]["baseline"]["test_metrics"]["roc_auc"] > 0.9
    assert data["v2"]["vtt_appearance_only_seed42"]["test_metrics"]["roc_auc"] > 0.8
    assert data["v2"]["vtt_fused_seed42"]["test_metrics"]["roc_auc"] > 0.8

    # Large per-sample outputs and absolute filesystem paths must never be returned
    for key, val in _walk_strings(data):
        assert key not in {"validation_outputs", "test_outputs"}
        if isinstance(val, str):
            assert not val.startswith("/"), f"Absolute path leaked for {key}: {val}"
            assert "/kaggle/input" not in val
            assert "/Users/" not in val


def test_get_benchmarks_strips_arrays_and_absolute_paths_and_handles_missing_files(tmp_path: Path) -> None:
    v1_dir = tmp_path / "ml" / "results"
    v2_dir = tmp_path / "ml" / "results_v2"
    v1_dir.mkdir(parents=True)
    v2_dir.mkdir(parents=True)

    (v1_dir / "calibration.json").write_text(
        json.dumps(
            {
                "temperature": 4.366096,
                "saliency": {
                    "correct": [{"video_path": "/Users/saksham/clip.mp4", "image_path": "/tmp/sal/c0.png"}],
                    "wrong": [],
                    "grid_path": "/Users/saksham/saliency_examples.png",
                    "examples": [{"path": "ml/results/saliency/ex1.png"}],
                },
            }
        ),
        encoding="utf-8",
    )
    (v2_dir / "vtt_fused_seed42.json").write_text(
        json.dumps(
            {
                "model": "vtt_fused",
                "test_metrics": {"roc_auc": 0.8259},
                "validation_outputs": {"labels": [0, 1], "logits": [0.1, 0.9]},
                "test_outputs": {"paths": ["/kaggle/input/video.mp4"], "labels": [1]},
            }
        ),
        encoding="utf-8",
    )
    # Malformed JSON must not 500
    (v1_dir / "robustness.json").write_text("{bad json", encoding="utf-8")

    app = create_app()
    app.dependency_overrides[get_repo_root] = lambda: tmp_path
    client = TestClient(app)

    resp = client.get("/v1/benchmarks")
    assert resp.status_code == 200
    data = resp.json()

    # Missing or malformed files return null gracefully
    assert data["v1"]["baseline"] is None
    assert data["v1"]["robustness"] is None
    assert data["v1"]["cross_dataset"] is None
    assert data["v2"]["baseline"] is None

    cal = data["v1"]["calibration"]
    assert cal["saliency"]["correct"] == [{"video_path": "clip.mp4", "image_path": "c0.png"}]
    assert cal["saliency"]["grid_path"] == "saliency_examples.png"
    assert cal["saliency"]["examples"] == [{"path": "ex1.png"}]

    v2_fused = data["v2"]["vtt_fused_seed42"]
    assert v2_fused == {"model": "vtt_fused", "test_metrics": {"roc_auc": 0.8259}}
    app.dependency_overrides.clear()
