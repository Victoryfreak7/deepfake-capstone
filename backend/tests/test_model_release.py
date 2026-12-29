from __future__ import annotations

import asyncio

import pytest

from backend.app.core.config import get_settings
from backend.app.core.dummy_onnx import ensure_dummy_onnx_model
from backend.app.main import create_app, lifespan
from backend.app.worker.tasks import _get_engine


def test_model_release_endpoint_exposes_effective_path_safe_runtime_config(test_env) -> None:
    client, _Session, _storage, _enqueued, settings = test_env
    settings.onnx_model_path = "artifacts/baseline_v3_ffpp.onnx"
    settings.onnx_model_sha256 = ""
    settings.inference_yunet_model_path = "artifacts/models/face_detection_yunet_2023mar.onnx"
    settings.inference_yunet_model_sha256 = ""

    response = client.get("/v1/model-release")
    assert response.status_code == 200
    release = response.json()

    assert release["release_id"] == "baseline-v3-ffpp-celebdf"
    assert release["model"]["artifact"]["filename"] == "baseline_v3_ffpp.onnx"
    assert "path" not in release["model"]["artifact"]
    assert release["preprocessing"]["face_detector"]["name"] == "yunet"
    assert release["preprocessing"]["face_detector"]["artifact"]["filename"] == "face_detection_yunet_2023mar.onnx"
    assert release["aggregation"] == {"method": "top_k_mean", "top_k_fraction": 0.25}
    assert release["decision_policy"]["threshold"] == 0.64
    assert release["benchmark"]["result_artifact"] == "ml/results_protocol_v1/protocol_v1_aggregate.json"


def test_worker_engine_uses_runtime_release_preprocessing_and_decision_values(tmp_path) -> None:
    onnx_path = ensure_dummy_onnx_model(tmp_path / "dummy.onnx", num_frames=4, image_size=32)
    _get_engine.cache_clear()
    engine = _get_engine(
        str(onnx_path), "test-release", 0.31, 1.7,
        4, 2, 32, 0.2, 1, "mean", 0.5, 0.25, 0.75,
        "haar", "unused.onnx", 0.6, 24,
    )
    assert engine.num_frames == 4
    assert engine.stride == 2
    assert engine.image_size == 32
    assert engine.face_margin == 0.2
    assert engine.clip_aggregation == "mean"
    assert engine.top_k_fraction == 0.5
    assert engine.threshold == 0.31
    assert engine.temperature == 1.7
    assert engine.uncertain_low == 0.25
    assert engine.uncertain_high == 0.75
    _get_engine.cache_clear()


def test_production_lifespan_rejects_model_artifact_hash_mismatch(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    onnx_path = ensure_dummy_onnx_model(tmp_path / "dummy.onnx")
    get_settings.cache_clear()
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", "a-secure-production-secret-with-more-than-32-chars")
    monkeypatch.setenv("ONNX_MODEL_PATH", str(onnx_path))
    monkeypatch.setenv("ONNX_MODEL_SHA256", "0" * 64)
    app = create_app()

    async def _run() -> None:
        async with lifespan(app):
            pass

    with pytest.raises(RuntimeError, match="SHA-256"):
        asyncio.run(_run())
    get_settings.cache_clear()
