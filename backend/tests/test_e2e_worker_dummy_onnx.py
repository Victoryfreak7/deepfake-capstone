from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from backend.app.worker.tasks import execute_job
from ml.src.config import ModelConfig
from ml.src.data.face_detection import FaceBox, HaarFaceDetector
from ml.src.inference.engine import ONNXDeepfakeEngine
from ml.src.inference.export_onnx import export_vtt_to_onnx
from ml.src.models.vtt_detector import DualStreamVTT


def _build_dummy_onnx(onnx_path: Path) -> None:
    cfg = ModelConfig(
        mode="fused",
        appearance_backbone="patch_vit",
        pretrained_appearance=False,
        embed_dim=32,
        patch_size=16,
        spatial_depth=1,
        temporal_depth=1,
        num_heads=2,
    )
    model = DualStreamVTT(cfg, image_size=64, num_frames=16)
    export_vtt_to_onnx(model, onnx_path, num_frames=16, image_size=64, atol=1e-4)


def _generate_no_face_clip(dst: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=160x120:r=12:d=2.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(dst),
        ],
        check=True,
        timeout=20,
    )


class _StubFaceDetector(HaarFaceDetector):
    def __init__(self) -> None:
        pass

    def detect_largest_face(self, frame_bgr: np.ndarray) -> Optional[FaceBox]:
        return FaceBox(x=20, y=10, w=80, h=80)


def test_e2e_no_face_clip_through_api_and_worker(test_env, tmp_path: Path) -> None:
    client, Session, storage, enqueued, settings = test_env
    onnx_path = tmp_path / "dummy.onnx"
    _build_dummy_onnx(onnx_path)
    engine = ONNXDeepfakeEngine(onnx_path, model_version="dummy-v1", num_frames=16, stride=8, image_size=64)

    client.post("/v1/auth/register", json={"email": "e2e@example.com", "password": "Password123!"})
    tok = client.post("/v1/auth/login", json={"email": "e2e@example.com", "password": "Password123!"}).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    created = client.post(
        "/v1/jobs",
        headers=headers,
        json={"filename": "blank.mp4", "content_type": "video/mp4", "consent": True},
    ).json()["job"]

    clip = tmp_path / "no_face.mp4"
    _generate_no_face_clip(clip)
    storage.put_bytes(created["storage_key"], clip.read_bytes())

    start = client.post(f"/v1/jobs/{created['id']}/start", headers=headers)
    assert start.status_code == 200
    assert start.json()["status"] == "queued"
    assert enqueued == [created["id"]]

    db = Session()
    finished = execute_job(created["id"], db=db, storage=storage, settings=settings, engine=engine)
    db.close()

    assert finished.status == "no_face"
    assert finished.result_json["status"] == "no_face"
    assert finished.result_json["verdict"] == "no_face"

    fetched = client.get(f"/v1/jobs/{created['id']}", headers=headers).json()
    assert fetched["status"] == "no_face"

    exp = client.post(f"/v1/jobs/{created['id']}/explain", headers=headers)
    assert exp.status_code == 200
    assert "not proof" in exp.json()["disclaimer"].lower()


def test_e2e_synthetic_face_detected_path(test_env, tmp_path: Path) -> None:
    client, Session, storage, _enqueued, settings = test_env
    onnx_path = tmp_path / "dummy.onnx"
    _build_dummy_onnx(onnx_path)
    engine = ONNXDeepfakeEngine(
        onnx_path,
        model_version="dummy-v1",
        num_frames=16,
        stride=8,
        image_size=64,
        detector=_StubFaceDetector(),
    )

    client.post("/v1/auth/register", json={"email": "e2e2@example.com", "password": "Password123!"})
    tok = client.post("/v1/auth/login", json={"email": "e2e2@example.com", "password": "Password123!"}).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    created = client.post(
        "/v1/jobs",
        headers=headers,
        json={"filename": "face.mp4", "content_type": "video/mp4", "consent": True},
    ).json()["job"]

    clip = tmp_path / "face_sim.mp4"
    _generate_no_face_clip(clip)
    storage.put_bytes(created["storage_key"], clip.read_bytes())
    client.post(f"/v1/jobs/{created['id']}/start", headers=headers)

    db = Session()
    finished = execute_job(created["id"], db=db, storage=storage, settings=settings, engine=engine)
    db.close()

    assert finished.status == "completed"
    assert finished.result_json["status"] == "ok"
    assert finished.result_json["verdict"] in {"likely_manipulated", "uncertain", "likely_authentic"}
    assert len(finished.result_json["segments"]) >= 1


def test_e2e_optional_local_user_face_clip(tmp_path: Path) -> None:
    local_clip = os.environ.get("DEEPFAKE_TEST_FACE_CLIP")
    if not local_clip or not Path(local_clip).exists():
        pytest.skip("Set DEEPFAKE_TEST_FACE_CLIP to your own consented local face clip to run real-face E2E check.")

    onnx_path = tmp_path / "dummy.onnx"
    _build_dummy_onnx(onnx_path)
    engine = ONNXDeepfakeEngine(onnx_path, model_version="dummy-v1", num_frames=16, stride=8, image_size=64)
    res = engine.predict_video(local_clip)
    assert res["status"] == "ok"
    assert len(res["segments"]) >= 1
