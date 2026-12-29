from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path
from typing import Generator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings, get_settings
from backend.app.core.dummy_onnx import ensure_dummy_onnx_model
from backend.app.core.storage import LocalDiskStorage, S3Storage, get_storage_backend
from backend.app.db.base import Base
from backend.app.db.session import get_db
from backend.app.main import create_app, lifespan
from ml.src.inference.engine import ONNXDeepfakeEngine


def _make_ffmpeg_clip(dst: Path, duration: float = 1.5) -> None:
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
            f"color=c=gray:s=160x120:r=12:d={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(dst),
        ],
        check=True,
        timeout=20,
    )


def test_storage_backend_selection_and_local_security(tmp_path: Path) -> None:
    common = {
        "database_url": f"sqlite:///{tmp_path / 'x.db'}",
        "jwt_secret_key": "test-secret-key-with-at-least-32-chars!!",
        "local_storage_dir": str(tmp_path / "local_store"),
        "max_upload_bytes": 1024,
    }
    for env in ("development", "test", "production"):
        assert isinstance(get_storage_backend(Settings(environment=env, **common)), S3Storage)

    local_settings = Settings(environment="local_dev", **common)
    storage = get_storage_backend(local_settings)
    assert isinstance(storage, LocalDiskStorage)

    for bad_key in ("", "../escape.mp4", "/abs.mp4", "a\\b.mp4", "dir/../x.mp4", "a\x00b"):
        with pytest.raises(ValueError):
            storage.put_bytes(bad_key, b"data")
        assert storage.object_exists(bad_key) is False

    post = storage.create_presigned_post("uploads/u1/j1/source.mp4", max_bytes=512, content_type="video/mp4")
    fields = post["fields"]
    assert storage.verify_presigned_post(
        key="uploads/u1/j1/source.mp4",
        content_type=fields["Content-Type"],
        max_bytes=int(fields["max_bytes"]),
        expires=int(fields["expires"]),
        signature=fields["signature"],
    )
    assert not storage.verify_presigned_post(
        key="uploads/u1/j1/source.mp4",
        content_type=fields["Content-Type"],
        max_bytes=2048,
        expires=int(fields["expires"]),
        signature=fields["signature"],
    )
    assert not storage.verify_presigned_post(
        key="uploads/u1/j1/source.mp4",
        content_type=fields["Content-Type"],
        max_bytes=int(fields["max_bytes"]),
        expires=int(time.time()) - 5,
        signature=fields["signature"],
    )

    storage.put_bytes("derived/u1/j1/a.jpg", b"a")
    storage.put_bytes("derived/u1/j1/b.jpg", b"b")
    assert storage.delete_prefix("derived/u1/j1/") == 2
    assert not storage.object_exists("derived/u1/j1/a.jpg")


def test_dev_storage_routes_disabled_outside_local_dev(test_env) -> None:
    client, _Session, _storage, _enqueued, _settings = test_env
    assert client.post("/v1/dev-upload/uploads/u/j/source.mp4").status_code == 404
    assert client.get("/v1/dev-files/uploads/u/j/source.mp4").status_code == 404


def test_production_lifespan_rejects_weak_jwt_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", "dev-only-insecure-secret-override-via-env")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'prod.db'}")
    app = create_app()

    async def _run() -> None:
        async with lifespan(app):
            pass

    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        asyncio.run(_run())
    get_settings.cache_clear()


def test_dummy_onnx_runs_with_onnx_engine(tmp_path: Path) -> None:
    onnx_path = ensure_dummy_onnx_model(tmp_path / "dummy.onnx")
    assert onnx_path.exists()
    engine = ONNXDeepfakeEngine(onnx_path, model_version="vtt-v1-local-dummy")
    for batch in (1, 2):
        app = np.random.default_rng(batch).standard_normal((batch, 16, 3, 224, 224), dtype=np.float32)
        res = np.random.default_rng(batch + 10).standard_normal((batch, 16, 3, 224, 224), dtype=np.float32)
        logits, app_logits, mot_logits, weights = engine.score_tensors(app, res)
        assert logits.shape == (batch,)
        assert app_logits.shape == (batch,)
        assert mot_logits.shape == (batch,)
        assert weights.shape == (batch, 2)


def test_local_dev_full_upload_background_worker_playback_and_delete(tmp_path: Path) -> None:
    db_file = tmp_path / "local_dev.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    onnx_path = tmp_path / "auto_dummy.onnx"
    settings = Settings(
        environment="local_dev",
        database_url=f"sqlite:///{db_file}",
        redis_url="redis://127.0.0.1:1/0",  # deliberately unreachable so BackgroundTasks path runs
        jwt_secret_key="local-dev-test-secret-key-with-32-chars!",
        local_storage_dir=str(tmp_path / "local_storage"),
        local_api_base_url="http://testserver",
        onnx_model_path=str(onnx_path),
        model_version="vtt-v1-local-dummy",
        inference_face_detector="haar",
        max_upload_bytes=2 * 1024 * 1024,
    )

    app = create_app()

    def _override_db() -> Generator[Session, None, None]:
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: settings

    client = TestClient(app)
    client.post("/v1/auth/register", json={"email": "macdev@example.com", "password": "Password123!"})
    tok = client.post("/v1/auth/login", json={"email": "macdev@example.com", "password": "Password123!"}).json()[
        "access_token"
    ]
    headers = {"Authorization": f"Bearer {tok}"}

    created = client.post(
        "/v1/jobs",
        headers=headers,
        json={"filename": "sample.mp4", "content_type": "video/mp4", "consent": True},
    )
    assert created.status_code == 201
    payload = created.json()
    job_id = payload["job"]["id"]
    upload_url = payload["upload"]["url"]
    upload_fields = payload["upload"]["fields"]
    assert upload_url.startswith("http://testserver/v1/dev-upload/")

    clip = tmp_path / "sample.mp4"
    _make_ffmpeg_clip(clip, duration=1.5)
    clip_bytes = clip.read_bytes()

    # Tampered signature is rejected
    bad_fields = {**upload_fields, "signature": "0" * 64}
    bad_up = client.post(
        upload_url.removeprefix("http://testserver"),
        data=bad_fields,
        files={"file": ("sample.mp4", clip_bytes, "video/mp4")},
    )
    assert bad_up.status_code == 403

    # Valid presigned local upload succeeds
    up_resp = client.post(
        upload_url.removeprefix("http://testserver"),
        data=upload_fields,
        files={"file": ("sample.mp4", clip_bytes, "video/mp4")},
    )
    assert up_resp.status_code == 204

    # Start triggers in-process BackgroundTasks worker & auto-generates dummy ONNX
    start_resp = client.post(f"/v1/jobs/{job_id}/start", headers=headers)
    assert start_resp.status_code == 200
    assert onnx_path.exists()

    job_after = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert job_after["status"] == "no_face"
    assert job_after["result_json"]["verdict"] == "no_face"

    # Playback URL works (including HTTP Range request) and rejects bad signature
    video_url = client.get(f"/v1/jobs/{job_id}/video-url", headers=headers).json()["url"]
    rel_video_url = video_url.removeprefix("http://testserver")
    range_resp = client.get(rel_video_url, headers={"Range": "bytes=0-15"})
    assert range_resp.status_code == 206
    assert len(range_resp.content) == 16

    bad_file_resp = client.get(f"/v1/dev-files/{payload['job']['storage_key']}?expires=9999999999&signature=bad")
    assert bad_file_resp.status_code == 403

    # Delete removes disk file and DB row
    assert client.delete(f"/v1/jobs/{job_id}", headers=headers).status_code == 204
    assert client.get(rel_video_url).status_code == 404
    app.dependency_overrides.clear()


def test_dev_server_check_mode_bootstraps_cleanly(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env = {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
        "DATABASE_URL": f"sqlite:///{tmp_path / 'cli_dev.db'}",
        "LOCAL_STORAGE_DIR": str(tmp_path / "cli_store"),
        "ONNX_MODEL_PATH": str(tmp_path / "cli_dummy.onnx"),
    }
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "dev_server.py"), "--check"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "cli_dev.db").exists()
    assert (tmp_path / "cli_dummy.onnx").exists()
    assert "local_dev" in proc.stdout
