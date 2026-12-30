from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import VercelBlobStorage, get_storage_backend
from backend.app.db.base import Base
from backend.app.db.session import get_db
from backend.app.main import create_app, lifespan


def test_database_url_normalization() -> None:
    s1 = Settings(database_url="postgres://u:p@host:5432/db")
    s2 = Settings(database_url="postgresql://u:p@host:5432/db")
    s3 = Settings(database_url="postgresql+psycopg2://u:p@host:5432/db")
    assert s1.database_url == "postgresql+psycopg2://u:p@host:5432/db"
    assert s2.database_url == "postgresql+psycopg2://u:p@host:5432/db"
    assert s3.database_url == "postgresql+psycopg2://u:p@host:5432/db"


def test_vercel_blob_storage_selection_and_presign_payload(tmp_path: Path) -> None:
    settings = Settings(
        environment="production",
        storage_backend="vercel_blob",
        execution_mode="inline",
        database_url=f"sqlite:///{tmp_path / 'v.db'}",
        jwt_secret_key="test-secret-key-with-at-least-32-chars!!",
    )
    storage = get_storage_backend(settings)
    assert isinstance(storage, VercelBlobStorage)
    presigned = storage.create_presigned_post("uploads/u1/j1/source.mp4", 1024, "video/mp4")
    assert presigned["url"] == "/api/blob-upload-url"
    assert presigned["fields"]["provider"] == "vercel_blob"
    assert presigned["fields"]["key"] == "uploads/u1/j1/source.mp4"


def test_inline_execution_mode_and_vercel_blob_job_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "inline.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    store: dict[str, bytes] = {}

    class FakeBlobStorage(VercelBlobStorage):
        def ensure_bucket_exists(self, cors_origins: list[str]) -> None:
            return None

        def object_exists(self, key: str) -> bool:
            return key in store

        def download_file(self, key: str, destination: Path) -> None:
            destination.write_bytes(store[key])

        def delete_object(self, key: str) -> None:
            store.pop(key, None)

        def delete_prefix(self, prefix: str) -> int:
            keys = [k for k in list(store) if k.startswith(prefix)]
            for k in keys:
                store.pop(k, None)
            return len(keys)

    settings = Settings(
        environment="development",
        storage_backend="vercel_blob",
        execution_mode="inline",
        database_url=f"sqlite:///{db_file}",
        jwt_secret_key="test-secret-key-with-at-least-32-chars!!",
    )
    fake_storage = FakeBlobStorage(settings)

    def fake_execute_job(job_id: str, db: Session, storage: object, settings: Settings) -> object:
        from backend.app.db.models import Job

        job = db.query(Job).filter(Job.id == job_id).first()
        assert job is not None
        job.status = "completed"
        job.result_json = {
            "model_version": settings.model_version,
            "status": "ok",
            "verdict": "likely_authentic",
            "probability": 0.12,
            "stream_scores": {"appearance": 0.12, "motion": None},
            "segments": [],
        }
        db.commit()
        db.refresh(job)
        return job

    monkeypatch.setattr("backend.app.worker.tasks.execute_job", fake_execute_job)
    from backend.app.api.deps import get_storage

    app = create_app()

    def _override_db() -> Generator[Session, None, None]:
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_storage] = lambda: fake_storage

    client = TestClient(app)
    client.post("/v1/auth/register", json={"email": "u@example.com", "password": "Password123!"})
    tok = client.post("/v1/auth/login", json={"email": "u@example.com", "password": "Password123!"}).json()[
        "access_token"
    ]
    headers = {"Authorization": f"Bearer {tok}"}

    created = client.post(
        "/v1/jobs",
        headers=headers,
        json={"filename": "clip.mp4", "content_type": "video/mp4", "consent": True},
    )
    assert created.status_code == 201
    payload = created.json()
    job_id = payload["job"]["id"]
    assert payload["upload"]["url"] == "/api/blob-upload-url"
    assert payload["upload"]["fields"]["provider"] == "vercel_blob"
    assert payload["upload"]["fields"]["job_id"] == job_id

    store[payload["job"]["storage_key"]] = b"fake-video-bytes"

    started = client.post(f"/v1/jobs/{job_id}/start", headers=headers)
    assert started.status_code == 200
    assert started.json()["status"] == "completed"
    assert started.json()["result_json"]["verdict"] == "likely_authentic"

    playback = client.get(f"/v1/jobs/{job_id}/video-url", headers=headers)
    assert playback.status_code == 200
    assert playback.json()["url"] == f"/api/blob-video-url?job_id={job_id}"

    assert client.delete(f"/v1/jobs/{job_id}", headers=headers).status_code == 204
    assert payload["job"]["storage_key"] not in store
    app.dependency_overrides.clear()


def test_lifespan_downloads_private_blob_model_before_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    get_settings.cache_clear()
    payload = b"dummy-onnx-model-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    target_model = tmp_path / "models" / "baseline_v3_ffpp.onnx"
    yunet_file = tmp_path / "yunet.onnx"
    yunet_file.write_bytes(b"yunet-bytes")
    yunet_digest = hashlib.sha256(b"yunet-bytes").hexdigest()

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("STORAGE_BACKEND", "vercel_blob")
    monkeypatch.setenv("EXECUTION_MODE", "inline")
    monkeypatch.setenv("JWT_SECRET_KEY", "a-very-strong-production-secret-key-1234567890")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'p.db'}")
    monkeypatch.setenv("ONNX_MODEL_PATH", str(target_model))
    monkeypatch.setenv("ONNX_MODEL_SHA256", digest)
    monkeypatch.setenv("ONNX_MODEL_BLOB_KEY", "models/baseline_v3_ffpp.onnx")
    monkeypatch.setenv("INFERENCE_YUNET_MODEL_PATH", str(yunet_file))
    monkeypatch.setenv("INFERENCE_YUNET_MODEL_SHA256", yunet_digest)

    class StubStorage:
        def ensure_bucket_exists(self, cors_origins: list[str]) -> None:
            return None

        def download_file(self, key: str, destination: Path) -> None:
            assert key == "models/baseline_v3_ffpp.onnx"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)

    monkeypatch.setattr("backend.app.main.get_storage_backend", lambda _s: StubStorage())
    app = create_app()

    async def _run() -> None:
        async with lifespan(app):
            assert target_model.read_bytes() == payload

    asyncio.run(_run())
    get_settings.cache_clear()


def test_execute_job_routes_images_to_dedicated_image_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from PIL import Image

    from backend.app.db.models import Job, User
    from backend.app.worker.tasks import execute_job

    db_file = tmp_path / "img_route.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    img_file = tmp_path / "sample.png"
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(img_file)
    fake_img_onnx = tmp_path / "image_baseline_v1.onnx"
    fake_img_onnx.write_bytes(b"placeholder")

    class _MemStorage:
        def download_file(self, _key: str, destination: Path) -> None:
            destination.write_bytes(img_file.read_bytes())

    class _StubImageEngine:
        def predict_image(self, _path: Path) -> dict[str, object]:
            return {
                "model_version": "image-v1-140k-genimage-b0",
                "status": "ok",
                "verdict": "likely_authentic",
                "probability": 0.11,
                "stream_scores": {"appearance": 0.11, "motion": None},
                "segments": [],
                "metadata": {"media_type": "image", "crop_mode": "full_image"},
            }

    def _fail_video_engine(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Video engine must not be loaded when dedicated image model exists")

    monkeypatch.setattr("backend.app.worker.tasks._get_engine", _fail_video_engine)
    monkeypatch.setattr("backend.app.worker.tasks._get_image_engine", lambda *_a, **_kw: _StubImageEngine())

    settings = Settings(
        environment="development",
        storage_backend="local_dev",
        execution_mode="inline",
        database_url=f"sqlite:///{db_file}",
        image_onnx_model_path=str(fake_img_onnx),
        jwt_secret_key="test-secret-key-with-at-least-32-chars!!",
    )

    from datetime import datetime, timedelta, timezone

    db = TestingSession()
    try:
        now = datetime.now(timezone.utc)
        user = User(id="u1", email="img@example.com", password_hash="hash")
        job = Job(
            id="j_img",
            owner_id="u1",
            storage_key="uploads/u1/j_img/source.png",
            derived_prefix="derived/u1/j_img",
            status="queued",
            model_version="placeholder",
            consent_at=now,
            expires_at=now + timedelta(hours=24),
        )
        db.add_all([user, job])
        db.commit()

        done = execute_job("j_img", db, _MemStorage(), settings)  # type: ignore[arg-type]
        assert done.status == "completed"
        assert done.model_version == "image-v1-140k-genimage-b0"
        assert done.result_json is not None
        assert done.result_json["metadata"]["crop_mode"] == "full_image"
    finally:
        db.close()


def test_list_and_get_jobs_reconcile_stale_inline_jobs(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, timezone

    from backend.app.api.v1.jobs import _reconcile_stale_inline_jobs
    from backend.app.db.models import Job, User

    db_file = tmp_path / "stale.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    settings = Settings(
        environment="production",
        storage_backend="vercel_blob",
        execution_mode="inline",
        database_url=f"sqlite:///{db_file}",
        jwt_secret_key="test-secret-key-with-at-least-32-chars!!",
    )

    db = TestingSession()
    try:
        now = datetime.now(timezone.utc)
        user = User(id="u_stale", email="stale@example.com", password_hash="hash")
        old_job = Job(
            id="j_old",
            owner_id="u_stale",
            storage_key="uploads/u_stale/j_old/source.mp4",
            derived_prefix="derived/u_stale/j_old/",
            status="processing",
            model_version="baseline-v3-ffpp-yunet-fp32",
            consent_at=now - timedelta(minutes=15),
            expires_at=now + timedelta(hours=23),
            created_at=now - timedelta(minutes=15),
        )
        fresh_job = Job(
            id="j_fresh",
            owner_id="u_stale",
            storage_key="uploads/u_stale/j_fresh/source.mp4",
            derived_prefix="derived/u_stale/j_fresh/",
            status="processing",
            model_version="baseline-v3-ffpp-yunet-fp32",
            consent_at=now - timedelta(seconds=30),
            expires_at=now + timedelta(hours=24),
            created_at=now - timedelta(seconds=30),
        )
        db.add_all([user, old_job, fresh_job])
        db.commit()

        _reconcile_stale_inline_jobs(db, settings, "u_stale")
        db.refresh(old_job)
        db.refresh(fresh_job)
        assert old_job.status == "failed"
        assert old_job.error is not None and "interrupted" in old_job.error.lower()
        assert fresh_job.status == "processing"
    finally:
        db.close()
