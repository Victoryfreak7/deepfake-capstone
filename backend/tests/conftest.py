from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Generator, List

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.api.deps import get_storage
from backend.app.api.v1.jobs import get_enqueue_fn
from backend.app.core.config import Settings, get_settings
from backend.app.db.base import Base
from backend.app.db.session import get_db
from backend.app.main import create_app


class FakeStorage:
    """In-memory / temp-folder object storage test double."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.objects: Dict[str, Path] = {}

    def put_bytes(self, key: str, data: bytes) -> None:
        target = self.root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.objects[key] = target

    def create_presigned_post(self, key: str, max_bytes: int, content_type: str, expires_in: int = 300) -> Dict[str, Any]:
        return {
            "url": f"http://fake-storage.local/upload/{key}",
            "fields": {"key": key, "Content-Type": content_type, "max_bytes": str(max_bytes)},
        }

    def create_presigned_get(self, key: str, expires_in: int = 300) -> str:
        return f"http://fake-storage.local/get/{key}"

    def download_file(self, key: str, destination: Path) -> None:
        src = self.objects[key]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(src.read_bytes())

    def object_exists(self, key: str) -> bool:
        return key in self.objects and self.objects[key].exists()

    def delete_object(self, key: str) -> None:
        p = self.objects.pop(key, None)
        if p and p.exists():
            p.unlink()

    def delete_prefix(self, prefix: str) -> int:
        keys = [k for k in self.objects if k.startswith(prefix)]
        for k in keys:
            self.delete_object(k)
        return len(keys)


@pytest.fixture()
def test_env(tmp_path: Path):
    db_file = tmp_path / "test.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    storage = FakeStorage(tmp_path / "s3")
    enqueued_ids: List[str] = []

    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{db_file}",
        jwt_secret_key="test-secret-key-with-at-least-32-chars!!",
        max_upload_bytes=10 * 1024 * 1024,
        max_video_duration_sec=60.0,
        max_video_height=1080,
        max_video_fps=60.0,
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
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_enqueue_fn] = lambda: (lambda jid: enqueued_ids.append(jid) or jid)

    with TestClient(app) as client:
        yield client, TestingSession, storage, enqueued_ids, settings
    app.dependency_overrides.clear()
    engine.dispose()
