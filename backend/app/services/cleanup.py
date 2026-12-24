from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.app.core.storage import StorageProtocol
from backend.app.db.models import Job


def delete_job_and_artifacts(db: Session, storage: StorageProtocol, job: Job) -> None:
    """Remove raw upload, any derived frames/artifacts, and the DB job record/results."""
    storage.delete_object(job.storage_key)
    storage.delete_prefix(job.derived_prefix)
    db.delete(job)
    db.commit()


def cleanup_expired_jobs(db: Session, storage: StorageProtocol, now: datetime | None = None) -> int:
    """Delete all jobs whose 24-hour retention window has expired."""
    current = now or datetime.now(timezone.utc)
    expired = db.query(Job).filter(Job.expires_at <= current).all()
    count = 0
    for job in expired:
        delete_job_and_artifacts(db, storage, job)
        count += 1
    return count
