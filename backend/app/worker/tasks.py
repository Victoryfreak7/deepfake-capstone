from __future__ import annotations

import logging
import resource
import sys
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import S3Storage, StorageProtocol
from backend.app.db.models import Job
from backend.app.db.session import SessionLocal
from backend.app.services.validation import UploadValidationError, validate_media_file
from ml.src.inference.engine import ONNXDeepfakeEngine

logger = logging.getLogger(__name__)


def _apply_worker_memory_limit(max_memory_mb: int) -> None:
    if max_memory_mb <= 0 or sys.platform == "darwin":
        return
    limit_bytes = max_memory_mb * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except Exception as exc:
        logger.warning("Unable to apply RLIMIT_AS=%dMB: %s", max_memory_mb, exc)


@lru_cache(maxsize=2)
def _get_engine(onnx_path: str, model_version: str, threshold: float, temperature: float) -> ONNXDeepfakeEngine:
    return ONNXDeepfakeEngine(
        onnx_path=onnx_path,
        model_version=model_version,
        threshold=threshold,
        temperature=temperature,
    )


def execute_job(
    job_id: str,
    db: Session,
    storage: StorageProtocol,
    settings: Settings,
    engine: Optional[ONNXDeepfakeEngine] = None,
) -> Job:
    job = db.query(Job).filter(Job.id == job_id).first()
    if job is None:
        raise ValueError(f"Job not found: {job_id}")

    _apply_worker_memory_limit(settings.worker_max_memory_mb)
    job.status = "processing"
    job.error = None
    db.commit()

    try:
        with tempfile.TemporaryDirectory(prefix=f"job_{job_id}_") as tmp_dir:
            suffix = Path(job.storage_key).suffix or ".mp4"
            local_video = Path(tmp_dir) / f"input{suffix}"
            storage.download_file(job.storage_key, local_video)

            validate_media_file(
                local_video,
                max_upload_bytes=settings.max_upload_bytes,
                max_duration_sec=settings.max_video_duration_sec,
                max_height=settings.max_video_height,
                max_fps=settings.max_video_fps,
            )

            infer_engine = engine or _get_engine(
                settings.onnx_model_path,
                settings.model_version,
                settings.inference_threshold,
                settings.inference_temperature,
            )
            result = infer_engine.predict_video(local_video)

        job.result_json = result
        job.model_version = str(result.get("model_version", settings.model_version))
        job.status = "no_face" if result.get("status") == "no_face" else "completed"
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(job)
        return job
    except UploadValidationError as exc:
        job.status = "failed"
        job.error = str(exc)
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(job)
        return job
    except Exception as exc:
        logger.exception("Worker error processing job %s", job_id)
        job.status = "failed"
        job.error = f"Inference failed: {exc}"
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(job)
        return job


def process_video_job(job_id: str) -> str:
    """RQ task entrypoint executed inside the worker process."""
    settings = get_settings()
    storage = S3Storage(settings)
    db = SessionLocal()
    try:
        job = execute_job(job_id=job_id, db=db, storage=storage, settings=settings)
        return job.status
    finally:
        db.close()
