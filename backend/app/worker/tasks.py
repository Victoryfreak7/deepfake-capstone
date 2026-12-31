from __future__ import annotations

import logging
import resource
import sys
import tempfile
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings, get_settings
from backend.app.core.dummy_onnx import ensure_dummy_onnx_model
from backend.app.core.model_release import verify_runtime_release
from backend.app.core.storage import StorageProtocol, get_storage_backend
from backend.app.db.models import Job
from backend.app.db.session import SessionLocal
from backend.app.services.c2pa import inspect_c2pa_metadata
from backend.app.services.validation import UploadValidationError, is_image_extension, validate_media_file
from ml.src.inference.engine import ONNXDeepfakeEngine

logger = logging.getLogger(__name__)
_LOCAL_DEV_LOCK = threading.Lock()


def _apply_worker_memory_limit(max_memory_mb: int) -> None:
    if max_memory_mb <= 0 or sys.platform == "darwin":
        return
    limit_bytes = max_memory_mb * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except Exception as exc:
        logger.warning("Unable to apply RLIMIT_AS=%dMB: %s", max_memory_mb, exc)


@lru_cache(maxsize=2)
def _get_engine(
    onnx_path: str,
    model_version: str,
    threshold: float,
    temperature: float,
    num_frames: int,
    stride: int,
    image_size: int,
    face_margin: float,
    min_detected_frames: int,
    clip_aggregation: str,
    top_k_fraction: float,
    uncertain_low: float,
    uncertain_high: float,
    face_detector: str,
    yunet_model_path: str,
    face_score_threshold: float,
    min_face_size: int,
) -> ONNXDeepfakeEngine:
    return ONNXDeepfakeEngine(
        onnx_path=onnx_path,
        model_version=model_version,
        threshold=threshold,
        temperature=temperature,
        num_frames=num_frames,
        stride=stride,
        image_size=image_size,
        face_margin=face_margin,
        min_detected_frames=min_detected_frames,
        clip_aggregation=clip_aggregation,
        top_k_fraction=top_k_fraction,
        uncertain_low=uncertain_low,
        uncertain_high=uncertain_high,
        face_detector=face_detector,
        yunet_model_path=yunet_model_path,
        face_score_threshold=face_score_threshold,
        min_face_size=min_face_size,
    )


@lru_cache(maxsize=2)
def _get_image_engine(
    onnx_path: str,
    model_version: str,
    threshold: float,
    image_size: int,
    face_margin: float,
    face_detector: str,
    yunet_model_path: str,
    face_score_threshold: float,
    min_face_size: int,
):
    from ml.src.inference.image_engine import ImageONNXEngine

    return ImageONNXEngine(
        onnx_path=onnx_path,
        model_version=model_version,
        threshold=threshold,
        image_size=image_size,
        face_margin=face_margin,
        face_detector=face_detector,
        yunet_model_path=yunet_model_path,
        face_score_threshold=face_score_threshold,
        min_face_size=min_face_size,
    )


def _score_image_via_modal(image_path: Path, settings: Settings) -> Optional[dict]:
    """Call optional Modal L4 GPU endpoint for v2 DINOv2-L + OpenCLIP-L image scoring."""
    url = (settings.modal_image_endpoint_url or "").strip()
    api_key = (settings.modal_image_api_key or "").strip()
    if not url or not api_key:
        return None
    import httpx

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            url,
            content=image_path.read_bytes(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/octet-stream"},
        )
        resp.raise_for_status()
        payload = resp.json()
        return payload if isinstance(payload, dict) else None


def execute_job(
    job_id: str,
    db: Session,
    storage: StorageProtocol,
    settings: Settings,
    engine: Optional[ONNXDeepfakeEngine] = None,
) -> Job:
    if settings.environment == "production":
        verify_runtime_release(settings)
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

            img_onnx = (
                Path(settings.image_onnx_model_path.strip())
                if settings.image_onnx_model_path.strip()
                else None
            )
            modal_res = (
                _score_image_via_modal(local_video, settings)
                if is_image_extension(suffix) and engine is None
                else None
            )
            if modal_res is not None:
                result = modal_res
            elif is_image_extension(suffix) and engine is None and img_onnx is not None and img_onnx.is_file():
                image_engine = _get_image_engine(
                    str(img_onnx),
                    settings.image_model_version,
                    settings.image_inference_threshold,
                    settings.inference_image_size,
                    settings.inference_face_margin,
                    settings.inference_face_detector,
                    settings.inference_yunet_model_path,
                    settings.inference_face_score_threshold,
                    settings.inference_min_face_size,
                )
                result = image_engine.predict_image(local_video)
            else:
                infer_engine = engine
                if infer_engine is None:
                    onnx_path = Path(settings.onnx_model_path)
                    if settings.environment == "local_dev" and not onnx_path.exists():
                        logger.info("Auto-generating tiny dummy ONNX model for local_dev at %s", onnx_path)
                        ensure_dummy_onnx_model(onnx_path)
                    infer_engine = _get_engine(
                        str(onnx_path),
                        settings.model_version,
                        settings.inference_threshold,
                        settings.inference_temperature,
                        settings.inference_num_frames,
                        settings.inference_clip_stride,
                        settings.inference_image_size,
                        settings.inference_face_margin,
                        settings.inference_min_detected_frames,
                        settings.inference_clip_aggregation,
                        settings.inference_top_k_fraction,
                        settings.inference_uncertain_low,
                        settings.inference_uncertain_high,
                        settings.inference_face_detector,
                        settings.inference_yunet_model_path,
                        settings.inference_face_score_threshold,
                        settings.inference_min_face_size,
                    )
                if is_image_extension(suffix):
                    result = infer_engine.predict_image(local_video)
                else:
                    result = infer_engine.predict_video(local_video)
            c2pa_meta = inspect_c2pa_metadata(local_video)
            meta = result.setdefault("metadata", {})
            if isinstance(meta, dict):
                meta["c2pa"] = c2pa_meta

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


def process_video_job(
    job_id: str,
    settings: Optional[Settings] = None,
    storage: Optional[StorageProtocol] = None,
    session_factory: Optional[sessionmaker[Session]] = None,
) -> str:
    """RQ task entrypoint (and in-process local_dev BackgroundTasks entrypoint)."""
    active_settings = settings or get_settings()
    active_storage = storage or get_storage_backend(active_settings)
    factory = session_factory or SessionLocal

    def _run() -> str:
        db = factory()
        try:
            job = execute_job(
                job_id=job_id,
                db=db,
                storage=active_storage,
                settings=active_settings,
            )
            return job.status
        finally:
            db.close()

    if active_settings.environment == "local_dev":
        with _LOCAL_DEV_LOCK:
            return _run()
    return _run()
