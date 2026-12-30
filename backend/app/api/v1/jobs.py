from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session, sessionmaker

from backend.app.api.deps import get_current_user, get_owned_job, get_storage
from backend.app.core.config import Settings, get_settings
from backend.app.core.security import limiter
from backend.app.core.storage import StorageProtocol
from backend.app.db.models import Job, User
from backend.app.db.session import get_db
from backend.app.schemas.explanation import ExplanationOutput
from backend.app.schemas.job import (
    CreateJobRequest,
    CreateJobResponse,
    JobListResponse,
    JobResponse,
    PresignedPostPayload,
    VideoUrlResponse,
)
from backend.app.services.cleanup import cleanup_expired_jobs, delete_job_and_artifacts
from backend.app.services.explainer import generate_grounded_explanation
from backend.app.services.validation import ALLOWED_CONTENT_TYPES, ALLOWED_MEDIA_EXTENSIONS
from backend.app.worker.queue import get_task_queue

router = APIRouter(prefix="/jobs", tags=["jobs"])


def _has_active_redis_worker(settings: Settings) -> bool:
    try:
        from redis import Redis
        from rq import Queue, Worker

        conn = Redis.from_url(settings.redis_url, socket_connect_timeout=0.3, socket_timeout=0.3)
        conn.ping()
        queue = Queue(name=settings.rq_queue_name, connection=conn)
        return Worker.count(queue=queue) > 0
    except Exception:
        return False


def get_enqueue_fn(
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings),
    storage: StorageProtocol = Depends(get_storage),
    db: Session = Depends(get_db),
) -> Callable[[str], str]:
    def _enqueue(job_id: str) -> str:
        exec_mode = (settings.execution_mode or "").strip().lower()
        if exec_mode == "inline":
            from backend.app.worker.tasks import execute_job

            execute_job(
                job_id=job_id,
                db=db,
                storage=storage,
                settings=settings,
            )
            return f"inline-{job_id}"

        if exec_mode == "local_bg" or (
            settings.environment == "local_dev" and not _has_active_redis_worker(settings)
        ):
            from backend.app.worker.tasks import process_video_job

            session_factory = sessionmaker(
                bind=db.get_bind(),
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
            )
            background_tasks.add_task(
                process_video_job,
                job_id,
                settings=settings,
                storage=storage,
                session_factory=session_factory,
            )
            return f"local-{job_id}"

        queue = get_task_queue(settings)
        rq_job = queue.enqueue(
            "backend.app.worker.tasks.process_video_job",
            job_id,
            job_timeout=settings.worker_timeout_sec,
        )
        return rq_job.id

    return _enqueue


def _to_job_response(job: Job) -> JobResponse:
    return JobResponse(
        id=job.id,
        owner_id=job.owner_id,
        status=job.status,
        storage_key=job.storage_key,
        model_version=job.model_version,
        result_json=job.result_json,
        explanation_json=job.explanation_json,
        error=job.error,
        consent_at=job.consent_at,
        expires_at=job.expires_at,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.post("", response_model=CreateJobResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("20/minute")
def create_job(
    request: Request,
    body: CreateJobRequest,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
    storage: StorageProtocol = Depends(get_storage),
) -> CreateJobResponse:
    if not body.consent:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Explicit upload and processing consent is required.",
        )

    ext = Path(body.filename).suffix.lower()
    if ext not in ALLOWED_MEDIA_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file extension. Allowed: .mp4, .mov, .webm, .jpg, .jpeg, .png, .webp.",
        )
    if body.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported content type. Allowed: video/mp4, video/quicktime, video/webm, image/jpeg, image/png, image/webp.",
        )

    job_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    expires = now + timedelta(hours=settings.video_expiry_hours)
    storage_key = f"uploads/{current_user.id}/{job_id}/source{ext}"
    derived_prefix = f"derived/{current_user.id}/{job_id}/"

    if (settings.storage_backend or "").strip().lower() == "vercel_blob":
        try:
            cleanup_expired_jobs(db, storage)
        except Exception:
            pass

    presigned = storage.create_presigned_post(
        key=storage_key,
        max_bytes=settings.max_upload_bytes,
        content_type=body.content_type,
        expires_in=300,
    )
    if presigned.get("fields", {}).get("provider") == "vercel_blob":
        presigned["fields"]["job_id"] = job_id

    job = Job(
        id=job_id,
        owner_id=current_user.id,
        status="pending_upload",
        storage_key=storage_key,
        derived_prefix=derived_prefix,
        model_version=settings.model_version,
        consent_at=now,
        expires_at=expires,
        created_at=now,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    return CreateJobResponse(
        job=_to_job_response(job),
        upload=PresignedPostPayload(url=presigned["url"], fields=presigned["fields"]),
        max_upload_bytes=settings.max_upload_bytes,
    )


_STALE_INLINE_SECONDS = 360


def _reconcile_stale_inline_jobs(db: Session, settings: Settings, owner_id: str) -> None:
    """Mark inline jobs orphaned by container SIGKILL/timeout as failed so UI stops polling."""
    if (settings.execution_mode or "").strip().lower() != "inline":
        return
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=_STALE_INLINE_SECONDS)
    stuck = (
        db.query(Job)
        .filter(Job.owner_id == owner_id, Job.status.in_(("queued", "processing")))
        .all()
    )
    changed = False
    for job in stuck:
        created = job.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        if created < cutoff:
            job.status = "failed"
            job.error = "Analysis was interrupted (timeout or memory limit). Please retry or delete this job."
            job.completed_at = now
            changed = True
    if changed:
        db.commit()


@router.get("", response_model=JobListResponse)
def list_jobs(
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> JobListResponse:
    _reconcile_stale_inline_jobs(db, settings, current_user.id)
    jobs = (
        db.query(Job)
        .filter(Job.owner_id == current_user.id)
        .order_by(Job.created_at.desc())
        .limit(50)
        .all()
    )
    return JobListResponse(jobs=[_to_job_response(j) for j in jobs])


@router.post("/{job_id}/start", response_model=JobResponse)
@limiter.limit("20/minute")
def start_job(
    request: Request,
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: StorageProtocol = Depends(get_storage),
    enqueue_fn: Callable[[str], str] = Depends(get_enqueue_fn),
) -> JobResponse:
    job = get_owned_job(job_id, current_user, db)
    if job.status not in {"pending_upload", "failed"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job cannot be started from status '{job.status}'.",
        )
    if not storage.object_exists(job.storage_key):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file not found in storage yet.",
        )

    job.status = "queued"
    job.error = None
    db.commit()
    db.refresh(job)
    enqueue_fn(job.id)
    db.refresh(job)
    return _to_job_response(job)


@router.get("/{job_id}", response_model=JobResponse)
def get_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> JobResponse:
    _reconcile_stale_inline_jobs(db, settings, current_user.id)
    job = get_owned_job(job_id, current_user, db)
    return _to_job_response(job)


@router.get("/{job_id}/video-url", response_model=VideoUrlResponse)
def get_video_playback_url(
    job_id: str,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
    storage: StorageProtocol = Depends(get_storage),
) -> VideoUrlResponse:
    job = get_owned_job(job_id, current_user, db)
    if not storage.object_exists(job.storage_key):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video object no longer exists.")
    if (settings.storage_backend or "").strip().lower() == "vercel_blob":
        return VideoUrlResponse(url=f"/api/blob-video-url?job_id={job.id}", expires_in_seconds=300)
    return VideoUrlResponse(url=storage.create_presigned_get(job.storage_key, expires_in=300), expires_in_seconds=300)


@router.post("/{job_id}/explain", response_model=ExplanationOutput)
@limiter.limit("30/minute")
def explain_job(
    request: Request,
    job_id: str,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> ExplanationOutput:
    job = get_owned_job(job_id, current_user, db)
    if not job.result_json:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Job has no inference result yet.")

    explanation = generate_grounded_explanation(job.result_json, settings=settings)
    job.explanation_json = explanation.model_dump()
    db.commit()
    return explanation


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: StorageProtocol = Depends(get_storage),
) -> None:
    job = get_owned_job(job_id, current_user, db)
    delete_job_and_artifacts(db, storage, job)
