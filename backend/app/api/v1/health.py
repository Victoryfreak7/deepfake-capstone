from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.model_release import runtime_release
from backend.app.db.session import get_db

router = APIRouter(tags=["health"])


@router.get("/health")
def health(settings: Settings = Depends(get_settings), db: Session = Depends(get_db)) -> dict:
    db.execute(text("SELECT 1"))
    return {
        "status": "ok",
        "model_version": settings.model_version,
        "model_release_id": settings.model_release_id,
        "video_expiry_hours": settings.video_expiry_hours,
    }


@router.get("/model-release")
def model_release(settings: Settings = Depends(get_settings)) -> dict:
    """Public, path-safe inference package metadata for reproducibility."""
    return runtime_release(settings)
