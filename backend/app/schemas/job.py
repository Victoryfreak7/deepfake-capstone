from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CreateJobRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    content_type: str = Field(default="video/mp4")
    consent: bool = Field(...)


class PresignedPostPayload(BaseModel):
    url: str
    fields: Dict[str, str]


class JobResponse(BaseModel):
    id: str
    owner_id: str
    status: str
    storage_key: str
    model_version: str
    result_json: Optional[Dict[str, Any]] = None
    explanation_json: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    consent_at: datetime
    expires_at: datetime
    created_at: datetime
    completed_at: Optional[datetime] = None


class CreateJobResponse(BaseModel):
    job: JobResponse
    upload: PresignedPostPayload
    max_upload_bytes: int


class VideoUrlResponse(BaseModel):
    url: str
    expires_in_seconds: int


class JobListResponse(BaseModel):
    jobs: List[JobResponse]
