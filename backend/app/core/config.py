from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "VeritasScan Screening API"
    environment: str = "development"

    database_url: str = "postgresql+psycopg2://deepfake:change-me-local-dev-only@localhost:5432/deepfake_capstone"
    redis_url: str = "redis://localhost:6379/0"
    rq_queue_name: str = "inference"

    s3_endpoint_url: str = "http://localhost:9000"
    s3_public_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin123"
    s3_bucket: str = "deepfake-uploads"
    s3_region: str = "us-east-1"

    jwt_secret_key: str = "dev-only-insecure-secret-override-via-env"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    max_upload_bytes: int = 104_857_600  # 100 MiB
    max_video_duration_sec: float = 60.0
    max_video_height: int = 1080
    max_video_fps: float = 60.0
    video_expiry_hours: int = 24
    worker_max_memory_mb: int = 2048
    worker_timeout_sec: int = 180

    # Runtime model-release package. GET /v1/model-release publishes the
    # effective, path-safe configuration used by the worker.
    model_release_id: str = "baseline-v3-ffpp-celebdf"
    model_version: str = "baseline-v3-ffpp-yunet-fp32"
    model_architecture: str = "efficientnet_b0_frame_avg"
    model_benchmark_dataset: str = "FaceForensics++ c23 (val) / Celeb-DF v2 (untouched once)"
    model_benchmark_result: str = "ml/results_protocol_v1/protocol_v1_aggregate.json"
    onnx_model_path: str = "artifacts/baseline_v3_ffpp.onnx"
    onnx_model_sha256: str = "41224b83e6ceb7cbb34852f9c8e1e9ba52a7dc9a626635b074750b6d0d9816a5"

    inference_num_frames: int = 16
    inference_clip_stride: int = 8
    inference_image_size: int = 224
    inference_face_margin: float = 0.15
    inference_min_detected_frames: int = 1
    inference_min_face_size: int = 40
    inference_face_detector: str = "yunet"
    inference_yunet_model_path: str = "/app/models/models/face_detection_yunet_2023mar.onnx"
    inference_yunet_model_sha256: str = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    inference_face_score_threshold: float = 0.6
    inference_clip_aggregation: str = "top_k_mean"
    inference_top_k_fraction: float = 0.25
    # baseline-v3-ffpp-celebdf validation-selected F1-optimal threshold (FF++ val).
    inference_threshold: float = 0.64
    inference_temperature: float = 1.0
    inference_uncertain_low: float = 0.35
    inference_uncertain_high: float = 0.65

    # Optional dedicated still-image model (routes .jpg/.jpeg/.png/.webp when present)
    image_model_version: str = "image-v1-140k-genimage-b0"
    image_onnx_model_path: str = ""
    image_onnx_model_blob_key: str = ""
    image_onnx_model_sha256: str = ""
    image_inference_threshold: float = 0.52

    # Optional Modal L4 GPU endpoint for the v2 DINOv2-L + OpenCLIP-L still-image ensemble
    modal_image_endpoint_url: str = ""
    modal_image_api_key: str = ""

    # Storage & execution mode overrides (defaults preserve S3 + RQ behavior)
    storage_backend: str = ""  # "", "s3", "local_dev", "vercel_blob"
    execution_mode: str = ""  # "", "rq", "local_bg", "inline"
    blob_read_write_token: str = ""
    onnx_model_blob_key: str = ""

    # Local-dev-only settings (only active when environment == "local_dev")
    local_storage_dir: str = "artifacts/local_dev/storage"
    local_api_base_url: str = "http://localhost:8000"

    explainer_api_key: str = ""
    explainer_base_url: str = "https://api.openai.com/v1"
    explainer_model: str = "gpt-4o-mini"

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: str) -> str:
        if isinstance(value, str):
            if value.startswith("postgres://"):
                return "postgresql+psycopg2://" + value[len("postgres://") :]
            if value.startswith("postgresql://"):
                return "postgresql+psycopg2://" + value[len("postgresql://") :]
        return value

    def parsed_cors_origins(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
