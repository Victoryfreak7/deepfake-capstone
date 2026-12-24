from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Deepfake Detector Capstone API"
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

    onnx_model_path: str = "artifacts/vtt_detector.onnx"
    model_version: str = "vtt-v1-untrained"
    inference_threshold: float = 0.5
    inference_temperature: float = 1.0

    # Local-dev-only settings (only active when environment == "local_dev")
    local_storage_dir: str = "artifacts/local_dev/storage"
    local_api_base_url: str = "http://localhost:8000"

    explainer_api_key: str = ""
    explainer_base_url: str = "https://api.openai.com/v1"
    explainer_model: str = "gpt-4o-mini"

    def parsed_cors_origins(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
