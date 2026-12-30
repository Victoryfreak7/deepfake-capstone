from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from backend.app.api.v1.router import v1_router
from backend.app.core.config import get_settings
from backend.app.core.model_release import verify_runtime_release
from backend.app.core.security import limiter
from backend.app.core.storage import get_storage_backend

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    if settings.environment == "production" and (
        "insecure" in settings.jwt_secret_key or len(settings.jwt_secret_key) < 32
    ):
        raise RuntimeError("Refusing to start production server with default or weak JWT_SECRET_KEY.")
    if (
        (settings.storage_backend or "").strip().lower() == "vercel_blob"
        and settings.onnx_model_blob_key.strip()
        and not Path(settings.onnx_model_path).is_file()
    ):
        logger.info(
            "Fetching private ONNX model artifact '%s' from Vercel Blob to %s",
            settings.onnx_model_blob_key,
            settings.onnx_model_path,
        )
        storage = get_storage_backend(settings)
        storage.download_file(settings.onnx_model_blob_key.strip(), Path(settings.onnx_model_path))
    if (
        (settings.storage_backend or "").strip().lower() == "vercel_blob"
        and settings.image_onnx_model_blob_key.strip()
        and settings.image_onnx_model_path.strip()
        and not Path(settings.image_onnx_model_path).is_file()
    ):
        from backend.app.core.model_release import _sha256

        img_dest = Path(settings.image_onnx_model_path.strip())
        logger.info(
            "Fetching private image ONNX artifact '%s' from Vercel Blob to %s",
            settings.image_onnx_model_blob_key,
            img_dest,
        )
        storage = get_storage_backend(settings)
        storage.download_file(settings.image_onnx_model_blob_key.strip(), img_dest)
        expected = settings.image_onnx_model_sha256.lower().strip()
        if expected and _sha256(img_dest) != expected:
            img_dest.unlink(missing_ok=True)
            raise RuntimeError("Downloaded image ONNX artifact failed SHA-256 verification.")
    if settings.environment == "production":
        verify_runtime_release(settings)
    if settings.environment not in {"test"}:
        try:
            storage = get_storage_backend(settings)
            storage.ensure_bucket_exists(settings.parsed_cors_origins())
        except Exception as exc:
            logger.warning("Unable to ensure storage backend at startup: %s", exc)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.parsed_cors_origins(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    app.include_router(v1_router)
    return app


app = create_app()
