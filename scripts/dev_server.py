#!/usr/bin/env python3
"""
Standalone macOS/local development runner for the Deepfake Detector backend.

Runs FastAPI + SQLite + LocalDiskStorage + in-process BackgroundTasks worker
with an auto-generated dummy ONNX model when no trained ONNX file exists yet,
requiring zero Docker, PostgreSQL, Redis, or MinIO installation.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def configure_local_dev_env(host: str, port: int) -> tuple[Path, bool]:
    """Configure explicit local_dev environment defaults before importing backend settings."""
    local_dir = REPO_ROOT / "artifacts" / "local_dev"
    db_path = local_dir / "dev.db"
    default_storage_dir = local_dir / "storage"

    browser_host = "localhost" if host in {"127.0.0.1", "0.0.0.0"} else host
    os.environ.setdefault("ENVIRONMENT", "local_dev")
    if "DATABASE_URL" not in os.environ:
        local_dir.mkdir(parents=True, exist_ok=True)
        os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"
    if "LOCAL_STORAGE_DIR" not in os.environ:
        default_storage_dir.mkdir(parents=True, exist_ok=True)
        os.environ["LOCAL_STORAGE_DIR"] = str(default_storage_dir)
    os.environ.setdefault("LOCAL_API_BASE_URL", f"http://{browser_host}:{port}")
    os.environ.setdefault(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    )

    from backend.app.core.dummy_onnx import ensure_dummy_onnx_model

    generated_dummy = False
    explicit_onnx = os.environ.get("ONNX_MODEL_PATH")
    default_v3 = REPO_ROOT / "artifacts" / "baseline_v3_ffpp.onnx"
    default_v1 = REPO_ROOT / "artifacts" / "vtt_detector.onnx"
    default_yunet = REPO_ROOT / "artifacts" / "models" / "face_detection_yunet_2023mar.onnx"
    if explicit_onnx:
        onnx_path = Path(explicit_onnx)
        if not onnx_path.exists():
            ensure_dummy_onnx_model(onnx_path)
            os.environ.setdefault("MODEL_VERSION", "vtt-v1-local-dummy")
            os.environ.setdefault("ONNX_MODEL_SHA256", "")
            os.environ.setdefault("INFERENCE_FACE_DETECTOR", "haar")
            generated_dummy = True
    elif default_v3.exists() and default_yunet.exists():
        onnx_path = default_v3
        os.environ["ONNX_MODEL_PATH"] = str(onnx_path)
        os.environ.setdefault("MODEL_RELEASE_ID", "baseline-v3-ffpp-celebdf")
        os.environ.setdefault("MODEL_VERSION", "baseline-v3-ffpp-yunet-fp32")
        os.environ.setdefault("MODEL_ARCHITECTURE", "efficientnet_b0_frame_avg")
        os.environ.setdefault("INFERENCE_FACE_DETECTOR", "yunet")
        os.environ.setdefault("INFERENCE_YUNET_MODEL_PATH", str(default_yunet))
        os.environ.setdefault("INFERENCE_THRESHOLD", "0.64")
    elif default_v1.exists():
        onnx_path = default_v1
        os.environ["ONNX_MODEL_PATH"] = str(onnx_path)
        os.environ.setdefault("MODEL_RELEASE_ID", "vtt-v1-dfdc-haar-fp32")
        os.environ.setdefault("MODEL_VERSION", "vtt-v1-dfdc-fp32")
        os.environ.setdefault("MODEL_ARCHITECTURE", "dual_stream_vtt")
        os.environ.setdefault("MODEL_BENCHMARK_DATASET", "DFDC train_sample_videos (400-video subset)")
        os.environ.setdefault("MODEL_BENCHMARK_RESULT", "ml/results/vtt_fused_seed999.json")
        os.environ.setdefault("ONNX_MODEL_SHA256", "8b66ab7ab841f769fffe9620bf0fef7a9c65f80b584246f3cdd6fb82e860fae3")
        os.environ.setdefault("INFERENCE_FACE_DETECTOR", "haar")
        os.environ.setdefault("INFERENCE_THRESHOLD", "0.11")
    else:
        onnx_path = local_dir / "dummy_vtt_detector.onnx"
        if not onnx_path.exists():
            ensure_dummy_onnx_model(onnx_path)
            generated_dummy = True
        os.environ["ONNX_MODEL_PATH"] = str(onnx_path)
        os.environ.setdefault("MODEL_VERSION", "vtt-v1-local-dummy")
        os.environ.setdefault("ONNX_MODEL_SHA256", "")
        os.environ.setdefault("INFERENCE_FACE_DETECTOR", "haar")

    return onnx_path, generated_dummy


def run_migrations() -> None:
    from alembic import command
    from alembic.config import Config as AlembicConfig

    alembic_cfg = AlembicConfig(str(REPO_ROOT / "backend" / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "alembic"))
    command.upgrade(alembic_cfg, "head")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local-dev backend without Docker/MinIO/Redis.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    parser.add_argument("--check", action="store_true", help="Initialize DB/storage/app and exit 0")
    args = parser.parse_args()

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    os.chdir(REPO_ROOT)

    if not shutil.which("ffprobe"):
        print(
            "WARNING: 'ffprobe' not found on PATH. Video upload validation requires ffmpeg/ffprobe "
            "(macOS: brew install ffmpeg).",
            file=sys.stderr,
        )

    onnx_path, generated_dummy = configure_local_dev_env(args.host, args.port)
    run_migrations()

    from backend.app.core.config import get_settings
    from backend.app.core.storage import get_storage_backend
    from backend.app.main import app

    settings = get_settings()
    get_storage_backend(settings).ensure_bucket_exists(settings.parsed_cors_origins())

    model_label = f"{onnx_path} ({'auto-generated dummy' if generated_dummy else 'existing'})"
    print("============================================================")
    print("Deepfake Detector Local Dev Server (macOS / no-Docker mode)")
    print(f"  Environment : {settings.environment}")
    print(f"  API URL     : http://{args.host}:{args.port} (docs: /docs)")
    print(f"  Database    : {settings.database_url}")
    print(f"  Storage dir : {settings.local_storage_dir}")
    print(f"  ONNX model  : {model_label}")
    print(f"  Model ver.  : {settings.model_version}")
    print("  Worker      : in-process BackgroundTasks (when Redis/RQ is idle)")
    print("  Frontend    : cd frontend && npm run dev")
    print("============================================================")

    if args.check:
        assert app.title
        return

    import uvicorn

    uvicorn.run("backend.app.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
