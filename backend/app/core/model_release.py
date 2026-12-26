"""Runtime model-release metadata and artifact-integrity checks.

The worker must use the same detector, preprocessing, aggregation, threshold,
and ONNX artifact that are named in the public benchmark. Keeping this logic in
one module prevents values from drifting across Docker and local development.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

from backend.app.core.config import Settings


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_metadata(path_value: str, expected_sha256: str = "") -> Dict[str, Any]:
    path = Path(path_value)
    exists = path.is_file()
    actual_sha256 = _sha256(path) if exists else None
    expected = expected_sha256.lower().strip() or None
    return {
        "filename": path.name,
        "sha256": actual_sha256,
        "expected_sha256": expected,
        "integrity_verified": bool(exists and (expected is None or actual_sha256 == expected)),
    }


def runtime_release(settings: Settings) -> Dict[str, Any]:
    """Return safe, serializable release metadata; never expose local paths."""
    detector: Dict[str, Any] = {
        "name": settings.inference_face_detector,
        "min_face_size": settings.inference_min_face_size,
        "score_threshold": settings.inference_face_score_threshold,
    }
    if settings.inference_face_detector == "yunet":
        detector["artifact"] = _artifact_metadata(
            settings.inference_yunet_model_path,
            settings.inference_yunet_model_sha256,
        )

    return {
        "release_id": settings.model_release_id,
        "model_version": settings.model_version,
        "model": {
            "architecture": settings.model_architecture,
            "artifact": _artifact_metadata(settings.onnx_model_path, settings.onnx_model_sha256),
        },
        "preprocessing": {
            "num_frames": settings.inference_num_frames,
            "clip_stride": settings.inference_clip_stride,
            "image_size": settings.inference_image_size,
            "face_margin": settings.inference_face_margin,
            "min_detected_frames": settings.inference_min_detected_frames,
            "face_detector": detector,
        },
        "aggregation": {
            "method": settings.inference_clip_aggregation,
            "top_k_fraction": settings.inference_top_k_fraction,
        },
        "decision_policy": {
            "threshold": settings.inference_threshold,
            "temperature": settings.inference_temperature,
            "uncertain_low": settings.inference_uncertain_low,
            "uncertain_high": settings.inference_uncertain_high,
        },
        "benchmark": {
            "dataset": settings.model_benchmark_dataset,
            "result_artifact": settings.model_benchmark_result,
        },
    }


def verify_runtime_release(settings: Settings) -> None:
    """Fail closed when a configured production artifact is missing or changed."""
    release = runtime_release(settings)
    model_artifact = release["model"]["artifact"]
    if not model_artifact["integrity_verified"]:
        raise RuntimeError(
            "Configured ONNX model artifact is missing or fails its SHA-256 integrity check. "
            "Set a matching ONNX_MODEL_SHA256 for the selected model release."
        )
    detector_artifact = release["preprocessing"]["face_detector"].get("artifact")
    if detector_artifact is not None and not detector_artifact["integrity_verified"]:
        raise RuntimeError(
            "Configured YuNet artifact is missing or fails its SHA-256 integrity check. "
            "Set a matching INFERENCE_YUNET_MODEL_SHA256 for the selected model release."
        )
