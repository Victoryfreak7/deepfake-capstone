from __future__ import annotations

import json
import logging
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(tags=["benchmarks"])

_STRIP_KEYS = frozenset({"validation_outputs", "test_outputs"})
_BASENAME_KEYS = frozenset({"path", "video_path", "image_path"})


class V1Benchmarks(BaseModel):
    baseline: Optional[Dict[str, Any]] = None
    ablation: Optional[Dict[str, Any]] = None
    robustness: Optional[Dict[str, Any]] = None
    calibration: Optional[Dict[str, Any]] = None
    onnx_benchmark: Optional[Dict[str, Any]] = None
    cross_dataset: Optional[Dict[str, Any]] = None


class V2Benchmarks(BaseModel):
    baseline: Optional[Dict[str, Any]] = None
    vtt_appearance_only_seed42: Optional[Dict[str, Any]] = None
    vtt_fused_seed42: Optional[Dict[str, Any]] = None
    onnx_benchmark: Optional[Dict[str, Any]] = None


class ProtocolV1Benchmarks(BaseModel):
    release_manifest: Optional[Dict[str, Any]] = None
    aggregate: Optional[Dict[str, Any]] = None
    onnx_benchmark: Optional[Dict[str, Any]] = None
    ffpp_val_summary: Optional[Dict[str, Any]] = None
    celebdf_eval_lock: Optional[Dict[str, Any]] = None


class ImageV1Benchmarks(BaseModel):
    baseline: Optional[Dict[str, Any]] = None
    onnx_benchmark: Optional[Dict[str, Any]] = None
    distill_v2: Optional[Dict[str, Any]] = None


class OODWebcamScores(BaseModel):
    v1_fused_seed999_haar: float
    v1_baseline_haar: float
    v2_baseline_yunet: float
    v2_appearance_only_yunet: float
    v2_fused_yunet: float
    v3_baseline_ffpp_yunet_top_k: Optional[float] = None
    v3_baseline_ffpp_yunet_mean: Optional[float] = None
    v3_vtt_fused_ffpp_yunet_top_k: Optional[float] = None
    v3_vtt_fused_ffpp_yunet_mean: Optional[float] = None


class OODWebcamCheck(BaseModel):
    faces_detected: str
    detectors_tested: list[str]
    scores: OODWebcamScores
    note: str


class BenchmarksResponse(BaseModel):
    protocol_v1: ProtocolV1Benchmarks
    image_v1: ImageV1Benchmarks
    v1: V1Benchmarks
    v2: V2Benchmarks
    ood_webcam_check: OODWebcamCheck


def get_repo_root() -> Path:
    """Resolve repository root relative to backend/app/api/v1/benchmarks.py."""
    return Path(__file__).resolve().parents[4]


def _sanitize_value(value: Any, key_name: Optional[str] = None) -> Any:
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in value.items():
            if k in _STRIP_KEYS:
                continue
            cleaned[k] = _sanitize_value(v, key_name=str(k))
        return cleaned

    if isinstance(value, list):
        return [_sanitize_value(item, key_name=key_name) for item in value]

    if isinstance(value, str):
        normalized = value.replace("\\", "/")
        is_abs_posix = normalized.startswith("/")
        is_abs_win = len(normalized) >= 3 and normalized[1:3] == ":/"
        is_file_uri = normalized.startswith("file://")
        if is_abs_posix or is_abs_win or is_file_uri or key_name in _BASENAME_KEYS:
            if "/" in normalized:
                return PurePosixPath(normalized).name
        return value

    return value


def _load_sanitized_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to load benchmark artifact %s: %s", path.name, exc)
        return None
    if not isinstance(raw, dict):
        return None
    sanitized = _sanitize_value(raw)
    return sanitized if isinstance(sanitized, dict) else None


def _build_ood_webcam_check() -> OODWebcamCheck:
    return OODWebcamCheck(
        faces_detected="16/16 (v1/v2) · 32/32 overlapping clips (v3)",
        detectors_tested=["haar", "yunet"],
        scores=OODWebcamScores(
            v1_fused_seed999_haar=0.9924,
            v1_baseline_haar=0.8566,
            v2_baseline_yunet=0.4665,
            v2_appearance_only_yunet=0.9913,
            v2_fused_yunet=0.7534,
            v3_baseline_ffpp_yunet_top_k=0.6262,
            v3_baseline_ffpp_yunet_mean=0.3114,
            v3_vtt_fused_ffpp_yunet_top_k=0.4380,
            v3_vtt_fused_ffpp_yunet_mean=0.1157,
        ),
        note="Single self-recorded real MacBook .mov clip; statistical domain-shift check, not benchmark accuracy",
    )


@router.get("/benchmarks", response_model=BenchmarksResponse)
def get_benchmarks(repo_root: Path = Depends(get_repo_root)) -> BenchmarksResponse:
    proto_dir = repo_root / "ml" / "results_protocol_v1"
    image_dir = repo_root / "ml" / "results_images"
    v1_dir = repo_root / "ml" / "results"
    v2_dir = repo_root / "ml" / "results_v2"

    return BenchmarksResponse(
        protocol_v1=ProtocolV1Benchmarks(
            release_manifest=_load_sanitized_json(proto_dir / "release_manifest.json"),
            aggregate=_load_sanitized_json(proto_dir / "protocol_v1_aggregate.json"),
            onnx_benchmark=_load_sanitized_json(proto_dir / "onnx_benchmark.json"),
            ffpp_val_summary=_load_sanitized_json(proto_dir / "ffpp_val_summary.json"),
            celebdf_eval_lock=_load_sanitized_json(proto_dir / "celebdf_eval.lock.json"),
        ),
        image_v1=ImageV1Benchmarks(
            baseline=_load_sanitized_json(image_dir / "image_baseline.json"),
            onnx_benchmark=_load_sanitized_json(image_dir / "onnx_benchmark.json"),
            distill_v2=_load_sanitized_json(repo_root / "ml" / "results_images_v2" / "distill_report.json"),
        ),
        v1=V1Benchmarks(
            baseline=_load_sanitized_json(v1_dir / "baseline.json"),
            ablation=_load_sanitized_json(v1_dir / "ablation.json"),
            robustness=_load_sanitized_json(v1_dir / "robustness.json"),
            calibration=_load_sanitized_json(v1_dir / "calibration.json"),
            onnx_benchmark=_load_sanitized_json(v1_dir / "onnx_benchmark.json"),
            cross_dataset=_load_sanitized_json(v1_dir / "cross_dataset.json"),
        ),
        v2=V2Benchmarks(
            baseline=_load_sanitized_json(v2_dir / "baseline.json"),
            vtt_appearance_only_seed42=_load_sanitized_json(v2_dir / "vtt_appearance_only_seed42.json"),
            vtt_fused_seed42=_load_sanitized_json(v2_dir / "vtt_fused_seed42.json"),
            onnx_benchmark=_load_sanitized_json(v2_dir / "onnx_benchmark.json"),
        ),
        ood_webcam_check=_build_ood_webcam_check(),
    )
