from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ALLOWED_CONTAINERS = {"mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_MEDIA_EXTENSIONS = ALLOWED_VIDEO_EXTENSIONS | ALLOWED_IMAGE_EXTENSIONS
ALLOWED_VIDEO_CONTENT_TYPES = {"video/mp4", "video/quicktime", "video/webm"}
ALLOWED_IMAGE_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_CONTENT_TYPES = ALLOWED_VIDEO_CONTENT_TYPES | ALLOWED_IMAGE_CONTENT_TYPES
ISO_BMFF_BRANDS = {b"isom", b"iso2", b"mp41", b"mp42", b"avc1", b"M4V ", b"qt  ", b"MSNV", b"dash", b"f4v "}


def is_image_extension(ext: str) -> bool:
    return ext.lower() in ALLOWED_IMAGE_EXTENSIONS


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails security, signature, or media constraint checks."""


@dataclass(frozen=True)
class MediaProbeInfo:
    container: str
    duration_sec: float
    width: int
    height: int
    fps: float
    size_bytes: int


def inspect_magic_signature(file_path: Path) -> str:
    """
    Validate container signature from leading magic bytes without trusting file extensions.
    Returns 'mp4_mov' or 'webm' or raises UploadValidationError.
    """
    header = file_path.read_bytes()[:4096]
    if len(header) < 12:
        raise UploadValidationError("File is too small or empty to be a valid video.")

    # ISO BMFF (MP4 / MOV): size(4 bytes) + b"ftyp" + brand(4 bytes)
    if header[4:8] == b"ftyp":
        brand = header[8:12]
        if brand in ISO_BMFF_BRANDS or brand.isalnum() or brand.rstrip(b" ").isalnum():
            return "mp4_mov"
        raise UploadValidationError("Unsupported ISO BMFF media brand.")

    # WebM / EBML: starts with 0x1A 0x45 0xDF 0xA3 and declares DocType 'webm'
    if header[:4] == b"\x1a\x45\xdf\xa3":
        if b"webm" in header.lower():
            return "webm"
        raise UploadValidationError("EBML container is not a valid WebM stream.")

    # Still image signatures: JPEG, PNG, WebP
    if header[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if header[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "webp"

    raise UploadValidationError(
        "Invalid or unsupported file signature. Allowed formats: MP4, MOV, WebM, JPG, PNG, WebP."
    )


def _parse_fps(rate_str: Optional[str]) -> float:
    if not rate_str or rate_str in {"0/0", "0"}:
        return 0.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", maxsplit=1)
        den = float(den_s)
        return float(num_s) / den if den > 0 else 0.0
    return float(rate_str)


def probe_media_with_ffprobe(file_path: Path, timeout_sec: int = 10) -> MediaProbeInfo:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
        raise UploadValidationError("Media inspection timed out.") from exc

    if proc.returncode != 0 or not proc.stdout.strip():
        raise UploadValidationError("ffprobe failed to inspect media stream.")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise UploadValidationError("Invalid ffprobe metadata output.") from exc

    fmt = data.get("format") or {}
    format_name = str(fmt.get("format_name") or "").lower()
    if format_name not in ALLOWED_CONTAINERS:
        raise UploadValidationError(f"Disallowed media container '{format_name}'. Allowed: MP4, MOV, WebM.")

    streams = [s for s in (data.get("streams") or []) if s.get("codec_type") == "video"]
    if not streams:
        raise UploadValidationError("No valid video stream found in file.")

    vstream = streams[0]
    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise UploadValidationError("Video stream has invalid dimensions.")

    duration = float(fmt.get("duration") or vstream.get("duration") or 0.0)
    if duration <= 0.0:
        raise UploadValidationError("Video duration missing or zero.")

    fps = _parse_fps(vstream.get("avg_frame_rate")) or _parse_fps(vstream.get("r_frame_rate"))
    if fps <= 0.0:
        fps = 30.0

    size_bytes = file_path.stat().st_size
    return MediaProbeInfo(
        container=format_name,
        duration_sec=duration,
        width=width,
        height=height,
        fps=fps,
        size_bytes=size_bytes,
    )


def validate_media_file(
    file_path: Path,
    max_upload_bytes: int = 104_857_600,
    max_duration_sec: float = 60.0,
    max_height: int = 1080,
    max_fps: float = 60.0,
    ffprobe_timeout_sec: int = 10,
) -> MediaProbeInfo:
    if not file_path.exists():
        raise UploadValidationError("Uploaded video file not found.")

    size_bytes = file_path.stat().st_size
    if size_bytes <= 0:
        raise UploadValidationError("Uploaded file is empty.")
    if size_bytes > max_upload_bytes:
        raise UploadValidationError(f"File exceeds maximum size limit ({max_upload_bytes} bytes).")

    sig = inspect_magic_signature(file_path)
    if sig in {"jpeg", "png", "webp"}:
        import cv2

        img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
        if img is None:
            raise UploadValidationError("Uploaded image file could not be decoded.")
        height, width = img.shape[:2]
        if width <= 0 or height <= 0:
            raise UploadValidationError("Image has invalid dimensions.")
        return MediaProbeInfo(
            container=sig,
            duration_sec=0.0,
            width=int(width),
            height=int(height),
            fps=0.0,
            size_bytes=size_bytes,
        )

    info = probe_media_with_ffprobe(file_path, timeout_sec=ffprobe_timeout_sec)

    if sig == "webm" and "webm" not in info.container:
        raise UploadValidationError("File signature/container mismatch for WebM.")
    if sig == "mp4_mov" and "mp4" not in info.container and "mov" not in info.container:
        raise UploadValidationError("File signature/container mismatch for MP4/MOV.")

    if info.duration_sec > max_duration_sec:
        raise UploadValidationError(
            f"Video duration {info.duration_sec:.2f}s exceeds maximum {max_duration_sec:.0f}s limit."
        )
    # Enforce 1080p ceiling (supports both landscape 1920x1080 and portrait 1080x1920)
    if min(info.width, info.height) > max_height or max(info.width, info.height) > 1920:
        raise UploadValidationError(
            f"Video resolution {info.width}x{info.height} exceeds 1080p limit."
        )
    if info.fps > max_fps + 0.01:
        raise UploadValidationError(
            f"Video frame rate {info.fps:.2f} fps exceeds maximum {max_fps:.0f} fps limit."
        )
    return info
