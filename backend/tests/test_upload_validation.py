from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from backend.app.services.validation import UploadValidationError, validate_media_file


def _make_ffmpeg_clip(dst: Path, duration: float = 2.0, size: str = "160x120", fps: int = 15) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={size}:r={fps}:d={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(dst),
        ],
        check=True,
        timeout=20,
    )


def test_rejects_renamed_text_file(tmp_path: Path) -> None:
    fake_mp4 = tmp_path / "malicious.mp4"
    fake_mp4.write_text("This is actually plain text pretending to be an mp4!", encoding="utf-8")
    with pytest.raises(UploadValidationError, match="Invalid or unsupported file signature"):
        validate_media_file(fake_mp4)


def test_rejects_oversized_file(tmp_path: Path) -> None:
    clip = tmp_path / "small.mp4"
    _make_ffmpeg_clip(clip, duration=1.0)
    with pytest.raises(UploadValidationError, match="exceeds maximum size limit"):
        validate_media_file(clip, max_upload_bytes=100)


def test_rejects_over_long_video(tmp_path: Path) -> None:
    long_clip = tmp_path / "long.mp4"
    _make_ffmpeg_clip(long_clip, duration=3.0)
    with pytest.raises(UploadValidationError, match="exceeds maximum 2s limit"):
        validate_media_file(long_clip, max_duration_sec=2.0)


def test_rejects_over_1080p_and_over_60fps(tmp_path: Path) -> None:
    hi_res = tmp_path / "4k.mp4"
    _make_ffmpeg_clip(hi_res, duration=1.0, size="2560x1440", fps=10)
    with pytest.raises(UploadValidationError, match="exceeds 1080p limit"):
        validate_media_file(hi_res)

    hi_fps = tmp_path / "120fps.mp4"
    _make_ffmpeg_clip(hi_fps, duration=1.0, size="160x120", fps=120)
    with pytest.raises(UploadValidationError, match="exceeds maximum 60 fps limit"):
        validate_media_file(hi_fps)
