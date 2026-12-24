from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ml.src.data.dataset import build_dataloaders
from ml.src.data.face_detection import FaceBox, HaarFaceDetector
from ml.src.data.make_splits import ManifestRow
from ml.src.data.preprocessing import extract_synchronized_clip, extract_synchronized_clip_from_frames
from ml.src.data.residual_motion import compute_residual_motion


def _write_blank_video(path: Path, num_frames: int = 20, size: tuple[int, int] = (96, 96)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size)
    for _ in range(num_frames):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()


class _StubFaceDetector(HaarFaceDetector):
    def __init__(self) -> None:
        pass

    def detect_largest_face(self, frame_bgr: np.ndarray) -> Optional[FaceBox]:
        return FaceBox(x=16, y=16, w=48, h=48)


def test_residual_motion_16_frames() -> None:
    frames = np.zeros((16, 32, 32, 3), dtype=np.float32)
    frames[1:] = 0.4
    res = compute_residual_motion(frames)
    assert res.shape == (16, 32, 32, 3)
    assert np.allclose(res[0], 0.0)
    assert np.allclose(res[1], 0.4)
    assert np.allclose(res[2:], 0.0)


def test_no_face_clip_reports_no_face(tmp_path: Path) -> None:
    video = tmp_path / "blank.mp4"
    _write_blank_video(video, num_frames=20)
    result = extract_synchronized_clip(video, num_frames=16, image_size=64)
    assert result.face_detected is False
    assert result.detected_frame_count == 0
    assert result.appearance is None
    assert result.residual is None


def test_synchronized_16_frame_clip_shape() -> None:
    raw_frames = [np.full((96, 96, 3), fill_value=i * 10, dtype=np.uint8) for i in range(16)]
    result = extract_synchronized_clip_from_frames(
        raw_frames=raw_frames,
        detector=_StubFaceDetector(),
        image_size=64,
        start_sec=0.0,
        end_sec=1.6,
    )
    assert result.face_detected is True
    assert result.detected_frame_count == 16
    assert result.appearance is not None and result.appearance.shape == (16, 64, 64, 3)
    assert result.residual is not None and result.residual.shape == (16, 64, 64, 3)
    assert np.allclose(result.residual[0], 0.0)


def test_dataset_and_validation_distribution_intact(tmp_path: Path) -> None:
    v1 = tmp_path / "v1.mp4"
    v2 = tmp_path / "v2.mp4"
    _write_blank_video(v1, num_frames=18)
    _write_blank_video(v2, num_frames=18)

    train_rows = [
        ManifestRow(str(v1), "dfdc", 0, "s0", "train"),
        ManifestRow(str(v2), "dfdc", 1, "s1", "train"),
    ]
    val_rows = [
        ManifestRow(str(v1), "dfdc", 0, "s2", "val"),
        ManifestRow(str(v2), "dfdc", 1, "s3", "val"),
        ManifestRow(str(v2), "dfdc", 1, "s4", "val"),
    ]
    test_rows = [ManifestRow(str(v1), "dfdc", 0, "s5", "test")]

    train_loader, val_loader, test_loader = build_dataloaders(
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        batch_size=2,
        num_frames=16,
        image_size=64,
        num_workers=0,
        balance_train_sampler=True,
    )

    assert len(val_loader.dataset) == 3
    assert len(test_loader.dataset) == 1
    app, res, lbl, face_ok, _paths = next(iter(train_loader))
    assert app.shape == (2, 16, 3, 64, 64)
    assert res.shape == (2, 16, 3, 64, 64)
    assert lbl.shape == (2,)
    assert face_ok.dtype == torch_bool_dtype()


def torch_bool_dtype():
    import torch
    return torch.bool
