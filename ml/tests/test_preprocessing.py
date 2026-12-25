from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from ml.src.data.augmentations import ClipAugmentor
from ml.src.data.dataset import DeepfakeClipDataset, build_dataloaders, prewarm_clip_cache
from ml.src.data.face_detection import FaceBox, HaarFaceDetector
from ml.src.data.make_splits import ManifestRow
from ml.src.data.preprocessing import (
    _read_frames_at_indices,
    extract_synchronized_clip,
    extract_synchronized_clip_from_frames,
)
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


def test_clip_cache_populates_and_skips_reextraction(tmp_path: Path, monkeypatch) -> None:
    from ml.src.data import dataset as ds_mod
    from ml.src.data.preprocessing import ClipExtractionResult

    v_face = tmp_path / "face.mp4"
    v_nof = tmp_path / "noface.mp4"
    _write_blank_video(v_face, num_frames=16)
    _write_blank_video(v_nof, num_frames=16)

    rows = [
        ManifestRow(str(v_face), "dfdc", 1, "c0", "train"),
        ManifestRow(str(v_nof), "dfdc", 0, "c1", "val"),
    ]
    call_count = 0

    def fake_extract(video_path, num_frames=8, image_size=32, **_kwargs):
        nonlocal call_count
        call_count += 1
        if str(video_path) == str(v_nof):
            return ClipExtractionResult(None, None, False, 0, num_frames, 0.0, 1.0)
        # Exact multiples of 1/255 so uint8 quantization roundtrips losslessly
        app = np.full((num_frames, image_size, image_size, 3), 120.0 / 255.0, dtype=np.float32)
        app[1::2] = 180.0 / 255.0
        res = np.zeros_like(app)
        res[1:] = np.abs(app[1:] - app[:-1])
        return ClipExtractionResult(app, res, True, num_frames, num_frames, 0.0, 1.0)

    monkeypatch.setattr(ds_mod, "extract_synchronized_clip", fake_extract)

    cache_dir = tmp_path / "clip_cache"
    ds1 = DeepfakeClipDataset(rows, num_frames=8, image_size=32, train_mode=False, cache_dir=cache_dir)

    app1_f, res1_f, lbl1_f, ok1_f, _ = ds1[0]
    app1_nf, res1_nf, lbl1_nf, ok1_nf, _ = ds1[1]
    assert call_count == 2
    npz_files = list(cache_dir.glob("*.npz"))
    assert len(npz_files) == 2
    assert bool(ok1_f.item()) is True
    assert bool(ok1_nf.item()) is False

    # Second dataset instance using same cache_dir must skip extract_synchronized_clip
    ds2 = DeepfakeClipDataset(rows, num_frames=8, image_size=32, train_mode=False, cache_dir=cache_dir)
    app2_f, res2_f, lbl2_f, ok2_f, _ = ds2[0]
    app2_nf, res2_nf, lbl2_nf, ok2_nf, _ = ds2[1]
    assert call_count == 2
    assert app2_f.shape == app1_f.shape == (8, 3, 32, 32)
    assert res2_f.shape == res1_f.shape == (8, 3, 32, 32)
    assert float((app2_f - app1_f).abs().max().item()) < 1e-5
    assert float((res2_f - res1_f).abs().max().item()) < 1e-5
    assert float(lbl2_f.item()) == float(lbl1_f.item())
    assert bool(ok2_f.item()) is True
    assert bool(ok2_nf.item()) is False
    assert float(app2_nf.abs().max().item()) == 0.0
    assert float(res2_nf.abs().max().item()) == 0.0
    assert float(lbl2_nf.item()) == float(lbl1_nf.item())

    # Train-mode access on warm cache applies augmentation/residual dynamically without re-extracting
    ds_train = DeepfakeClipDataset(rows[:1], num_frames=8, image_size=32, train_mode=True, cache_dir=cache_dir)
    assert prewarm_clip_cache([ds_train]) == 0
    app_tr, res_tr, _lbl_tr, ok_tr, _ = ds_train[0]
    assert call_count == 2
    assert app_tr.shape == (8, 3, 32, 32)
    assert res_tr.shape == (8, 3, 32, 32)
    assert bool(ok_tr.item()) is True

    # Separate cache dir warmed via build_dataloaders populates missing clips once
    warm_cache_dir = tmp_path / "warm_cache"
    train_loader, val_loader, test_loader = build_dataloaders(
        train_rows=rows[:1],
        val_rows=rows[1:2],
        test_rows=rows[:1],
        batch_size=1,
        num_frames=8,
        image_size=32,
        num_workers=0,
        cache_dir=warm_cache_dir,
    )
    assert call_count == 4
    assert len(list(warm_cache_dir.glob("*.npz"))) == 2
    _ = next(iter(train_loader))
    _ = next(iter(val_loader))
    _ = next(iter(test_loader))
    assert call_count == 4


def test_read_frames_at_indices_exact_order_and_single_pass(tmp_path: Path, monkeypatch) -> None:
    from ml.src.data import preprocessing as prep_mod

    vid = tmp_path / "numbered.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    for i in range(20):
        frame = np.full((64, 64, 3), i * 12, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    orig_vc = prep_mod.cv2.VideoCapture
    set_calls: list[tuple[int, float]] = []

    class _SpyCapture:
        def __init__(self, path: str) -> None:
            self._cap = orig_vc(path)

        def set(self, prop: int, val: float) -> bool:
            set_calls.append((prop, val))
            return self._cap.set(prop, val)

        def __getattr__(self, name: str):
            return getattr(self._cap, name)

    monkeypatch.setattr(prep_mod.cv2, "VideoCapture", _SpyCapture)

    # Sparse ascending indices + duplicate/out-of-order indices
    for req in ([0, 3, 7, 12, 19], [2, 2, 15, 5, 15]):
        frames, fps = _read_frames_at_indices(vid, req)
        assert fps > 0
        assert len(frames) == len(req)
        for frame, expected_idx in zip(frames, req):
            assert abs(float(frame.mean()) - expected_idx * 12) < 5.0
    assert set_calls == []


def test_haar_detector_high_res_downscale_and_small_frame_unchanged() -> None:
    det = HaarFaceDetector(min_face_size=40)

    # Blank 1080p frame returns None cleanly
    blank_hd = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert det.detect_largest_face(blank_hd) is None

    seen_calls: list[tuple[tuple[int, int], tuple[int, int]]] = []

    class _StubCascade:
        def __init__(self, boxes: np.ndarray) -> None:
            self._boxes = boxes

        def detectMultiScale(self, gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)):  # noqa: N802,N803
            seen_calls.append((gray.shape, tuple(minSize)))
            return self._boxes

    # > 480px frame downscales to max_dim == 480 and scales box back clamped to 1920x1080
    det.detector = _StubCascade(np.array([[100, 50, 80, 80], [460, 250, 50, 50]], dtype=np.int32))
    box_hd = det.detect_largest_face(blank_hd)
    assert seen_calls[-1] == ((270, 480), (16, 16))
    assert box_hd == FaceBox(x=400, y=200, w=320, h=320)

    # Clamping near bottom-right edge
    det.detector = _StubCascade(np.array([[460, 250, 50, 50]], dtype=np.int32))
    box_edge = det.detect_largest_face(blank_hd)
    assert box_edge is not None
    assert 0 <= box_edge.x < 1920 and 0 <= box_edge.y < 1080
    assert box_edge.x + box_edge.w <= 1920 and box_edge.y + box_edge.h <= 1080

    # <= 480px frame keeps exact dimensions and minSize unchanged
    small = np.zeros((240, 320, 3), dtype=np.uint8)
    det.detector = _StubCascade(np.array([[10, 20, 50, 50]], dtype=np.int32))
    box_small = det.detect_largest_face(small)
    assert seen_calls[-1] == ((240, 320), (40, 40))
    assert box_small == FaceBox(x=10, y=20, w=50, h=50)


def test_strong_webcam_aug_train_only_preserves_shape_dtype_and_val_test(tmp_path: Path, monkeypatch) -> None:
    from ml.src.data import dataset as ds_mod
    from ml.src.data.preprocessing import ClipExtractionResult

    rng = np.random.default_rng(7)
    base_frames = np.linspace(0.15, 0.85, 8 * 48 * 48 * 3, dtype=np.float32).reshape(8, 48, 48, 3)

    aug_strong = ClipAugmentor(strong_webcam_aug=True)
    out = aug_strong(base_frames, rng=rng)
    assert out.shape == base_frames.shape
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0
    assert not np.allclose(out, base_frames)

    vp = tmp_path / "sample.mp4"
    _write_blank_video(vp, num_frames=10)
    rows = [ManifestRow(str(vp), "dfdc", 0, "w0", "train")]
    val_rows = [ManifestRow(str(vp), "dfdc", 0, "w1", "val")]
    test_rows = [ManifestRow(str(vp), "dfdc", 0, "w2", "test")]

    def fake_extract(video_path, num_frames=8, image_size=48, **_kwargs):
        res = np.zeros_like(base_frames)
        return ClipExtractionResult(base_frames.copy(), res, True, num_frames, num_frames, 0.0, 0.8)

    monkeypatch.setattr(ds_mod, "extract_synchronized_clip", fake_extract)

    tr_loader, va_loader, te_loader = build_dataloaders(
        train_rows=rows,
        val_rows=val_rows,
        test_rows=test_rows,
        batch_size=1,
        num_frames=8,
        image_size=48,
        num_workers=0,
        strong_webcam_aug=True,
    )
    assert tr_loader.dataset.augmentor.strong_webcam_aug is True
    assert va_loader.dataset.train_mode is False
    assert va_loader.dataset.augmentor.strong_webcam_aug is False
    assert te_loader.dataset.train_mode is False
    assert te_loader.dataset.augmentor.strong_webcam_aug is False

    # Confirm val/test tensors are untouched vs strong_webcam_aug=False
    _, va_plain_loader, te_plain_loader = build_dataloaders(
        train_rows=rows,
        val_rows=val_rows,
        test_rows=test_rows,
        batch_size=1,
        num_frames=8,
        image_size=48,
        num_workers=0,
        strong_webcam_aug=False,
    )
    va_s = next(iter(va_loader))[0]
    va_p = next(iter(va_plain_loader))[0]
    te_s = next(iter(te_loader))[0]
    te_p = next(iter(te_plain_loader))[0]
    assert torch.allclose(va_s, va_p)
    assert torch.allclose(te_s, te_p)


def test_yunet_detector_validation_and_blank_frame(tmp_path: Path) -> None:
    import pytest

    from ml.src.data.face_detection import DEFAULT_YUNET_MODEL_PATH, build_face_detector

    with pytest.raises(ValueError, match="Unsupported face detector"):
        build_face_detector("unknown")
    with pytest.raises(FileNotFoundError, match="YuNet model weights not found"):
        build_face_detector("yunet", yunet_model_path=tmp_path / "missing.onnx")

    if DEFAULT_YUNET_MODEL_PATH.exists():
        det = build_face_detector("yunet", min_face_size=40, score_threshold=0.6)
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        assert det.detect_largest_face(blank) is None
