from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from PIL import Image

from ml.src.data.face_detection import FaceBox
from ml.src.inference.image_engine import ImageONNXEngine
from ml.src.training.train_image_baseline import (
    ImageBinaryDataset,
    build_transforms,
    collect_split_items,
    compute_metrics,
    select_best_f1_threshold,
)


def test_image_dataset_and_metrics(tmp_path: Path) -> None:
    real_dir = tmp_path / "train" / "real"
    fake_dir = tmp_path / "train" / "fake"
    real_dir.mkdir(parents=True)
    fake_dir.mkdir(parents=True)

    for i in range(2):
        Image.fromarray(np.full((32, 32, 3), 100 + i, dtype=np.uint8)).save(real_dir / f"r{i}.png")
        Image.fromarray(np.full((32, 32, 3), 200 + i, dtype=np.uint8)).save(fake_dir / f"f{i}.jpg")

    items = collect_split_items(tmp_path / "train")
    assert len(items) == 4
    assert {lbl for _, lbl in items} == {0, 1}

    _, eval_tf = build_transforms(64)
    ds = ImageBinaryDataset(items, eval_tf)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y in (0, 1)

    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    thr = select_best_f1_threshold(y_true, y_prob)
    m = compute_metrics(y_true, y_prob, thr)
    assert m["roc_auc"] == 1.0
    assert m["fpr"] == 0.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]


class _StubDetector:
    def __init__(self, box: Optional[FaceBox]) -> None:
        self.box = box
        self.calls = 0

    def detect_largest_face(self, frame_bgr: np.ndarray) -> Optional[FaceBox]:
        self.calls += 1
        return self.box


class _StubSession:
    def __init__(self, logit: float) -> None:
        self.logit = logit
        self.last_shape: tuple[int, ...] = ()

    def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        tensor = next(iter(feed.values()))
        self.last_shape = tuple(tensor.shape)
        return [np.array([self.logit], dtype=np.float32)]


def _make_stub_engine(box: Optional[FaceBox], logit: float) -> tuple[ImageONNXEngine, _StubDetector, _StubSession]:
    engine = object.__new__(ImageONNXEngine)
    det = _StubDetector(box)
    sess = _StubSession(logit)
    engine.onnx_path = Path("stub.onnx")
    engine.model_version = "image-v1-test"
    engine.image_size = 224
    engine.face_margin = 0.15
    engine.threshold = 0.52
    engine.uncertain_low = 0.35
    engine.uncertain_high = 0.65
    engine.detector = det
    engine.session = sess  # type: ignore[assignment]
    engine.input_name = "image"
    return engine, det, sess


def test_image_onnx_engine_face_crop_and_full_image_fallback(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.fromarray(np.full((120, 160, 3), 127, dtype=np.uint8)).save(img_path)

    face_engine, face_det, face_sess = _make_stub_engine(FaceBox(x=20, y=10, w=60, h=60), logit=2.0)
    face_res = face_engine.predict_image(img_path)
    assert face_det.calls == 1
    assert face_sess.last_shape == (1, 3, 224, 224)
    assert face_res["status"] == "ok"
    assert face_res["verdict"] == "likely_manipulated"
    assert face_res["metadata"]["crop_mode"] == "face"  # type: ignore[index]
    assert face_res["metadata"]["face_detected"] is True  # type: ignore[index]

    full_engine, full_det, full_sess = _make_stub_engine(None, logit=-2.0)
    full_res = full_engine.predict_image(img_path)
    assert full_det.calls == 1
    assert full_sess.last_shape == (1, 3, 224, 224)
    assert full_res["status"] == "ok"
    assert full_res["verdict"] == "likely_authentic"
    assert full_res["metadata"]["crop_mode"] == "full_image"  # type: ignore[index]
    assert full_res["metadata"]["face_detected"] is False  # type: ignore[index]


def test_image_onnx_engine_real_artifact_smoke(tmp_path: Path) -> None:
    onnx_path = Path("artifacts/image_baseline_v1.onnx")
    if not onnx_path.is_file():
        pytest.skip("artifacts/image_baseline_v1.onnx not present")

    img_path = tmp_path / "blank.png"
    Image.fromarray(np.full((256, 256, 3), 120, dtype=np.uint8)).save(img_path)
    engine = ImageONNXEngine(onnx_path=onnx_path, detector=_StubDetector(None))
    res = engine.predict_image(img_path)
    assert res["status"] == "ok"
    assert isinstance(res["probability"], float)
    assert 0.0 <= res["probability"] <= 1.0
    assert res["metadata"]["crop_mode"] == "full_image"  # type: ignore[index]
