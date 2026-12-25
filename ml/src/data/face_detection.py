from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Tuple

import cv2
import numpy as np

DEFAULT_YUNET_MODEL_PATH = Path("artifacts/models/face_detection_yunet_2023mar.onnx")


class FaceDetector(Protocol):
    def detect_largest_face(self, frame_bgr: np.ndarray) -> Optional["FaceBox"]: ...


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    w: int
    h: int

    def expand(self, margin: float, img_width: int, img_height: int) -> "FaceBox":
        dx = int(round(self.w * margin))
        dy = int(round(self.h * margin))
        x0 = max(0, self.x - dx)
        y0 = max(0, self.y - dy)
        x1 = min(img_width, self.x + self.w + dx)
        y1 = min(img_height, self.y + self.h + dy)
        return FaceBox(x=x0, y=y0, w=max(1, x1 - x0), h=max(1, y1 - y0))

    def as_slices(self) -> Tuple[slice, slice]:
        return slice(self.y, self.y + self.h), slice(self.x, self.x + self.w)


class HaarFaceDetector:
    """
    CPU-friendly face detector returning None when no face is found
    so callers explicitly track detection failures instead of pretending center crops are faces.
    """

    def __init__(self, min_face_size: int = 40) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        self.min_face_size = min_face_size

    def detect_largest_face(self, frame_bgr: np.ndarray) -> Optional[FaceBox]:
        orig_h, orig_w = frame_bgr.shape[:2]
        if orig_h == 0 or orig_w == 0:
            return None

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        max_dim = max(orig_h, orig_w)
        if max_dim > 480:
            scale = 480.0 / float(max_dim)
            det_w = max(1, int(round(orig_w * scale)))
            det_h = max(1, int(round(orig_h * scale)))
            det_gray = cv2.resize(gray, (det_w, det_h), interpolation=cv2.INTER_AREA)
            min_size = max(16, int(round(self.min_face_size * scale)))
        else:
            det_w, det_h = orig_w, orig_h
            det_gray = gray
            min_size = self.min_face_size

        faces = self.detector.detectMultiScale(
            det_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_size, min_size),
        )
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
        if max_dim > 480:
            scale_x = orig_w / float(det_w)
            scale_y = orig_h / float(det_h)
            x0 = max(0, min(orig_w - 1, int(round(float(x) * scale_x))))
            y0 = max(0, min(orig_h - 1, int(round(float(y) * scale_y))))
            bw = max(1, min(orig_w - x0, int(round(float(w) * scale_x))))
            bh = max(1, min(orig_h - y0, int(round(float(h) * scale_y))))
            return FaceBox(x0, y0, bw, bh)
        return FaceBox(int(x), int(y), int(w), int(h))


class YuNetFaceDetector:
    """
    OpenCV FaceDetectorYN (YuNet) neural face detector.
    Dramatically cuts non-face false positives (cloth patterns, blank walls) vs Haar cascades.
    Requires the lightweight ONNX weights file (~227 KB) stored outside Git (default: artifacts/models/).
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_YUNET_MODEL_PATH,
        min_face_size: int = 40,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        max_dim: int = 640,
    ) -> None:
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("This OpenCV build does not include cv2.FaceDetectorYN (requires opencv >= 4.5.4).")
        resolved = Path(model_path)
        if not resolved.exists():
            raise FileNotFoundError(
                f"YuNet model weights not found at '{resolved}'. Download face_detection_yunet_2023mar.onnx "
                "from opencv/opencv_zoo into artifacts/models/ (kept out of Git)."
            )
        self.model_path = str(resolved)
        self.min_face_size = min_face_size
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.max_dim = int(max_dim)
        self._detector = cv2.FaceDetectorYN.create(
            self.model_path,
            "",
            (320, 320),
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            top_k=500,
        )

    def detect_largest_face(self, frame_bgr: np.ndarray) -> Optional[FaceBox]:
        orig_h, orig_w = frame_bgr.shape[:2]
        if orig_h == 0 or orig_w == 0:
            return None

        max_side = max(orig_h, orig_w)
        if max_side > self.max_dim:
            scale = float(self.max_dim) / float(max_side)
            det_w = max(1, int(round(orig_w * scale)))
            det_h = max(1, int(round(orig_h * scale)))
            det_frame = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_w, det_h = orig_w, orig_h
            det_frame = frame_bgr

        self._detector.setInputSize((det_w, det_h))
        _ok, faces = self._detector.detect(det_frame)
        if faces is None or len(faces) == 0:
            return None

        scale_x = orig_w / float(det_w)
        scale_y = orig_h / float(det_h)
        candidates: list[FaceBox] = []
        for det in faces:
            x, y, w, h = float(det[0]), float(det[1]), float(det[2]), float(det[3])
            x0 = max(0, min(orig_w - 1, int(round(x * scale_x))))
            y0 = max(0, min(orig_h - 1, int(round(y * scale_y))))
            bw = max(1, min(orig_w - x0, int(round(w * scale_x))))
            bh = max(1, min(orig_h - y0, int(round(h * scale_y))))
            if bw >= self.min_face_size and bh >= self.min_face_size:
                candidates.append(FaceBox(x0, y0, bw, bh))
        if not candidates:
            return None
        return max(candidates, key=lambda b: b.w * b.h)


def build_face_detector(
    name: str = "haar",
    min_face_size: int = 40,
    yunet_model_path: Optional[str | Path] = None,
    score_threshold: float = 0.6,
) -> FaceDetector:
    if name == "haar":
        return HaarFaceDetector(min_face_size=min_face_size)
    if name == "yunet":
        model_path = Path(yunet_model_path) if yunet_model_path else DEFAULT_YUNET_MODEL_PATH
        return YuNetFaceDetector(
            model_path=model_path,
            min_face_size=min_face_size,
            score_threshold=score_threshold,
        )
    raise ValueError(f"Unsupported face detector '{name}'. Supported: ['haar', 'yunet']")
