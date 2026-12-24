from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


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
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
        return FaceBox(int(x), int(y), int(w), int(h))


def build_face_detector(name: str = "haar", min_face_size: int = 40) -> HaarFaceDetector:
    if name != "haar":
        raise ValueError(f"Unsupported face detector '{name}'. Supported: ['haar']")
    return HaarFaceDetector(min_face_size=min_face_size)
