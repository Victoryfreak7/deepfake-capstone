from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import onnxruntime as ort

from ml.src.data.face_detection import FaceDetector, build_face_detector
from ml.src.inference.engine import InferenceOutput, classify_verdict


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(x)))))


class ImageONNXEngine:
    """Dedicated single-frame EfficientNet-B0 ONNX engine for still-image deepfake screening.

    Uses YuNet face crop when a face is present; falls back cleanly to full-image resize
    so non-face AI-generated images (e.g., GenImage scenes/objects) are still scored.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        model_version: str = "image-v1-140k-genimage-b0",
        image_size: int = 224,
        face_margin: float = 0.15,
        threshold: float = 0.52,
        uncertain_low: float = 0.35,
        uncertain_high: float = 0.65,
        face_detector: str = "yunet",
        min_face_size: int = 40,
        yunet_model_path: Optional[str | Path] = None,
        face_score_threshold: float = 0.6,
        detector: Optional[FaceDetector] = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.model_version = model_version
        self.image_size = int(image_size)
        self.face_margin = float(face_margin)
        self.threshold = float(threshold)
        self.uncertain_low = float(uncertain_low)
        self.uncertain_high = float(uncertain_high)
        self.detector = detector or build_face_detector(
            name=face_detector,
            min_face_size=min_face_size,
            yunet_model_path=yunet_model_path,
            score_threshold=face_score_threshold,
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict_image(self, image_path: str | Path) -> Dict[str, object]:
        import cv2

        path = Path(image_path)
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unable to decode image: {path.name}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = rgb.shape[:2]

        box = self.detector.detect_largest_face(bgr)
        if box is not None:
            expanded = box.expand(self.face_margin, img_w, img_h)
            ys, xs = expanded.as_slices()
            crop = rgb[ys, xs]
            if crop.size == 0:
                crop = rgb
                crop_mode = "full_image"
                face_detected = False
            else:
                crop_mode = "face"
                face_detected = True
        else:
            crop = rgb
            crop_mode = "full_image"
            face_detected = False

        resized = cv2.resize(crop, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

        logits = self.session.run(None, {self.input_name: tensor})[0].reshape(-1)
        prob = _sigmoid(float(logits[0]))
        verdict = classify_verdict(
            prob,
            threshold=self.threshold,
            uncertain_low=self.uncertain_low,
            uncertain_high=self.uncertain_high,
        )
        return InferenceOutput(
            model_version=self.model_version,
            status="ok",
            verdict=verdict,
            probability=round(prob, 4),
            stream_scores={"appearance": round(prob, 4), "motion": None},
            segments=[],
            metadata={
                "media_type": "image",
                "crop_mode": crop_mode,
                "face_detected": face_detected,
                "width": int(img_w),
                "height": int(img_h),
                "threshold": self.threshold,
                "schema": "single_image_baseline",
            },
        ).to_dict()
