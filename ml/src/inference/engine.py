from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import onnxruntime as ort

from ml.src.data.face_detection import FaceDetector, build_face_detector
from ml.src.data.preprocessing import apply_imagenet_norm, extract_overlapping_clips


@dataclass
class InferenceSegment:
    start_sec: float
    end_sec: float
    score: float
    appearance_score: float
    motion_score: float


@dataclass
class InferenceOutput:
    model_version: str
    status: str  # "ok" or "no_face"
    verdict: str  # "likely_manipulated" | "uncertain" | "likely_authentic" | "no_face"
    probability: Optional[float]
    stream_scores: Dict[str, Optional[float]]
    segments: List[Dict[str, float]]
    metadata: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _sigmoid(x: float) -> float:
    x_clamped = max(-50.0, min(50.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def aggregate_clip_scores(
    scores: Sequence[float],
    method: str = "top_k_mean",
    top_k_fraction: float = 0.25,
) -> float:
    """Combine overlapping clip fake probabilities into a single video probability."""
    if not scores:
        raise ValueError("Cannot aggregate empty clip scores.")
    arr = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    if method == "max":
        return float(arr[0])
    if method == "mean":
        return float(arr.mean())
    if method == "top_k_mean":
        k = max(1, int(math.ceil(len(arr) * max(0.01, min(1.0, top_k_fraction)))))
        return float(arr[:k].mean())
    raise ValueError(f"Unsupported clip aggregation method: {method}")


def evaluate_clip_aggregation_on_validation(
    clip_scores_by_video: Dict[str, List[float]],
    labels_by_video: Dict[str, int],
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Compare clip aggregation strategies on validation videos."""
    from ml.src.evaluation.metrics import compute_classification_metrics

    methods = ("mean", "max", "top_k_mean")
    report: Dict[str, Dict[str, float]] = {}
    video_ids = sorted(clip_scores_by_video.keys())
    y_true = np.array([labels_by_video[vid] for vid in video_ids], dtype=np.int32)
    for method in methods:
        y_prob = np.array(
            [aggregate_clip_scores(clip_scores_by_video[vid], method=method) for vid in video_ids],
            dtype=np.float64,
        )
        m = compute_classification_metrics(y_true, y_prob, threshold=threshold)
        report[method] = {"roc_auc": m.roc_auc, "f1": m.f1, "recall": m.recall, "specificity": m.specificity}
    return report


def classify_verdict(
    probability: float,
    threshold: float = 0.5,
    uncertain_low: float = 0.35,
    uncertain_high: float = 0.65,
) -> str:
    if uncertain_low < uncertain_high and uncertain_low <= probability <= uncertain_high:
        return "uncertain"
    if probability >= threshold:
        return "likely_manipulated"
    return "likely_authentic"


class ONNXDeepfakeEngine:
    """
    CPU-friendly ONNX Runtime inference engine scoring overlapping 16-frame clips.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        model_version: str = "vtt-v1",
        num_frames: int = 16,
        stride: int = 8,
        image_size: int = 224,
        face_margin: float = 0.15,
        min_detected_frames: int = 1,
        threshold: float = 0.5,
        temperature: float = 1.0,
        clip_aggregation: str = "top_k_mean",
        top_k_fraction: float = 0.25,
        uncertain_low: float = 0.35,
        uncertain_high: float = 0.65,
        detector: Optional[FaceDetector] = None,
        face_detector: str = "haar",
        min_face_size: int = 40,
        yunet_model_path: Optional[str | Path] = None,
        face_score_threshold: float = 0.6,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found at: {self.onnx_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        if "appearance" in self.input_names and "residual" in self.input_names:
            self.is_single_stream = False
        elif self.input_names == ["appearance"]:
            self.is_single_stream = True
        else:
            raise ValueError(
                f"Unsupported ONNX input signature {self.input_names}; "
                "expected ['appearance', 'residual'] (VTT) or ['appearance'] (baseline)."
            )
        self.model_version = model_version
        self.num_frames = num_frames
        self.stride = stride
        self.image_size = image_size
        self.face_margin = face_margin
        self.min_detected_frames = min_detected_frames
        self.threshold = threshold
        self.temperature = max(1e-3, float(temperature))
        self.clip_aggregation = clip_aggregation
        self.top_k_fraction = top_k_fraction
        self.uncertain_low = uncertain_low
        self.uncertain_high = uncertain_high
        self.detector = detector or build_face_detector(
            face_detector,
            min_face_size=min_face_size,
            yunet_model_path=yunet_model_path,
            score_threshold=face_score_threshold,
        )

    def score_tensors(self, appearance_nchw: np.ndarray, residual_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.is_single_stream:
            raise RuntimeError("score_tensors() requires a dual-stream VTT ONNX model; use predict_video() for single-stream baselines.")
        outputs = self.session.run(
            None,
            {
                "appearance": appearance_nchw.astype(np.float32),
                "residual": residual_nchw.astype(np.float32),
            },
        )
        logits, app_logits, mot_logits, fusion_weights = outputs
        return (
            np.asarray(logits, dtype=np.float64),
            np.asarray(app_logits, dtype=np.float64),
            np.asarray(mot_logits, dtype=np.float64),
            np.asarray(fusion_weights, dtype=np.float64),
        )

    def predict_video(self, video_path: str | Path, batch_size: int = 8) -> Dict[str, object]:
        clips = extract_overlapping_clips(
            video_path=video_path,
            num_frames=self.num_frames,
            stride=self.stride,
            image_size=self.image_size,
            face_margin=self.face_margin,
            min_detected_frames=self.min_detected_frames,
            detector=self.detector,
        )

        if self.is_single_stream:
            valid_clips = [c for c in clips if c.face_detected and c.appearance is not None]
        else:
            valid_clips = [c for c in clips if c.face_detected and c.appearance is not None and c.residual is not None]
        if not valid_clips:
            return InferenceOutput(
                model_version=self.model_version,
                status="no_face",
                verdict="no_face",
                probability=None,
                stream_scores={"appearance": None, "motion": None},
                segments=[],
                metadata={
                    "total_clips": len(clips),
                    "face_detected_clips": 0,
                    "clip_aggregation": self.clip_aggregation,
                    "threshold": self.threshold,
                    "temperature": self.temperature,
                },
            ).to_dict()

        chunk = max(1, int(batch_size))
        clip_probs: List[float] = []
        app_probs: List[float] = []
        mot_probs: List[Optional[float]] = []

        if self.is_single_stream:
            for start in range(0, len(valid_clips), chunk):
                sub = valid_clips[start : start + chunk]
                app_batch = np.stack(
                    [np.transpose(apply_imagenet_norm(c.appearance), (0, 3, 1, 2)) for c in sub],
                    axis=0,
                ).astype(np.float32)
                outputs = self.session.run(None, {"appearance": app_batch})
                # Baseline ONNX outputs (video_probs, frame_logits); apply temperature on mean logit if != 1.0.
                if abs(self.temperature - 1.0) > 1e-6 and len(outputs) >= 2:
                    frame_logits = np.asarray(outputs[1], dtype=np.float64)
                    scaled_probs = 1.0 / (1.0 + np.exp(-np.clip(frame_logits / self.temperature, -50.0, 50.0)))
                    probs_arr = scaled_probs.mean(axis=1)
                else:
                    probs_arr = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
                for p in probs_arr.tolist():
                    clip_probs.append(float(p))
                    app_probs.append(float(p))
                    mot_probs.append(None)

            video_prob = aggregate_clip_scores(
                clip_probs,
                method=self.clip_aggregation,
                top_k_fraction=self.top_k_fraction,
            )
            agg_app = video_prob
            agg_mot: Optional[float] = None
            segments = [
                {
                    "start_sec": round(float(c.start_sec), 3),
                    "end_sec": round(float(c.end_sec), 3),
                    "score": round(float(p), 4),
                    "appearance_score": round(float(ap), 4),
                }
                for c, p, ap in zip(valid_clips, clip_probs, app_probs)
            ]
        else:
            mot_vals: List[float] = []
            for start in range(0, len(valid_clips), chunk):
                sub = valid_clips[start : start + chunk]
                app_batch = np.stack(
                    [np.transpose(apply_imagenet_norm(c.appearance), (0, 3, 1, 2)) for c in sub],
                    axis=0,
                ).astype(np.float32)
                res_batch = np.stack(
                    [np.transpose(c.residual, (0, 3, 1, 2)) for c in sub],
                    axis=0,
                ).astype(np.float32)
                logits, app_logits, mot_logits, _weights = self.score_tensors(app_batch, res_batch)
                clip_probs.extend(_sigmoid(float(l_val) / self.temperature) for l_val in logits)
                app_probs.extend(_sigmoid(float(l_val) / self.temperature) for l_val in app_logits)
                mot_vals.extend(_sigmoid(float(l_val) / self.temperature) for l_val in mot_logits)

            video_prob = aggregate_clip_scores(
                clip_probs,
                method=self.clip_aggregation,
                top_k_fraction=self.top_k_fraction,
            )
            agg_app = aggregate_clip_scores(
                app_probs,
                method=self.clip_aggregation,
                top_k_fraction=self.top_k_fraction,
            )
            agg_mot = aggregate_clip_scores(
                mot_vals,
                method=self.clip_aggregation,
                top_k_fraction=self.top_k_fraction,
            )
            segments = [
                {
                    "start_sec": round(float(c.start_sec), 3),
                    "end_sec": round(float(c.end_sec), 3),
                    "score": round(float(p), 4),
                    "appearance_score": round(float(ap), 4),
                    "motion_score": round(float(mp), 4),
                }
                for c, p, ap, mp in zip(valid_clips, clip_probs, app_probs, mot_vals)
            ]

        verdict = classify_verdict(
            probability=video_prob,
            threshold=self.threshold,
            uncertain_low=self.uncertain_low,
            uncertain_high=self.uncertain_high,
        )

        return InferenceOutput(
            model_version=self.model_version,
            status="ok",
            verdict=verdict,
            probability=round(float(video_prob), 4),
            stream_scores={
                "appearance": round(float(agg_app), 4),
                "motion": None if agg_mot is None else round(float(agg_mot), 4),
            },
            segments=segments,
            metadata={
                "total_clips": len(clips),
                "face_detected_clips": len(valid_clips),
                "clip_aggregation": self.clip_aggregation,
                "threshold": self.threshold,
                "temperature": self.temperature,
                "schema": "single_stream_baseline" if self.is_single_stream else "dual_stream_vtt",
            },
        ).to_dict()

    def predict_image(self, image_path: str | Path) -> Dict[str, object]:
        """Score a single still image using the engine's face detector and ONNX model."""
        import cv2

        path = Path(image_path)
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unable to decode image: {path.name}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bbox = self.detector.detect(bgr) if hasattr(self.detector, "detect") else None
        if bbox is None:
            return InferenceOutput(
                model_version=self.model_version,
                status="no_face",
                verdict="no_face",
                probability=None,
                stream_scores={"appearance": None, "motion": None},
                segments=[],
                metadata={
                    "media_type": "image",
                    "width": int(rgb.shape[1]),
                    "height": int(rgb.shape[0]),
                    "face_detected": False,
                    "note": "No analyzable face detected in image.",
                },
            ).to_dict()

        x, y, w, h = bbox
        img_h, img_w = rgb.shape[:2]
        pad_x = int(round(w * self.face_margin))
        pad_y = int(round(h * self.face_margin))
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(img_w, x + w + pad_x)
        y1 = min(img_h, y + h + pad_y)
        crop = rgb[y0:y1, x0:x1]
        if crop.size == 0:
            crop = rgb

        resized = cv2.resize(crop, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        frame = resized.astype(np.float32) / 255.0
        frame_norm = apply_imagenet_norm(frame[None, ...])[0]
        if frame_norm.ndim == 3 and frame_norm.shape[-1] == 3:
            frame_norm = np.transpose(frame_norm, (2, 0, 1))

        app_clip = np.repeat(frame_norm[None, None, ...], self.num_frames, axis=1).astype(np.float32)
        res_clip = np.zeros_like(app_clip, dtype=np.float32)
        logits, app_logits, mot_logits, _ = self.score_tensors(app_clip, res_clip)

        temp = max(1e-3, float(self.temperature))
        prob = _sigmoid(float(logits[0]) / temp)
        app_prob = _sigmoid(float(app_logits[0]) / temp)
        mot_prob = None if self.is_single_stream else _sigmoid(float(mot_logits[0]) / temp)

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
            probability=round(float(prob), 4),
            stream_scores={
                "appearance": round(float(app_prob), 4),
                "motion": None if mot_prob is None else round(float(mot_prob), 4),
            },
            segments=[],
            metadata={
                "media_type": "image",
                "width": int(img_w),
                "height": int(img_h),
                "face_detected": True,
                "note": "Still-image screening using FF++ video-trained face model (not trained on diffusion/GAN image datasets).",
            },
        ).to_dict()
