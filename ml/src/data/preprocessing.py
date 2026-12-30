from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ml.src.data.face_detection import FaceBox, FaceDetector, build_face_detector
from ml.src.data.residual_motion import compute_residual_motion

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class ClipExtractionResult:
    appearance: Optional[np.ndarray]  # [T, H, W, 3] float32 in [0, 1]
    residual: Optional[np.ndarray]    # [T, H, W, 3] float32 in [0, 1]
    face_detected: bool
    detected_frame_count: int
    total_frame_count: int
    start_sec: float
    end_sec: float


def normalize_rgb_crop(crop_bgr: np.ndarray, image_size: int = 224) -> np.ndarray:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def apply_imagenet_norm(frames_0_1: np.ndarray) -> np.ndarray:
    """Normalize [T, H, W, 3] RGB values from [0, 1] using ImageNet mean/std."""
    return ((frames_0_1 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)


def read_video_metadata(video_path: str | Path) -> Tuple[int, float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    if fps <= 0.0 or not np.isfinite(fps):
        fps = 25.0
    duration_sec = total_frames / fps if total_frames > 0 else 0.0
    return total_frames, fps, duration_sec


def _read_frames_at_indices(video_path: str | Path, indices: Sequence[int]) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0.0 or not np.isfinite(fps):
        fps = 25.0

    req_indices = [max(0, int(i)) for i in indices]
    if not req_indices:
        cap.release()
        return [], fps

    targets = sorted(set(req_indices))
    target_set = set(targets)
    max_idx = targets[-1]

    captured: dict[int, np.ndarray] = {}
    frame_idx = 0
    while frame_idx <= max_idx:
        if not cap.grab():
            break
        if frame_idx in target_set:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                captured[frame_idx] = frame
        frame_idx += 1

    if len(captured) < len(targets):
        for idx in targets:
            if idx in captured:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                captured[idx] = frame

    frames: List[np.ndarray] = []
    if captured:
        available_keys = sorted(captured.keys())
        used_counts: dict[int, int] = {}
        for idx in req_indices:
            pick = idx
            if pick not in captured:
                earlier = [k for k in available_keys if k <= idx]
                pick = earlier[-1] if earlier else available_keys[0]
            seen = used_counts.get(pick, 0)
            used_counts[pick] = seen + 1
            frame = captured[pick]
            frames.append(frame.copy() if seen > 0 else frame)
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while len(frames) < len(req_indices):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    cap.release()

    if not frames:
        raise ValueError(f"No readable frames found in video: {video_path}")
    while len(frames) < len(req_indices):
        frames.append(frames[-1].copy())
    return frames[: len(req_indices)], fps


def _stabilize_clip_boxes(boxes: List[Optional[FaceBox]]) -> Optional[FaceBox]:
    """Compute a clip-wide smoothed face bounding box (median center + max extent) for spatial synchronization."""
    valid = [b for b in boxes if b is not None]
    if not valid:
        return None
    cx = int(np.median([b.x + b.w / 2.0 for b in valid]))
    cy = int(np.median([b.y + b.h / 2.0 for b in valid]))
    side = int(np.percentile([max(b.w, b.h) for b in valid], 75))
    side = max(side, 16)
    return FaceBox(x=cx - side // 2, y=cy - side // 2, w=side, h=side)


def extract_synchronized_clip_from_frames(
    raw_frames: Sequence[np.ndarray],
    detector: FaceDetector,
    image_size: int = 224,
    face_margin: float = 0.15,
    min_detected_frames: int = 1,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
    compute_residual: bool = True,
) -> ClipExtractionResult:
    if not raw_frames:
        raise ValueError("raw_frames must not be empty")

    boxes = [detector.detect_largest_face(frame) for frame in raw_frames]
    detected_count = sum(1 for b in boxes if b is not None)
    if detected_count < min_detected_frames:
        return ClipExtractionResult(
            appearance=None,
            residual=None,
            face_detected=False,
            detected_frame_count=detected_count,
            total_frame_count=len(raw_frames),
            start_sec=start_sec,
            end_sec=end_sec,
        )

    anchor_box = _stabilize_clip_boxes(boxes)
    assert anchor_box is not None
    crops: List[np.ndarray] = []
    for frame in raw_frames:
        h, w = frame.shape[:2]
        expanded = anchor_box.expand(face_margin, img_width=w, img_height=h)
        ys, xs = expanded.as_slices()
        crop = frame[ys, xs]
        crops.append(normalize_rgb_crop(crop, image_size=image_size))

    appearance = np.stack(crops, axis=0).astype(np.float32)
    residual = compute_residual_motion(appearance) if compute_residual else None
    return ClipExtractionResult(
        appearance=appearance,
        residual=residual,
        face_detected=True,
        detected_frame_count=detected_count,
        total_frame_count=len(raw_frames),
        start_sec=start_sec,
        end_sec=end_sec,
    )


def extract_synchronized_clip(
    video_path: str | Path,
    num_frames: int = 16,
    image_size: int = 224,
    face_margin: float = 0.15,
    min_detected_frames: int = 1,
    detector: Optional[FaceDetector] = None,
    detector_name: str = "haar",
    min_face_size: int = 40,
    yunet_model_path: Optional[str | Path] = None,
    score_threshold: float = 0.6,
) -> ClipExtractionResult:
    det = detector or build_face_detector(
        detector_name,
        min_face_size=min_face_size,
        yunet_model_path=yunet_model_path,
        score_threshold=score_threshold,
    )
    total_frames, fps, duration_sec = read_video_metadata(video_path)
    if total_frames > 0:
        indices = np.linspace(0, max(total_frames - 1, 0), num_frames, dtype=int).tolist()
    else:
        indices = list(range(num_frames))
    raw_frames, fps = _read_frames_at_indices(video_path, indices)
    end_sec = duration_sec if duration_sec > 0 else len(raw_frames) / max(fps, 1.0)
    return extract_synchronized_clip_from_frames(
        raw_frames=raw_frames,
        detector=det,
        image_size=image_size,
        face_margin=face_margin,
        min_detected_frames=min_detected_frames,
        start_sec=0.0,
        end_sec=float(end_sec),
    )


def _probe_frame_count_and_fps(video_path: str | Path) -> Tuple[int, float]:
    """Count exact decodable frames without buffering pixel data in memory."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0.0 or not np.isfinite(fps):
        fps = 25.0
    count = 0
    while cap.grab():
        count += 1
    cap.release()
    return count, fps


def iter_overlapping_clips(
    video_path: str | Path,
    num_frames: int = 16,
    stride: int = 8,
    image_size: int = 224,
    face_margin: float = 0.15,
    min_detected_frames: int = 1,
    detector: Optional[FaceDetector] = None,
    max_clips: int = 32,
    compute_residual: bool = True,
) -> Iterator[ClipExtractionResult]:
    """
    Stream overlapping face-synchronized clips with O(num_frames) peak frame memory.

    Uses a zero-allocation grab() pass to count exact frames, then retrieves only frames
    belonging to selected clip windows and evicts each frame after its last window yields.
    """
    det = detector or build_face_detector("haar")
    n, fps = _probe_frame_count_and_fps(video_path)
    if n <= 0:
        raise ValueError(f"No readable frames found in video: {video_path}")

    if n <= num_frames:
        indices = np.linspace(0, n - 1, num_frames, dtype=int).tolist()
        clip_frames, fps_read = _read_frames_at_indices(video_path, indices)
        yield extract_synchronized_clip_from_frames(
            raw_frames=clip_frames,
            detector=det,
            image_size=image_size,
            face_margin=face_margin,
            min_detected_frames=min_detected_frames,
            start_sec=0.0,
            end_sec=round(n / max(fps_read, 1.0), 3),
            compute_residual=compute_residual,
        )
        return

    step = max(1, stride)
    starts = list(range(0, max(1, n - num_frames + 1), step))
    last_start = n - num_frames
    if starts[-1] != last_start:
        starts.append(last_start)
    if len(starts) > max_clips:
        pick = np.linspace(0, len(starts) - 1, max_clips, dtype=int)
        starts = [starts[i] for i in pick]

    # Map each needed frame index to the last clip index that references it.
    last_use: dict[int, int] = {}
    for clip_idx, start_idx in enumerate(starts):
        for fi in range(start_idx, start_idx + num_frames):
            last_use[fi] = clip_idx
    max_needed_idx = starts[-1] + num_frames - 1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")

    buffer: dict[int, np.ndarray] = {}
    cursor = 0
    frame_idx = 0
    try:
        while frame_idx <= max_needed_idx and cursor < len(starts):
            if not cap.grab():
                break
            if frame_idx in last_use:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    buffer[frame_idx] = frame

            while cursor < len(starts) and starts[cursor] + num_frames - 1 <= frame_idx:
                start_idx = starts[cursor]
                end_idx = start_idx + num_frames - 1
                clip_frames = [buffer[fi] for fi in range(start_idx, end_idx + 1) if fi in buffer]
                if clip_frames:
                    while len(clip_frames) < num_frames:
                        clip_frames.append(clip_frames[-1])
                    yield extract_synchronized_clip_from_frames(
                        raw_frames=clip_frames,
                        detector=det,
                        image_size=image_size,
                        face_margin=face_margin,
                        min_detected_frames=min_detected_frames,
                        start_sec=round(start_idx / fps, 3),
                        end_sec=round((end_idx + 1) / fps, 3),
                        compute_residual=compute_residual,
                    )
                for fi in [k for k in list(buffer.keys()) if last_use.get(k, -1) <= cursor]:
                    buffer.pop(fi, None)
                cursor += 1
            frame_idx += 1

        # Flush any trailing clip windows if stream stopped slightly short of grab() count.
        while cursor < len(starts) and buffer:
            start_idx = starts[cursor]
            end_idx = start_idx + num_frames - 1
            keys_sorted = sorted(buffer.keys())
            clip_frames = []
            for fi in range(start_idx, end_idx + 1):
                if fi in buffer:
                    clip_frames.append(buffer[fi])
                else:
                    earlier = [k for k in keys_sorted if k <= fi]
                    pick_key = earlier[-1] if earlier else keys_sorted[0]
                    clip_frames.append(buffer[pick_key])
            yield extract_synchronized_clip_from_frames(
                raw_frames=clip_frames,
                detector=det,
                image_size=image_size,
                face_margin=face_margin,
                min_detected_frames=min_detected_frames,
                start_sec=round(start_idx / fps, 3),
                end_sec=round((end_idx + 1) / fps, 3),
                compute_residual=compute_residual,
            )
            for fi in [k for k in list(buffer.keys()) if last_use.get(k, -1) <= cursor]:
                buffer.pop(fi, None)
            cursor += 1
    finally:
        buffer.clear()
        cap.release()


def extract_overlapping_clips(
    video_path: str | Path,
    num_frames: int = 16,
    stride: int = 8,
    image_size: int = 224,
    face_margin: float = 0.15,
    min_detected_frames: int = 1,
    detector: Optional[FaceDetector] = None,
    max_clips: int = 32,
    compute_residual: bool = True,
) -> List[ClipExtractionResult]:
    """
    Decode video and extract overlapping 16-frame face-synchronized clips with exact timestamps.
    """
    return list(
        iter_overlapping_clips(
            video_path=video_path,
            num_frames=num_frames,
            stride=stride,
            image_size=image_size,
            face_margin=face_margin,
            min_detected_frames=min_detected_frames,
            detector=detector,
            max_clips=max_clips,
            compute_residual=compute_residual,
        )
    )
