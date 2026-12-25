from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ClipAugmentor:
    """
    Clip-consistent spatial/photometric augmentation for training sequences [T, H, W, 3].
    When `strong_webcam_aug=True`, applies ColorJitter-equivalent lighting/white-balance,
    gamma, sharpness/blur, and mild JPEG compression to reduce false positives on real webcam footage.
    """

    flip_prob: float = 0.5
    brightness_delta: float = 0.1
    blur_prob: float = 0.15
    strong_webcam_aug: bool = False

    def _apply_jpeg_reencode(self, frames: np.ndarray, quality: int) -> np.ndarray:
        encoded_frames = []
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        for frame in frames:
            u8_rgb = np.clip(frame * 255.0, 0.0, 255.0).round().astype(np.uint8)
            u8_bgr = cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", u8_bgr, encode_params)
            if ok:
                decoded_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if decoded_bgr is not None:
                    decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    encoded_frames.append(decoded_rgb)
                    continue
            encoded_frames.append(frame)
        return np.stack(encoded_frames, axis=0).astype(np.float32)

    def _apply_strong_webcam_aug(self, out: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # 1. Gentle random gamma (webcam exposure curve variation)
        if rng.random() < 0.65:
            gamma = float(rng.uniform(0.80, 1.25))
            out = np.power(np.clip(out, 1e-6, 1.0), gamma).astype(np.float32)

        # 2. ColorJitter-equivalent contrast, brightness, and white-balance channel gains
        contrast = float(rng.uniform(0.80, 1.25))
        brightness = float(rng.uniform(0.85, 1.15))
        wb_gains = rng.uniform(0.90, 1.10, size=(1, 1, 1, 3)).astype(np.float32)
        mean_val = out.mean(axis=(1, 2), keepdims=True)
        out = (out - mean_val) * contrast + mean_val
        out = out * brightness * wb_gains
        out = np.clip(out, 0.0, 1.0).astype(np.float32)

        # 3. Saturation jitter
        if rng.random() < 0.70:
            sat = float(rng.uniform(0.75, 1.30))
            luma = (
                0.299 * out[..., 0:1] + 0.587 * out[..., 1:2] + 0.114 * out[..., 2:3]
            ).astype(np.float32)
            out = np.clip(luma + sat * (out - luma), 0.0, 1.0).astype(np.float32)

        # 4. Gentle sharpness OR mild Gaussian blur (sensor softness vs smartphone sharpening)
        effect_roll = float(rng.random())
        if effect_roll < 0.30:
            sigma = float(rng.uniform(0.4, 1.0))
            out = np.stack([cv2.GaussianBlur(f, (3, 3), sigmaX=sigma) for f in out], axis=0).astype(np.float32)
        elif effect_roll < 0.65:
            alpha = float(rng.uniform(0.15, 0.45))
            sharpened = [
                cv2.addWeighted(f, 1.0 + alpha, cv2.GaussianBlur(f, (3, 3), sigmaX=0.8), -alpha, 0.0)
                for f in out
            ]
            out = np.clip(np.stack(sharpened, axis=0), 0.0, 1.0).astype(np.float32)

        # 5. Mild JPEG re-encoding simulation (browser/webcam H.264/MJPEG compression artifacts)
        if rng.random() < 0.50:
            quality = int(rng.integers(55, 96))
            out = self._apply_jpeg_reencode(out, quality=quality)

        return np.ascontiguousarray(np.clip(out, 0.0, 1.0).astype(np.float32))

    def __call__(self, frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = frames.copy()
        if rng.random() < self.flip_prob:
            out = np.ascontiguousarray(out[:, :, ::-1, :])

        if self.strong_webcam_aug:
            return self._apply_strong_webcam_aug(out, rng)

        scale = float(1.0 + rng.uniform(-self.brightness_delta, self.brightness_delta))
        out = np.clip(out * scale, 0.0, 1.0).astype(np.float32)

        if rng.random() < self.blur_prob:
            out = np.stack([cv2.GaussianBlur(f, (3, 3), 0) for f in out], axis=0).astype(np.float32)
        return out
