from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ClipAugmentor:
    """Clip-consistent spatial/photometric augmentation for training sequences [T, H, W, 3]."""

    flip_prob: float = 0.5
    brightness_delta: float = 0.1
    blur_prob: float = 0.15

    def __call__(self, frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = frames.copy()
        if rng.random() < self.flip_prob:
            out = np.ascontiguousarray(out[:, :, ::-1, :])

        scale = float(1.0 + rng.uniform(-self.brightness_delta, self.brightness_delta))
        out = np.clip(out * scale, 0.0, 1.0).astype(np.float32)

        if rng.random() < self.blur_prob:
            out = np.stack([cv2.GaussianBlur(f, (3, 3), 0) for f in out], axis=0).astype(np.float32)
        return out
