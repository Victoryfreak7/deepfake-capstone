from __future__ import annotations

from typing import List

import numpy as np


def compute_residual_motion(frames: np.ndarray | List[np.ndarray]) -> np.ndarray:
    """
    Compute frame-difference residuals R_t = |F_t - F_{t-1}| with R_0 = 0.

    Args:
        frames: [T, H, W, C] float32 array or list of [H, W, C] arrays.
    Returns:
        residuals: [T, H, W, C] float32 array.
    """
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D frames [T, H, W, C], got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr

    residuals = np.zeros_like(arr, dtype=np.float32)
    if arr.shape[0] > 1:
        residuals[1:] = np.abs(arr[1:] - arr[:-1])
    return residuals
