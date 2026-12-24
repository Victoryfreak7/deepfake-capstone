from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ml.src.config import PreprocessingConfig, load_config
from ml.src.utils.seed import set_seed


def test_load_default_config() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.preprocessing.num_frames == 16
    assert cfg.preprocessing.image_size == 224
    assert cfg.preprocessing.cache_dir == "ml/data/clip_cache"
    assert PreprocessingConfig().cache_dir is None
    assert cfg.model.mode in {"appearance_only", "motion_only", "fused"}
    assert cfg.training.ablation_seeds == [42, 123, 999]


def test_seed_reproducibility() -> None:
    set_seed(123, deterministic=True)
    a_np = np.random.rand(4)
    a_torch = torch.randn(4)

    set_seed(123, deterministic=True)
    b_np = np.random.rand(4)
    b_torch = torch.randn(4)

    assert np.allclose(a_np, b_np)
    assert torch.allclose(a_torch, b_torch)
