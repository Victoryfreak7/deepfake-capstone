from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ml.src.config import PreprocessingConfig, TrainConfig, load_config
from ml.src.utils.seed import set_seed


def test_load_default_config() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.preprocessing.num_frames == 16
    assert cfg.preprocessing.image_size == 224
    assert cfg.preprocessing.cache_dir == "ml/data/clip_cache"
    assert PreprocessingConfig().cache_dir is None
    assert cfg.training.gradient_accumulation_steps == 1
    assert cfg.training.log_every_steps == 0
    assert cfg.training.mps_autocast_dtype is None
    assert cfg.model.mode in {"appearance_only", "motion_only", "fused"}
    assert cfg.training.ablation_seeds == [42, 123, 999]


def test_train_config_low_ram_validation() -> None:
    cfg = TrainConfig(
        batch_size=1,
        gradient_accumulation_steps=8,
        mps_autocast_dtype="bfloat16",
        log_every_steps=20,
        label_smoothing=0.05,
    )
    assert cfg.gradient_accumulation_steps == 8
    assert cfg.mps_autocast_dtype == "bfloat16"
    assert cfg.label_smoothing == 0.05
    assert TrainConfig().label_smoothing == 0.0
    assert PreprocessingConfig().strong_webcam_aug is False
    assert PreprocessingConfig(strong_webcam_aug=True).strong_webcam_aug is True
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        TrainConfig(gradient_accumulation_steps=0)
    with pytest.raises(ValueError, match="log_every_steps"):
        TrainConfig(log_every_steps=-1)
    with pytest.raises(ValueError, match="label_smoothing"):
        TrainConfig(label_smoothing=-0.01)
    with pytest.raises(ValueError, match="label_smoothing"):
        TrainConfig(label_smoothing=0.5)
    with pytest.raises(ValueError, match="mps_autocast_dtype"):
        TrainConfig(mps_autocast_dtype="int8")
    assert PreprocessingConfig(face_detector="yunet", face_score_threshold=0.7).face_detector == "yunet"
    with pytest.raises(ValueError, match="face_detector"):
        PreprocessingConfig(face_detector="invalid")
    with pytest.raises(ValueError, match="face_score_threshold"):
        PreprocessingConfig(face_score_threshold=0.0)


def test_load_scaleup_kaggle_config() -> None:
    cfg = load_config(Path("configs/scaleup_kaggle.yaml"))
    assert cfg.preprocessing.face_detector == "yunet"
    assert cfg.preprocessing.yunet_model_path == "artifacts/models/face_detection_yunet_2023mar.onnx"
    assert cfg.preprocessing.strong_webcam_aug is True
    assert cfg.model.appearance_backbone == "efficientnet_b0"
    assert cfg.training.label_smoothing == 0.05
    assert cfg.training.balance_train_sampler is True
    assert cfg.training.amp is True


def test_seed_reproducibility() -> None:
    set_seed(123, deterministic=True)
    a_np = np.random.rand(4)
    a_torch = torch.randn(4)

    set_seed(123, deterministic=True)
    b_np = np.random.rand(4)
    b_torch = torch.randn(4)

    assert np.allclose(a_np, b_np)
    assert torch.allclose(a_torch, b_torch)
