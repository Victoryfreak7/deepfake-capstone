from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml.src.training.distill_image_ensemble import (
    DistillImageDataset,
    FeatureProbe,
    binary_kd_loss,
    build_robust_train_transform,
    train_feature_probe,
)


def test_robust_transform_and_distill_dataset(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    rng = np.random.default_rng(7)
    arr = rng.integers(40, 220, size=(96, 96, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_path)

    tf = build_robust_train_transform(
        64,
        aug_cfg={
            "jpeg_prob": 1.0,
            "blur_prob": 1.0,
            "downscale_prob": 1.0,
            "low_light_prob": 1.0,
        },
    )
    ds = DistillImageDataset([(img_path, 1)], np.array([2.5], dtype=np.float32), tf)
    x, y, t_logit = ds[0]
    assert x.shape == (3, 64, 64)
    assert torch.isfinite(x).all()
    assert y == 1
    assert t_logit == 2.5


def test_binary_kd_loss_behavior() -> None:
    targets = torch.tensor([0.0, 1.0, 0.0, 1.0])
    teacher_logits = torch.tensor([-3.0, 3.0, -2.5, 2.5])
    good_student = torch.tensor([-2.8, 2.8, -2.3, 2.3])
    bad_student = torch.tensor([2.8, -2.8, 2.3, -2.3])

    loss_good = binary_kd_loss(good_student, targets, teacher_logits, alpha=0.7, temperature=2.0)
    loss_bad = binary_kd_loss(bad_student, targets, teacher_logits, alpha=0.7, temperature=2.0)
    assert torch.isfinite(loss_good) and torch.isfinite(loss_bad)
    assert loss_good.item() < loss_bad.item()

    loss_hard_only = binary_kd_loss(good_student, targets, teacher_logits, alpha=0.0, temperature=2.0)
    assert torch.isfinite(loss_hard_only)


def test_feature_probe_learns_separable_features() -> None:
    rng = np.random.default_rng(42)
    x_tr = np.vstack(
        [
            rng.normal(-1.5, 0.4, size=(80, 16)),
            rng.normal(1.5, 0.4, size=(80, 16)),
        ]
    ).astype(np.float32)
    y_tr = np.array([0] * 80 + [1] * 80, dtype=np.int64)
    x_val = np.vstack(
        [
            rng.normal(-1.5, 0.4, size=(30, 16)),
            rng.normal(1.5, 0.4, size=(30, 16)),
        ]
    ).astype(np.float32)
    y_val = np.array([0] * 30 + [1] * 30, dtype=np.int64)

    probe, val_auc = train_feature_probe(
        x_tr, y_tr, x_val, y_val, device=torch.device("cpu"), epochs=15, batch_size=32, lr=0.05
    )
    assert isinstance(probe, FeatureProbe)
    assert val_auc > 0.99
