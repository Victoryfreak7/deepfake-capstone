from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ml.src.training.train_image_baseline import (
    ImageBinaryDataset,
    build_transforms,
    collect_split_items,
    compute_metrics,
    select_best_f1_threshold,
)


def test_image_dataset_and_metrics(tmp_path: Path) -> None:
    real_dir = tmp_path / "train" / "real"
    fake_dir = tmp_path / "train" / "fake"
    real_dir.mkdir(parents=True)
    fake_dir.mkdir(parents=True)

    for i in range(2):
        Image.fromarray(np.full((32, 32, 3), 100 + i, dtype=np.uint8)).save(real_dir / f"r{i}.png")
        Image.fromarray(np.full((32, 32, 3), 200 + i, dtype=np.uint8)).save(fake_dir / f"f{i}.jpg")

    items = collect_split_items(tmp_path / "train")
    assert len(items) == 4
    assert {lbl for _, lbl in items} == {0, 1}

    _, eval_tf = build_transforms(64)
    ds = ImageBinaryDataset(items, eval_tf)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y in (0, 1)

    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    thr = select_best_f1_threshold(y_true, y_prob)
    m = compute_metrics(y_true, y_prob, thr)
    assert m["roc_auc"] == 1.0
    assert m["fpr"] == 0.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]
