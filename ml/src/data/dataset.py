from __future__ import annotations

from collections import Counter
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ml.src.data.augmentations import ClipAugmentor
from ml.src.data.face_detection import build_face_detector
from ml.src.data.make_splits import ManifestRow
from ml.src.data.preprocessing import apply_imagenet_norm, extract_synchronized_clip
from ml.src.data.residual_motion import compute_residual_motion


class DeepfakeClipDataset(Dataset):
    """
    Manifest-backed video clip dataset returning:
      appearance: [T, C, H, W] float32 (ImageNet-normalized)
      residual:   [T, C, H, W] float32 (scaled residual differences)
      label:      float32 scalar (0.0 real, 1.0 fake)
      face_ok:    bool flag indicating whether a face was detected
    """

    def __init__(
        self,
        rows: List[ManifestRow],
        num_frames: int = 16,
        image_size: int = 224,
        face_margin: float = 0.15,
        min_detected_frames: int = 1,
        train_mode: bool = False,
        seed: int = 42,
        drop_no_face_Fallback_zeros: bool = True,
    ) -> None:
        self.rows = list(rows)
        self.num_frames = num_frames
        self.image_size = image_size
        self.face_margin = face_margin
        self.min_detected_frames = min_detected_frames
        self.train_mode = train_mode
        self.augmentor = ClipAugmentor()
        self.seed = seed
        self.detector = build_face_detector("haar")
        self.drop_no_face_fallback_zeros = drop_no_face_Fallback_zeros

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        clip = extract_synchronized_clip(
            video_path=row.video_path,
            num_frames=self.num_frames,
            image_size=self.image_size,
            face_margin=self.face_margin,
            min_detected_frames=self.min_detected_frames,
            detector=self.detector,
        )

        if not clip.face_detected or clip.appearance is None:
            zeros = np.zeros((self.num_frames, 3, self.image_size, self.image_size), dtype=np.float32)
            return (
                torch.from_numpy(zeros),
                torch.from_numpy(zeros.copy()),
                torch.tensor(row.label, dtype=torch.float32),
                torch.tensor(False, dtype=torch.bool),
                row.video_path,
            )

        appearance = clip.appearance
        if self.train_mode:
            rng = np.random.default_rng(self.seed + idx)
            appearance = self.augmentor(appearance, rng=rng)
            residual = compute_residual_motion(appearance)
        else:
            residual = clip.residual if clip.residual is not None else compute_residual_motion(appearance)

        appearance_norm = apply_imagenet_norm(appearance)
        app_tensor = torch.from_numpy(appearance_norm).permute(0, 3, 1, 2).contiguous()
        res_tensor = torch.from_numpy(residual).permute(0, 3, 1, 2).contiguous()
        label_tensor = torch.tensor(row.label, dtype=torch.float32)
        return (
            app_tensor,
            res_tensor,
            label_tensor,
            torch.tensor(True, dtype=torch.bool),
            row.video_path,
        )


def compute_pos_weight(rows: List[ManifestRow]) -> float:
    counts = Counter(r.label for r in rows)
    neg = max(counts.get(0, 0), 1)
    pos = max(counts.get(1, 0), 1)
    return float(neg / pos)


def build_dataloaders(
    train_rows: List[ManifestRow],
    val_rows: List[ManifestRow],
    test_rows: List[ManifestRow],
    batch_size: int = 8,
    num_frames: int = 16,
    image_size: int = 224,
    face_margin: float = 0.15,
    min_detected_frames: int = 1,
    num_workers: int = 2,
    balance_train_sampler: bool = False,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test DataLoaders.
    Validation and test distributions remain strictly unaltered.
    """
    train_ds = DeepfakeClipDataset(
        train_rows,
        num_frames=num_frames,
        image_size=image_size,
        face_margin=face_margin,
        min_detected_frames=min_detected_frames,
        train_mode=True,
        seed=seed,
    )
    val_ds = DeepfakeClipDataset(
        val_rows,
        num_frames=num_frames,
        image_size=image_size,
        face_margin=face_margin,
        min_detected_frames=min_detected_frames,
        train_mode=False,
        seed=seed,
    )
    test_ds = DeepfakeClipDataset(
        test_rows,
        num_frames=num_frames,
        image_size=image_size,
        face_margin=face_margin,
        min_detected_frames=min_detected_frames,
        train_mode=False,
        seed=seed,
    )

    pin = torch.cuda.is_available()
    sampler: Optional[WeightedRandomSampler] = None
    shuffle_train = True
    if balance_train_sampler and train_rows:
        counts = Counter(r.label for r in train_rows)
        sample_weights = [1.0 / max(counts[r.label], 1) for r in train_rows]
        gen = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True, generator=gen)
        shuffle_train = False

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader
