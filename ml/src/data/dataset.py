from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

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
        cache_dir: Optional[str | Path] = None,
        face_detector: str = "haar",
        min_face_size: int = 40,
        yunet_model_path: Optional[str | Path] = None,
        face_score_threshold: float = 0.6,
        strong_webcam_aug: bool = False,
    ) -> None:
        self.rows = list(rows)
        self.num_frames = num_frames
        self.image_size = image_size
        self.face_margin = face_margin
        self.min_detected_frames = min_detected_frames
        self.train_mode = train_mode
        self.strong_webcam_aug = bool(strong_webcam_aug and train_mode)
        self.augmentor = ClipAugmentor(strong_webcam_aug=self.strong_webcam_aug)
        self.seed = seed
        self.face_detector = face_detector
        self.face_score_threshold = face_score_threshold
        self.detector = build_face_detector(
            face_detector,
            min_face_size=min_face_size,
            yunet_model_path=yunet_model_path,
            score_threshold=face_score_threshold,
        )
        self.drop_no_face_fallback_zeros = drop_no_face_Fallback_zeros
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, row: ManifestRow) -> str:
        raw = f"{row.video_path}|{self.num_frames}|{self.image_size}|{self.face_margin}|{self.min_detected_frames}"
        if self.face_detector != "haar":
            raw += f"|{self.face_detector}|{self.face_score_threshold:.3f}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_path(self, row: ManifestRow) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{self._cache_key(row)}.npz"

    def _load_or_extract_clip(self, row: ManifestRow) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        cache_path = self._cache_path(row)
        if cache_path is not None and cache_path.exists():
            try:
                with np.load(cache_path) as cached:
                    face_ok = bool(cached["face_ok"].item())
                    if not face_ok:
                        return False, None, None
                    appearance = cached["appearance_u8"].astype(np.float32) / 255.0
                    return True, appearance, None
            except Exception:
                pass

        clip = extract_synchronized_clip(
            video_path=row.video_path,
            num_frames=self.num_frames,
            image_size=self.image_size,
            face_margin=self.face_margin,
            min_detected_frames=self.min_detected_frames,
            detector=self.detector,
        )
        face_ok = bool(clip.face_detected and clip.appearance is not None)
        if cache_path is not None:
            if face_ok and clip.appearance is not None:
                appearance_u8 = np.clip(clip.appearance * 255.0, 0.0, 255.0).round().astype(np.uint8)
            else:
                appearance_u8 = np.empty((0,), dtype=np.uint8)
            tmp_path = cache_path.parent / f".tmp_{cache_path.stem}_{os.getpid()}_{threading.get_ident()}.npz"
            try:
                np.savez(tmp_path, appearance_u8=appearance_u8, face_ok=np.bool_(face_ok))
                os.replace(tmp_path, cache_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

        if not face_ok or clip.appearance is None:
            return False, None, None
        return True, clip.appearance, clip.residual

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        face_ok, appearance, cached_residual = self._load_or_extract_clip(row)

        if not face_ok or appearance is None:
            zeros = np.zeros((self.num_frames, 3, self.image_size, self.image_size), dtype=np.float32)
            return (
                torch.from_numpy(zeros),
                torch.from_numpy(zeros.copy()),
                torch.tensor(row.label, dtype=torch.float32),
                torch.tensor(False, dtype=torch.bool),
                row.video_path,
            )

        if self.train_mode:
            rng = np.random.default_rng(self.seed + idx)
            appearance = self.augmentor(appearance, rng=rng)
            residual = compute_residual_motion(appearance)
        else:
            residual = cached_residual if cached_residual is not None else compute_residual_motion(appearance)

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


def prewarm_clip_cache(datasets: Sequence[DeepfakeClipDataset], log_every: int = 10) -> int:
    """Populate missing deterministic clip cache entries once across datasets."""
    pending: List[Tuple[DeepfakeClipDataset, ManifestRow]] = []
    seen_paths: set[Path] = set()
    cache_dirs: set[Path] = set()
    total_entries = 0

    for ds in datasets:
        if ds.cache_dir is None:
            continue
        cache_dirs.add(ds.cache_dir)
        for row in ds.rows:
            cache_path = ds._cache_path(row)
            if cache_path is None or cache_path in seen_paths:
                continue
            seen_paths.add(cache_path)
            total_entries += 1
            if not cache_path.exists():
                pending.append((ds, row))

    if not cache_dirs:
        return 0
    dirs_str = ", ".join(str(p) for p in sorted(cache_dirs))
    if not pending:
        print(f"[cache] Clip cache ready ({total_entries} clips) at {dirs_str}", flush=True)
        return 0

    print(
        f"[cache] Pre-warming clip cache ({len(pending)}/{total_entries} uncached) at {dirs_str}...",
        flush=True,
    )
    t0 = time.perf_counter()
    for idx, (ds, row) in enumerate(pending, start=1):
        ds._load_or_extract_clip(row)
        if idx % max(log_every, 1) == 0 or idx == len(pending):
            dt = time.perf_counter() - t0
            print(f"[cache] Pre-warmed {idx}/{len(pending)} clips ({dt:.1f}s)", flush=True)
    return len(pending)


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
    cache_dir: Optional[str | Path] = None,
    face_detector: str = "haar",
    min_face_size: int = 40,
    yunet_model_path: Optional[str | Path] = None,
    face_score_threshold: float = 0.6,
    strong_webcam_aug: bool = False,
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
        cache_dir=cache_dir,
        face_detector=face_detector,
        min_face_size=min_face_size,
        yunet_model_path=yunet_model_path,
        face_score_threshold=face_score_threshold,
        strong_webcam_aug=strong_webcam_aug,
    )
    val_ds = DeepfakeClipDataset(
        val_rows,
        num_frames=num_frames,
        image_size=image_size,
        face_margin=face_margin,
        min_detected_frames=min_detected_frames,
        train_mode=False,
        seed=seed,
        cache_dir=cache_dir,
        face_detector=face_detector,
        min_face_size=min_face_size,
        yunet_model_path=yunet_model_path,
        face_score_threshold=face_score_threshold,
    )
    test_ds = DeepfakeClipDataset(
        test_rows,
        num_frames=num_frames,
        image_size=image_size,
        face_margin=face_margin,
        min_detected_frames=min_detected_frames,
        train_mode=False,
        seed=seed,
        cache_dir=cache_dir,
        face_detector=face_detector,
        min_face_size=min_face_size,
        yunet_model_path=yunet_model_path,
        face_score_threshold=face_score_threshold,
    )

    if cache_dir is not None:
        prewarm_clip_cache([train_ds, val_ds, test_ds])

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
