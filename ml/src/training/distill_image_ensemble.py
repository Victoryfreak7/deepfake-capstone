"""Distill a frozen multi-backbone foundation ensemble (DINOv2 + OpenCLIP) into a compact ONNX-ready student.

Stages (each caches intermediate artifacts to paths.cache_dir for safe Kaggle restarts):
  1. extract: Single FP16 no_grad pass over each teacher using its native timm mean/std.
  2. probe:   Train regularized linear/MLP probes for each individual teacher and the concatenated ensemble;
              select thresholds strictly on val/ and save soft teacher logits for train/.
  3. distill: Train a compact student (default: efficientnet_b0, ~15.3 MB FP32 ONNX) with robust
              low-light/blur/JPEG/downscale augmentations using binary Hinton KD + smoothed BCE.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from ml.src.training.train_image_baseline import (
    collect_split_items,
    compute_metrics,
    select_best_f1_threshold,
    set_seed,
)


class RandomJPEGCompression:
    """Re-encode PIL image through JPEG in memory to simulate social-media compression."""

    def __init__(self, p: float = 0.5, quality_min: int = 45, quality_max: int = 95) -> None:
        self.p = float(p)
        self.quality_min = int(quality_min)
        self.quality_max = int(quality_max)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        quality = random.randint(self.quality_min, self.quality_max)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert("RGB")


class RandomDownscaleUpscale:
    """Downscale then upscale back to original size to simulate low-resolution web crops."""

    def __init__(self, p: float = 0.25, scale_min: float = 0.45) -> None:
        self.p = float(p)
        self.scale_min = max(0.1, min(1.0, float(scale_min)))

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        scale = random.uniform(self.scale_min, 0.9)
        sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        return img.resize((sw, sh), Image.BILINEAR).resize((w, h), Image.BILINEAR)


class RandomGaussianBlur:
    def __init__(self, p: float = 0.25, radius_min: float = 0.3, radius_max: float = 1.5) -> None:
        self.p = float(p)
        self.radius_min = float(radius_min)
        self.radius_max = float(radius_max)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(self.radius_min, self.radius_max)))


class RandomLowLight:
    """Randomly darken/shift exposure so detectors stop treating night-time grain as fake."""

    def __init__(self, p: float = 0.4) -> None:
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        arr = np.asarray(img, dtype=np.float32) / 255.0
        gamma = random.uniform(1.15, 2.2)
        gain = random.uniform(0.55, 0.98)
        arr = np.power(np.clip(arr, 1e-4, 1.0), gamma) * gain
        noise_std = random.uniform(0.0, 0.025)
        if noise_std > 0:
            arr = arr + np.random.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
        out = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")


def build_robust_train_transform(
    image_size: int,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    aug_cfg: Optional[Dict[str, object]] = None,
) -> transforms.Compose:
    cfg = aug_cfg or {}
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            RandomLowLight(p=float(cfg.get("low_light_prob", 0.4))),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            RandomDownscaleUpscale(
                p=float(cfg.get("downscale_prob", 0.25)),
                scale_min=float(cfg.get("downscale_min", 0.45)),
            ),
            RandomGaussianBlur(
                p=float(cfg.get("blur_prob", 0.25)),
                radius_min=float(cfg.get("blur_radius_min", 0.3)),
                radius_max=float(cfg.get("blur_radius_max", 1.5)),
            ),
            RandomJPEGCompression(
                p=float(cfg.get("jpeg_prob", 0.5)),
                quality_min=int(cfg.get("jpeg_quality_min", 45)),
                quality_max=int(cfg.get("jpeg_quality_max", 95)),
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def build_eval_transform(
    image_size: int,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class IndexedImageDataset(Dataset[Tuple[torch.Tensor, int, int]]):
    def __init__(self, items: List[Tuple[Path, int]], transform: transforms.Compose) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        path, label = self.items[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            return self.transform(rgb), label, idx


class DistillImageDataset(Dataset[Tuple[torch.Tensor, int, float]]):
    """Pairs each training image with its ground-truth label and cached teacher soft logit."""

    def __init__(
        self,
        items: List[Tuple[Path, int]],
        teacher_logits: np.ndarray,
        transform: transforms.Compose,
    ) -> None:
        if len(items) != len(teacher_logits):
            raise ValueError(
                f"items ({len(items)}) and teacher_logits ({len(teacher_logits)}) length mismatch."
            )
        self.items = items
        self.teacher_logits = teacher_logits.astype(np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, float]:
        path, label = self.items[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            return self.transform(rgb), label, float(self.teacher_logits[idx])


class FeatureProbe(nn.Module):
    """Regularized linear probe over L2-normalized frozen foundation features (UnivFD-style)."""

    def __init__(self, in_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(x)).squeeze(-1)


def binary_kd_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    teacher_logits: torch.Tensor,
    alpha: float = 0.7,
    temperature: float = 2.0,
    label_smoothing: float = 0.03,
) -> torch.Tensor:
    """Binary Hinton knowledge distillation + label-smoothed ground-truth BCE."""
    y_smooth = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    hard_loss = F.binary_cross_entropy_with_logits(student_logits, y_smooth)
    t = max(0.5, float(temperature))
    soft_targets = torch.sigmoid(teacher_logits / t)
    soft_loss = F.binary_cross_entropy_with_logits(student_logits / t, soft_targets) * (t * t)
    a = max(0.0, min(1.0, float(alpha)))
    return (1.0 - a) * hard_loss + a * soft_loss


def _extract_teacher_features(
    teacher_cfg: Dict[str, object],
    split_items: Dict[str, List[Tuple[Path, int]]],
    cache_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    fp16: bool,
    aug_views: int,
    aug_cfg: Dict[str, object],
) -> Dict[str, np.ndarray]:
    import timm

    t_name = str(teacher_cfg["name"])
    timm_id = str(teacher_cfg["timm_id"])
    img_size = int(teacher_cfg.get("img_size", 224))
    cache_dir.mkdir(parents=True, exist_ok=True)

    needed_splits: List[Tuple[str, str, bool]] = []
    for split_name in ("train", "val", "test", "external_test"):
        if not split_items.get(split_name):
            continue
        needed_splits.append((split_name, split_name, False))
        if split_name == "train":
            for v in range(aug_views):
                needed_splits.append((split_name, f"train_aug{v + 1}", True))

    missing = [
        tag for _sp, tag, _aug in needed_splits if not (cache_dir / f"{tag}_{t_name}.npy").is_file()
    ]
    if missing:
        print(f"[extract:{t_name}] loading {timm_id} (img_size={img_size}) on {device}...", flush=True)
        kwargs: Dict[str, object] = {"pretrained": True, "num_classes": 0}
        try:
            model = timm.create_model(timm_id, img_size=img_size, **kwargs)
        except TypeError:
            model = timm.create_model(timm_id, **kwargs)
        model = model.to(device).eval()
        data_cfg = timm.data.resolve_model_data_config(model)
        mean = tuple(float(v) for v in data_cfg["mean"])
        std = tuple(float(v) for v in data_cfg["std"])
        print(f"[extract:{t_name}] native norm mean={mean} std={std}", flush=True)

        use_amp = fp16 and device.type == "cuda"
        for split_name, tag, is_aug in needed_splits:
            out_path = cache_dir / f"{tag}_{t_name}.npy"
            if out_path.is_file():
                continue
            tf = (
                build_robust_train_transform(img_size, mean=mean, std=std, aug_cfg=aug_cfg)  # type: ignore[arg-type]
                if is_aug
                else build_eval_transform(img_size, mean=mean, std=std)  # type: ignore[arg-type]
            )
            ds = IndexedImageDataset(split_items[split_name], tf)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
            feats_list: List[np.ndarray] = []
            with torch.no_grad():
                for step, (x, _y, _idx) in enumerate(
                    tqdm(loader, desc=f"{t_name} [{tag}]", file=sys.stdout, mininterval=2.0, dynamic_ncols=False),
                    start=1,
                ):
                    x = x.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        f = model(x)
                    f = F.normalize(f.float(), dim=-1)
                    feats_list.append(f.cpu().numpy().astype(np.float16))
                    if step == 1 or step % 150 == 0:
                        print(f"[extract:{t_name}][{tag}] step {step}/{len(loader)}", flush=True)
            arr = np.concatenate(feats_list, axis=0)
            np.save(out_path, arr)
            print(f"[extract:{t_name}] cached {out_path.name} shape={arr.shape}", flush=True)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    loaded: Dict[str, np.ndarray] = {}
    for _sp, tag, _aug in needed_splits:
        loaded[tag] = np.load(cache_dir / f"{tag}_{t_name}.npy")
    return loaded


def train_feature_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.3,
    seed: int = 42,
) -> Tuple[FeatureProbe, float]:
    set_seed(seed)
    probe = FeatureProbe(x_train.shape[1], dropout=dropout).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    bce = nn.BCEWithLogitsLoss()

    tx = torch.from_numpy(x_train.astype(np.float32))
    ty = torch.from_numpy(y_train.astype(np.float32))
    vx = torch.from_numpy(x_val.astype(np.float32)).to(device)

    best_auc = -1.0
    best_state = None
    n = len(tx)
    for _ep in range(epochs):
        probe.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            bx = tx[idx].to(device, non_blocking=True)
            by = ty[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = bce(probe(bx), by)
            loss.backward()
            opt.step()
        sched.step()

        probe.eval()
        with torch.no_grad():
            vp = torch.sigmoid(probe(vx)).cpu().numpy()
        auc = float(roc_auc_score(y_val, vp)) if len(np.unique(y_val)) == 2 else 0.0
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    assert best_state is not None
    probe.load_state_dict(best_state)
    probe.eval()
    return probe, best_auc


@torch.no_grad()
def _score_probe(probe: FeatureProbe, x: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    probe.eval()
    logits_list: List[np.ndarray] = []
    for i in range(0, len(x), 2048):
        bx = torch.from_numpy(x[i : i + 2048].astype(np.float32)).to(device)
        logits_list.append(probe(bx).cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    return logits, probs


def _evaluate_probe_all_splits(
    name: str,
    probe: FeatureProbe,
    feats: Dict[str, np.ndarray],
    labels: Dict[str, np.ndarray],
    device: torch.device,
    step: float,
) -> Dict[str, object]:
    _val_logits, val_probs = _score_probe(probe, feats["val"], device)
    thr = select_best_f1_threshold(labels["val"], val_probs, step=step)
    res: Dict[str, object] = {
        "model": name,
        "threshold_selected_on": "val_f1",
        "threshold": thr,
        "val_metrics": compute_metrics(labels["val"], val_probs, thr),
    }
    for sp in ("test", "external_test"):
        if sp in feats and len(labels[sp]) > 0:
            _lg, pr = _score_probe(probe, feats[sp], device)
            res[f"{sp}_metrics"] = compute_metrics(labels[sp], pr, thr)
    return res


@torch.no_grad()
def _predict_student(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    desc: str,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    for x, y, _t in tqdm(loader, desc=desc, file=sys.stdout, mininterval=2.0, dynamic_ncols=False, leave=False):
        x = x.to(device, non_blocking=True)
        logits = model(x).squeeze(-1)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def main() -> None:
    parser = argparse.ArgumentParser(description="DINOv2 + OpenCLIP ensemble -> compact student distillation.")
    parser.add_argument("--config", required=True, help="Path to distillation YAML config.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    exp = cfg["experiment"]
    t_cfg = cfg["teachers"]
    s_cfg = cfg["student"]
    aug_cfg = cfg.get("augmentations", {})
    paths = cfg["paths"]
    eval_cfg = cfg.get("evaluation", {})
    thr_step = float(eval_cfg.get("threshold_grid_step", 0.01))

    seed = int(exp["seed"])
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = Path(paths["data_root"])
    cache_dir = Path(paths["cache_dir"])
    results_dir = Path(paths["results_dir"])
    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    split_items: Dict[str, List[Tuple[Path, int]]] = {}
    labels: Dict[str, np.ndarray] = {}
    for sp in ("train", "val", "test", "external_test"):
        items = collect_split_items(data_root / sp)
        if items:
            split_items[sp] = items
            labels[sp] = np.array([lbl for _, lbl in items], dtype=np.int64)
    if "train" not in split_items or "val" not in split_items:
        raise SystemExit(f"Expected non-empty train/ and val/ under {data_root}.")

    print(
        f"[init] splits={{ {', '.join(f'{k}: {len(v)}' for k, v in split_items.items())} }} device={device}",
        flush=True,
    )

    # Stage 1: Extract & cache frozen teacher features
    aug_views = int(t_cfg.get("aug_views", 0))
    teacher_feats: Dict[str, Dict[str, np.ndarray]] = {}
    for model_spec in t_cfg["models"]:
        t_name = str(model_spec["name"])
        teacher_feats[t_name] = _extract_teacher_features(
            teacher_cfg=model_spec,
            split_items=split_items,
            cache_dir=cache_dir,
            device=device,
            batch_size=int(t_cfg.get("batch_size", 48)),
            num_workers=int(exp.get("num_workers", 2)),
            fp16=bool(t_cfg.get("fp16", True)),
            aug_views=aug_views,
            aug_cfg=aug_cfg,
        )

    # Stage 2: Train individual + concatenated ensemble probes on frozen features
    train_tags = ["train"] + [f"train_aug{v + 1}" for v in range(aug_views)]
    y_train_all = np.concatenate([labels["train"]] * len(train_tags), axis=0)
    probe_reports: Dict[str, Dict[str, object]] = {}
    head_states: Dict[str, Dict[str, torch.Tensor]] = {}

    for t_name, feats_map in teacher_feats.items():
        x_tr = np.concatenate([feats_map[tag] for tag in train_tags], axis=0)
        probe, best_auc = train_feature_probe(
            x_tr,
            y_train_all,
            feats_map["val"],
            labels["val"],
            device=device,
            epochs=int(t_cfg.get("probe_epochs", 25)),
            batch_size=int(t_cfg.get("probe_batch_size", 512)),
            lr=float(t_cfg.get("probe_lr", 1e-3)),
            weight_decay=float(t_cfg.get("probe_weight_decay", 1e-2)),
            dropout=float(t_cfg.get("probe_dropout", 0.3)),
            seed=seed,
        )
        print(f"[probe:{t_name}] best val_auc={best_auc:.4f}", flush=True)
        probe_reports[t_name] = _evaluate_probe_all_splits(t_name, probe, feats_map, labels, device, thr_step)
        head_states[t_name] = {k: v.cpu() for k, v in probe.state_dict().items()}

    # Concatenated multi-backbone ensemble probe
    t_names = [str(m["name"]) for m in t_cfg["models"]]
    ens_feats: Dict[str, np.ndarray] = {}
    for sp in ("train", "val", "test", "external_test"):
        if sp in split_items:
            ens_feats[sp] = np.concatenate([teacher_feats[n][sp] for n in t_names], axis=1)
    ens_train_all = np.concatenate(
        [np.concatenate([teacher_feats[n][tag] for n in t_names], axis=1) for tag in train_tags],
        axis=0,
    )
    ens_probe, ens_best_auc = train_feature_probe(
        ens_train_all,
        y_train_all,
        ens_feats["val"],
        labels["val"],
        device=device,
        epochs=int(t_cfg.get("probe_epochs", 25)),
        batch_size=int(t_cfg.get("probe_batch_size", 512)),
        lr=float(t_cfg.get("probe_lr", 1e-3)),
        weight_decay=float(t_cfg.get("probe_weight_decay", 1e-2)),
        dropout=float(t_cfg.get("probe_dropout", 0.3)),
        seed=seed,
    )
    print(f"[probe:teacher_ensemble] best val_auc={ens_best_auc:.4f}", flush=True)
    probe_reports["teacher_ensemble"] = _evaluate_probe_all_splits(
        "teacher_ensemble", ens_probe, ens_feats, labels, device, thr_step
    )
    head_states["teacher_ensemble"] = {k: v.cpu() for k, v in ens_probe.state_dict().items()}
    torch.save(head_states, ckpt_dir / "teacher_ensemble_heads.pt")

    # Cache clean teacher ensemble soft logits for each train image (aligned 1:1 with split_items["train"])
    train_teacher_logits, _ = _score_probe(ens_probe, ens_feats["train"], device)
    np.save(cache_dir / "teacher_train_logits.npy", train_teacher_logits.astype(np.float32))
    print(
        f"[probe] Teacher ensemble report:\n{json.dumps(probe_reports['teacher_ensemble'], indent=2)}",
        flush=True,
    )

    # Stage 3: Distill ensemble soft logits -> compact student with robust augmentations
    import timm

    img_size = int(exp["image_size"])
    train_tf = build_robust_train_transform(img_size, aug_cfg=aug_cfg)
    eval_tf = build_eval_transform(img_size)
    s_bs = int(s_cfg["batch_size"])
    nw = int(exp.get("num_workers", 2))

    train_loader = DataLoader(
        DistillImageDataset(split_items["train"], train_teacher_logits, train_tf),
        batch_size=s_bs,
        shuffle=True,
        num_workers=nw,
        pin_memory=True,
    )
    val_loader = DataLoader(
        DistillImageDataset(split_items["val"], np.zeros(len(split_items["val"]), dtype=np.float32), eval_tf),
        batch_size=s_bs,
        shuffle=False,
        num_workers=nw,
        pin_memory=True,
    )

    student_backbone = str(s_cfg["backbone"])
    print(f"[distill] loading student={student_backbone}...", flush=True)
    student = timm.create_model(
        student_backbone,
        pretrained=bool(s_cfg.get("pretrained", True)),
        num_classes=1,
    ).to(device)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=float(s_cfg["learning_rate"]),
        weight_decay=float(s_cfg["weight_decay"]),
    )
    total_epochs = int(s_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_epochs))
    use_amp = bool(s_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    kd_alpha = float(s_cfg.get("kd_alpha", 0.7))
    kd_temp = float(s_cfg.get("kd_temperature", 2.0))
    smoothing = float(s_cfg.get("label_smoothing", 0.03))
    patience = int(s_cfg.get("early_stop_patience", 4))
    student_ckpt = ckpt_dir / paths["student_checkpoint_name"]

    best_val_auc = -1.0
    bad_epochs = 0
    for epoch in range(1, total_epochs + 1):
        student.train()
        total_loss = 0.0
        seen = 0
        pbar = tqdm(
            train_loader,
            desc=f"Distill {epoch:02d}/{total_epochs} [train]",
            file=sys.stdout,
            mininterval=2.0,
            dynamic_ncols=False,
        )
        for step, (x, y, t_logit) in enumerate(pbar, start=1):
            x = x.to(device, non_blocking=True)
            yf = y.float().to(device, non_blocking=True)
            tl = t_logit.float().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                s_logits = student(x).squeeze(-1)
                loss = binary_kd_loss(s_logits, yf, tl, alpha=kd_alpha, temperature=kd_temp, label_smoothing=smoothing)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(y)
            seen += len(y)
            pbar.set_postfix(loss=f"{total_loss / seen:.4f}")
            if step == 1 or step % 100 == 0:
                print(
                    f"[distill ep {epoch:02d}/{total_epochs}] step {step}/{len(train_loader)} "
                    f"loss={total_loss / seen:.4f}",
                    flush=True,
                )
        scheduler.step()

        yv, pv = _predict_student(student, val_loader, device, desc=f"Distill {epoch:02d} [val]")
        val_auc = float(roc_auc_score(yv, pv)) if len(np.unique(yv)) == 2 else 0.0
        print(f"[distill] Epoch {epoch:02d} | loss={total_loss / seen:.4f} | val_auc={val_auc:.4f}", flush=True)
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            bad_epochs = 0
            torch.save(student.state_dict(), student_ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[distill] Early stopping at epoch {epoch}.", flush=True)
                break

    student.load_state_dict(torch.load(student_ckpt, map_location=device, weights_only=True))
    yv, pv = _predict_student(student, val_loader, device, desc="Final Student [val]")
    s_thr = select_best_f1_threshold(yv, pv, step=thr_step)
    student_report: Dict[str, object] = {
        "model": f"student_{student_backbone}_distilled",
        "backbone": student_backbone,
        "kd_alpha": kd_alpha,
        "kd_temperature": kd_temp,
        "threshold_selected_on": "val_f1",
        "threshold": s_thr,
        "val_metrics": compute_metrics(yv, pv, s_thr),
    }
    for sp in ("test", "external_test"):
        if sp in split_items:
            sp_loader = DataLoader(
                DistillImageDataset(split_items[sp], np.zeros(len(split_items[sp]), dtype=np.float32), eval_tf),
                batch_size=s_bs,
                shuffle=False,
                num_workers=nw,
            )
            ys, ps = _predict_student(student, sp_loader, device, desc=f"Final Student [{sp}]")
            student_report[f"{sp}_metrics"] = compute_metrics(ys, ps, s_thr)

    full_report = {
        "experiment": exp["name"],
        "seed": seed,
        "teachers": t_cfg["models"],
        "aug_views": aug_views,
        "probes": probe_reports,
        "distilled_student": student_report,
    }
    out_json = results_dir / "distill_report.json"
    out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"Saved student checkpoint to {student_ckpt} and report to {out_json}", flush=True)
    print(json.dumps(full_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
