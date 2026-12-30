"""Train a still-image deepfake baseline (EfficientNet-B0) with frozen val-threshold evaluation.

Expected folder layout under paths.data_root:
  train/{real,fake}/*.{jpg,jpeg,png,webp}
  val/{real,fake}/*.{jpg,jpeg,png,webp}
  test/{real,fake}/*.{jpg,jpeg,png,webp}
  external_test/{real,fake}/*.{jpg,jpeg,png,webp}   # optional new unseen test set (never Celeb-DF v2)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CLASS_TO_LABEL = {"real": 0, "fake": 1}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_split_items(split_dir: Path) -> List[Tuple[Path, int]]:
    items: List[Tuple[Path, int]] = []
    for class_name, label in CLASS_TO_LABEL.items():
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            continue
        for p in sorted(class_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                items.append((p, label))
    return items


class ImageBinaryDataset(Dataset[Tuple[torch.Tensor, int]]):
    def __init__(self, items: List[Tuple[Path, int]], transform: transforms.Compose) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            return self.transform(rgb), label


def build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_tf, eval_tf


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, object]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall),
        "specificity": float(specificity),
        "fpr": float(fpr),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def select_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray, step: float = 0.01) -> float:
    best_thr = 0.5
    best_f1 = -1.0
    for raw_thr in np.arange(0.05, 0.96, step):
        thr = round(float(raw_thr), 4)
        score = float(f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = thr
    return best_thr


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    desc: str = "eval",
) -> Tuple[np.ndarray, np.ndarray]:
    import sys

    model.eval()
    ys: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    for x, y in tqdm(loader, desc=desc, file=sys.stdout, mininterval=2.0, dynamic_ncols=False, leave=False):
        x = x.to(device, non_blocking=True)
        logits = model(x).squeeze(-1)
        p = torch.sigmoid(logits).cpu().numpy()
        ys.append(y.numpy())
        probs.append(p)
    return np.concatenate(ys), np.concatenate(probs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train still-image EfficientNet-B0 deepfake baseline.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    exp = cfg["experiment"]
    paths = cfg["paths"]
    eval_cfg = cfg.get("evaluation", {})

    set_seed(int(exp["seed"]))
    data_root = Path(paths["data_root"])
    results_dir = Path(paths["results_dir"])
    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / paths["checkpoint_name"]

    train_items = collect_split_items(data_root / "train")
    val_items = collect_split_items(data_root / "val")
    test_items = collect_split_items(data_root / "test")
    ext_items = collect_split_items(data_root / "external_test")
    if not train_items or not val_items:
        raise SystemExit(f"Expected non-empty train/ and val/ under {data_root} with real/ and fake/ folders.")

    train_tf, eval_tf = build_transforms(int(exp["image_size"]))
    train_ds = ImageBinaryDataset(train_items, train_tf)
    val_ds = ImageBinaryDataset(val_items, eval_tf)

    labels = np.array([lbl for _, lbl in train_items])
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    weights = np.where(labels == 0, 1.0 / max(1.0, counts[0]), 1.0 / max(1.0, counts[1]))
    sampler = WeightedRandomSampler(weights.tolist(), num_samples=len(weights), replacement=True)

    bs = int(exp["batch_size"])
    nw = int(exp.get("num_workers", 2))
    train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, num_workers=nw, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)

    import sys

    import timm

    print(
        f"[init] train={len(train_items)} val={len(val_items)} test={len(test_items)} "
        f"external_test={len(ext_items)} bs={bs} num_workers={nw}",
        flush=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[init] device={device} loading backbone={exp['backbone']}...", flush=True)
    model = timm.create_model(
        exp["backbone"],
        pretrained=bool(exp.get("pretrained", True)),
        num_classes=1,
    ).to(device)
    print("[init] backbone ready, starting training...", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(exp["learning_rate"]),
        weight_decay=float(exp["weight_decay"]),
    )
    smoothing = float(exp.get("label_smoothing", 0.05))
    bce = nn.BCEWithLogitsLoss()
    use_amp = bool(exp.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_auc = -1.0
    patience = int(exp.get("early_stop_patience", 5))
    bad_epochs = 0

    total_epochs = int(exp["epochs"])
    for epoch in range(1, total_epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{total_epochs} [train]",
            file=sys.stdout,
            mininterval=2.0,
            dynamic_ncols=False,
        )
        for step, (x, y) in enumerate(pbar, start=1):
            x = x.to(device, non_blocking=True)
            y_f = y.float().to(device, non_blocking=True)
            y_smooth = y_f * (1.0 - smoothing) + 0.5 * smoothing
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x).squeeze(-1)
                loss = bce(logits, y_smooth)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(y)
            seen += len(y)
            pbar.set_postfix(loss=f"{total_loss / seen:.4f}")
            if step == 1 or step % 100 == 0:
                print(
                    f"[ep {epoch:02d}/{total_epochs}] step {step}/{len(train_loader)} loss={total_loss / seen:.4f}",
                    flush=True,
                )

        yv, pv = predict_loader(model, val_loader, device, desc=f"Epoch {epoch:02d}/{total_epochs} [val]")
        val_auc = float(roc_auc_score(yv, pv)) if len(np.unique(yv)) == 2 else 0.0
        print(f"Epoch {epoch:02d} | loss={total_loss/len(train_ds):.4f} | val_auc={val_auc:.4f}")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            bad_epochs = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    yv, pv = predict_loader(model, val_loader, device, desc="Final [val]")
    thr = select_best_f1_threshold(yv, pv, step=float(eval_cfg.get("threshold_grid_step", 0.01)))

    report: Dict[str, object] = {
        "experiment": exp["name"],
        "backbone": exp["backbone"],
        "seed": int(exp["seed"]),
        "threshold_selected_on": "val_f1",
        "threshold": thr,
        "val_metrics": compute_metrics(yv, pv, thr),
    }
    if test_items:
        test_loader = DataLoader(ImageBinaryDataset(test_items, eval_tf), batch_size=bs, shuffle=False, num_workers=nw)
        yt, pt = predict_loader(model, test_loader, device, desc="Final [test]")
        report["test_metrics"] = compute_metrics(yt, pt, thr)
    if ext_items:
        ext_loader = DataLoader(ImageBinaryDataset(ext_items, eval_tf), batch_size=bs, shuffle=False, num_workers=nw)
        ye, pe = predict_loader(model, ext_loader, device, desc="Final [external_test]")
        report["external_test_metrics"] = compute_metrics(ye, pe, thr)

    out_json = results_dir / "image_baseline.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved checkpoint to {ckpt_path} and metrics to {out_json}")


if __name__ == "__main__":
    main()
