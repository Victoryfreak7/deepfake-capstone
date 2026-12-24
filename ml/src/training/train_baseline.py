from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.src.config import AppMLConfig, load_config
from ml.src.data.dataset import build_dataloaders, compute_pos_weight
from ml.src.data.make_splits import ManifestRow, load_manifest, validate_manifest_no_leakage
from ml.src.evaluation.metrics import compute_classification_metrics, select_optimal_threshold
from ml.src.models.baseline import FrameEfficientNetBaseline
from ml.src.utils.seed import set_seed


def _resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cuda_amp_enabled(cfg: AppMLConfig, device: torch.device) -> bool:
    return bool(cfg.training.amp and device.type == "cuda")


def _evaluate_baseline(
    model: FrameEfficientNetBaseline,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int]:
    model.eval()
    probs_all: List[float] = []
    labels_all: List[int] = []
    no_face_count = 0

    with torch.no_grad():
        for app, _res, labels, face_ok, _paths in loader:
            mask = face_ok.bool()
            no_face_count += int((~mask).sum().item())
            if not mask.any():
                continue
            app_valid = app[mask].to(device)
            labels_valid = labels[mask]
            with torch.amp.autocast("cuda", enabled=use_amp):
                video_probs, _frame_logits = model(app_valid)
            probs_all.extend(video_probs.float().detach().cpu().numpy().tolist())
            labels_all.extend(labels_valid.long().numpy().tolist())

    return np.array(labels_all, dtype=np.int32), np.array(probs_all, dtype=np.float64), no_face_count


def run_baseline_training(
    cfg: AppMLConfig,
    rows: List[ManifestRow],
    output_json: Path,
    checkpoint_path: Path,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    validate_manifest_no_leakage(rows)
    used_seed = cfg.training.seed if seed is None else seed
    set_seed(used_seed, deterministic=cfg.training.deterministic)

    train_rows = [r for r in rows if r.split == "train"]
    val_rows = [r for r in rows if r.split == "val"]
    test_rows = [r for r in rows if r.split == "test"]
    if not train_rows or not val_rows or not test_rows:
        raise ValueError("Manifest must contain non-empty train, val, and test splits.")

    train_loader, val_loader, test_loader = build_dataloaders(
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        batch_size=cfg.training.batch_size,
        num_frames=cfg.preprocessing.num_frames,
        image_size=cfg.preprocessing.image_size,
        face_margin=cfg.preprocessing.face_margin,
        min_detected_frames=cfg.preprocessing.min_detected_frames,
        num_workers=cfg.training.num_workers,
        balance_train_sampler=cfg.training.balance_train_sampler,
        seed=used_seed,
        cache_dir=cfg.preprocessing.cache_dir,
    )

    device = _resolve_device()
    use_amp = _cuda_amp_enabled(cfg, device)
    print(
        f"[baseline][seed={used_seed}] Training on device={device} (amp={use_amp}, "
        f"train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)})",
        flush=True,
    )
    model = FrameEfficientNetBaseline(pretrained=cfg.model.baseline_pretrained).to(device)
    pos_weight = compute_pos_weight(train_rows) if cfg.training.use_class_weights else 1.0
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_auc = -1.0
    patience = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.training.epochs):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        for app, _res, labels, face_ok, _paths in train_loader:
            mask = face_ok.bool()
            if not mask.any():
                continue
            app_v = app[mask].to(device)
            y_v = labels[mask].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                video_probs, _ = model(app_v)
                p = torch.clamp(video_probs.float(), 1e-6, 1.0 - 1e-6)
                y_f = y_v.float()
                weights = torch.where(y_f > 0.5, torch.full_like(y_f, pos_weight), torch.ones_like(y_f))
                loss = -(weights * (y_f * torch.log(p) + (1.0 - y_f) * torch.log(1.0 - p))).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * y_v.size(0)
            seen += int(y_v.size(0))

        avg_loss = running_loss / max(seen, 1)
        y_val, p_val, _ = _evaluate_baseline(model, val_loader, device, use_amp=use_amp)
        val_metrics = compute_classification_metrics(y_val, p_val, threshold=0.5)
        dt = time.perf_counter() - t_ep
        print(
            f"[baseline][seed={used_seed}] Epoch {epoch + 1}/{cfg.training.epochs} | "
            f"loss={avg_loss:.4f} | val_auc={val_metrics.roc_auc:.4f} | val_f1={val_metrics.f1:.4f} | {dt:.1f}s",
            flush=True,
        )
        score = val_metrics.roc_auc if val_metrics.roc_auc > 0.0 else val_metrics.f1
        if score > best_val_auc:
            best_val_auc = score
            patience = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": cfg.model.baseline_backbone,
                    "seed": used_seed,
                },
                checkpoint_path,
            )
        else:
            patience += 1
        if patience >= cfg.training.early_stopping_patience:
            print(f"[baseline][seed={used_seed}] Early stopping at epoch {epoch + 1}", flush=True)
            break

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    y_val, p_val, val_no_face = _evaluate_baseline(model, val_loader, device, use_amp=use_amp)
    val_threshold = select_optimal_threshold(y_val, p_val, criterion="f1")
    val_eval = compute_classification_metrics(y_val, p_val, threshold=val_threshold)

    y_test, p_test, test_no_face = _evaluate_baseline(model, test_loader, device, use_amp=use_amp)
    test_eval = compute_classification_metrics(y_test, p_test, threshold=val_threshold)

    payload: Dict[str, object] = {
        "model": "efficientnet_b0_frame_avg",
        "seed": used_seed,
        "device": str(device),
        "amp": use_amp,
        "threshold_selected_on": "validation",
        "threshold": val_threshold,
        "val_metrics": val_eval.to_dict(),
        "test_metrics": test_eval.to_dict(),
        "val_no_face_count": val_no_face,
        "test_no_face_count": test_no_face,
        "checkpoint_path": str(checkpoint_path),
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 frame-level baseline")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest_path = Path(args.manifest or cfg.paths.manifest_path)
    rows = load_manifest(manifest_path)

    results_dir = Path(cfg.paths.results_dir)
    ckpt_dir = Path(cfg.paths.checkpoints_dir)
    out_json = Path(args.output) if args.output else (results_dir / "baseline.json")
    ckpt_path = ckpt_dir / "baseline_efficientnet_b0.pt"

    report = run_baseline_training(cfg, rows=rows, output_json=out_json, checkpoint_path=ckpt_path, seed=args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
