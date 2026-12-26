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


def _resolve_amp(cfg: AppMLConfig, device: torch.device) -> Tuple[bool, str, torch.dtype, bool]:
    """Return (use_cuda_scaler, autocast_device_type, autocast_dtype, autocast_enabled)."""
    if _cuda_amp_enabled(cfg, device):
        return True, "cuda", torch.float16, True
    if cfg.training.amp and device.type == "mps" and cfg.training.mps_autocast_dtype:
        dt = torch.bfloat16 if cfg.training.mps_autocast_dtype == "bfloat16" else torch.float16
        return False, "mps", dt, True
    return False, "cuda", torch.float32, False


def _mps_mem_suffix(device: torch.device) -> str:
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "driver_allocated_memory"):
        drv_mb = torch.mps.driver_allocated_memory() / (1024**2)
        return f" | mps_drv={drv_mb:.0f}MB"
    return ""


def _clear_mps_cache(device: torch.device) -> None:
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _evaluate_baseline(
    model: FrameEfficientNetBaseline,
    loader: DataLoader,
    device: torch.device,
    autocast_device: str = "cuda",
    autocast_dtype: torch.dtype = torch.float32,
    autocast_enabled: bool = False,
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
            with torch.amp.autocast(autocast_device, dtype=autocast_dtype, enabled=autocast_enabled):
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
    datasets_filter: Optional[set[str]] = None,
) -> Dict[str, object]:
    validate_manifest_no_leakage(rows)
    used_seed = cfg.training.seed if seed is None else seed
    set_seed(used_seed, deterministic=cfg.training.deterministic)

    filtered = [r for r in rows if (datasets_filter is None or r.dataset in datasets_filter)]
    train_rows = [r for r in filtered if r.split == "train"]
    val_rows = [r for r in filtered if r.split == "val"]
    test_rows = [r for r in filtered if r.split == "test"]
    if not train_rows or not val_rows or not test_rows:
        raise ValueError("Filtered manifest must contain non-empty train, val, and test splits.")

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
        face_detector=cfg.preprocessing.face_detector,
        min_face_size=cfg.preprocessing.min_face_size,
        yunet_model_path=cfg.preprocessing.yunet_model_path,
        face_score_threshold=cfg.preprocessing.face_score_threshold,
        strong_webcam_aug=cfg.preprocessing.strong_webcam_aug,
    )

    device = _resolve_device()
    use_cuda_amp, ac_dev, ac_dtype, ac_enabled = _resolve_amp(cfg, device)
    accum_steps = max(1, int(cfg.training.gradient_accumulation_steps))
    log_every = int(cfg.training.log_every_steps)
    label_smoothing = float(cfg.training.label_smoothing)
    amp_label = f"{ac_dev}:{cfg.training.mps_autocast_dtype}" if (ac_enabled and ac_dev == "mps") else str(use_cuda_amp)
    print(
        f"[baseline][seed={used_seed}] Training on device={device} (amp={amp_label}, "
        f"bs={cfg.training.batch_size}, accum={accum_steps}, eff_bs={cfg.training.batch_size * accum_steps}, "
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
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)

    best_val_auc = -1.0
    patience = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    total_steps = len(train_loader)

    for epoch in range(cfg.training.epochs):
        t_ep = time.perf_counter()
        model.train()
        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        seen = 0
        accum_count = 0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, (app, _res, labels, face_ok, _paths) in enumerate(train_loader, start=1):
            mask = face_ok.bool()
            if not mask.any():
                continue
            app_v = app[mask].to(device)
            y_v = labels[mask].to(device)
            with torch.amp.autocast(ac_dev, dtype=ac_dtype, enabled=ac_enabled):
                video_probs, _ = model(app_v)
                p = torch.clamp(video_probs.float(), 1e-6, 1.0 - 1e-6)
                y_f = y_v.float()
                weights = torch.where(y_f > 0.5, torch.full_like(y_f, pos_weight), torch.ones_like(y_f))
                y_target = y_f * (1.0 - label_smoothing) + 0.5 * label_smoothing if label_smoothing > 0.0 else y_f
                loss = -(weights * (y_target * torch.log(p) + (1.0 - y_target) * torch.log(1.0 - p))).mean()
            scaler.scale(loss / accum_steps).backward()
            running_loss_t = running_loss_t + loss.detach().float() * y_v.size(0)
            seen += int(y_v.size(0))
            accum_count += 1
            if accum_count == accum_steps:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
            if log_every > 0 and step_idx % log_every == 0:
                avg_so_far = float(running_loss_t.item()) / max(seen, 1)
                print(
                    f"[baseline][seed={used_seed}] Epoch {epoch + 1}/{cfg.training.epochs} "
                    f"step {step_idx}/{total_steps} | loss={avg_so_far:.4f} | "
                    f"{time.perf_counter() - t_ep:.1f}s{_mps_mem_suffix(device)}",
                    flush=True,
                )

        if accum_count > 0:
            if use_cuda_amp:
                scaler.unscale_(optimizer)
            scale_fix = accum_steps / accum_count
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(scale_fix)
            if use_cuda_amp:
                optimizer.step()
                scaler.update()
            else:
                scaler.step(optimizer)
                scaler.update()
            optimizer.zero_grad(set_to_none=True)

        avg_loss = float(running_loss_t.item()) / max(seen, 1)
        _clear_mps_cache(device)
        y_val, p_val, _ = _evaluate_baseline(
            model,
            val_loader,
            device,
            autocast_device=ac_dev,
            autocast_dtype=ac_dtype,
            autocast_enabled=ac_enabled,
        )
        _clear_mps_cache(device)
        val_metrics = compute_classification_metrics(y_val, p_val, threshold=0.5)
        dt = time.perf_counter() - t_ep
        print(
            f"[baseline][seed={used_seed}] Epoch {epoch + 1}/{cfg.training.epochs} | "
            f"loss={avg_loss:.4f} | val_auc={val_metrics.roc_auc:.4f} | val_f1={val_metrics.f1:.4f} | "
            f"{dt:.1f}s{_mps_mem_suffix(device)}",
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

    y_val, p_val, val_no_face = _evaluate_baseline(
        model,
        val_loader,
        device,
        autocast_device=ac_dev,
        autocast_dtype=ac_dtype,
        autocast_enabled=ac_enabled,
    )
    val_threshold = select_optimal_threshold(y_val, p_val, criterion="f1")
    val_eval = compute_classification_metrics(y_val, p_val, threshold=val_threshold)

    y_test, p_test, test_no_face = _evaluate_baseline(
        model,
        test_loader,
        device,
        autocast_device=ac_dev,
        autocast_dtype=ac_dtype,
        autocast_enabled=ac_enabled,
    )
    test_eval = compute_classification_metrics(y_test, p_test, threshold=val_threshold)

    payload: Dict[str, object] = {
        "model": "efficientnet_b0_frame_avg",
        "seed": used_seed,
        "device": str(device),
        "amp": ac_enabled,
        "batch_size": cfg.training.batch_size,
        "gradient_accumulation_steps": accum_steps,
        "label_smoothing": label_smoothing,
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
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Optional comma-separated dataset filter (e.g. faceforensics) to exclude external test sets.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest_path = Path(args.manifest or cfg.paths.manifest_path)
    rows = load_manifest(manifest_path)
    datasets_filter = {d.strip() for d in args.datasets.split(",") if d.strip()} if args.datasets else None

    results_dir = Path(cfg.paths.results_dir)
    ckpt_dir = Path(cfg.paths.checkpoints_dir)
    out_json = Path(args.output) if args.output else (results_dir / "baseline.json")
    ckpt_path = ckpt_dir / "baseline_efficientnet_b0.pt"

    report = run_baseline_training(
        cfg,
        rows=rows,
        output_json=out_json,
        checkpoint_path=ckpt_path,
        seed=args.seed,
        datasets_filter=datasets_filter,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
