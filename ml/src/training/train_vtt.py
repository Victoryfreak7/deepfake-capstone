from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.src.config import AppMLConfig, ModelConfig, load_config
from ml.src.data.dataset import build_dataloaders, compute_pos_weight
from ml.src.data.make_splits import ManifestRow, load_manifest, validate_manifest_no_leakage
from ml.src.evaluation.metrics import (
    compute_classification_metrics,
    logits_to_probs,
    select_optimal_threshold,
)
from ml.src.models.vtt_detector import DualStreamVTT
from ml.src.utils.seed import set_seed


def _resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cuda_amp_enabled(cfg: AppMLConfig, device: torch.device) -> bool:
    return bool(cfg.training.amp and device.type == "cuda")


def _build_vtt_optimizer(
    model: DualStreamVTT,
    model_cfg: ModelConfig,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Use 0.1x learning rate for pretrained appearance frame-encoder weights."""
    if model_cfg.pretrained_appearance and model.appearance_stream is not None:
        backbone_params = [p for p in model.appearance_stream.frame_encoder.parameters() if p.requires_grad]
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": lr * 0.1})
        if head_params:
            param_groups.append({"params": head_params, "lr": lr})
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)

    trainable = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)


def _evaluate_vtt(
    model: DualStreamVTT,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], int]:
    model.eval()
    logits_all: List[float] = []
    app_logits_all: List[float] = []
    mot_logits_all: List[float] = []
    labels_all: List[int] = []
    paths_all: List[str] = []
    no_face_count = 0

    with torch.no_grad():
        for app, res, labels, face_ok, paths in loader:
            mask = face_ok.bool()
            no_face_count += int((~mask).sum().item())
            if not mask.any():
                continue
            app_v = app[mask].to(device)
            res_v = res[mask].to(device)
            y_v = labels[mask]

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, app_l, mot_l, _weights = model(app_v, res_v)
            logits_all.extend(logits.float().detach().cpu().numpy().tolist())
            app_logits_all.extend(app_l.float().detach().cpu().numpy().tolist())
            mot_logits_all.extend(mot_l.float().detach().cpu().numpy().tolist())
            labels_all.extend(y_v.long().numpy().tolist())
            for p, ok in zip(paths, mask.tolist()):
                if ok:
                    paths_all.append(p)

    return (
        np.array(labels_all, dtype=np.int32),
        np.array(logits_all, dtype=np.float64),
        np.array(app_logits_all, dtype=np.float64),
        np.array(mot_logits_all, dtype=np.float64),
        paths_all,
        no_face_count,
    )


def run_vtt_training(
    cfg: AppMLConfig,
    rows: List[ManifestRow],
    output_json: Path,
    checkpoint_path: Path,
    mode: Optional[str] = None,
    seed: Optional[int] = None,
    datasets_filter: Optional[set[str]] = None,
) -> Dict[str, object]:
    validate_manifest_no_leakage(rows)
    used_seed = cfg.training.seed if seed is None else seed
    set_seed(used_seed, deterministic=cfg.training.deterministic)

    model_cfg = replace(cfg.model, mode=mode or cfg.model.mode)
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
    )

    device = _resolve_device()
    use_amp = _cuda_amp_enabled(cfg, device)
    print(
        f"[vtt:{model_cfg.mode}][seed={used_seed}] Training on device={device} (amp={use_amp}, "
        f"backbone={model_cfg.appearance_backbone}, pretrained={model_cfg.pretrained_appearance}, "
        f"train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)})",
        flush=True,
    )
    model = DualStreamVTT(
        model_cfg,
        image_size=cfg.preprocessing.image_size,
        num_frames=cfg.preprocessing.num_frames,
    ).to(device)

    pos_weight = compute_pos_weight(train_rows) if cfg.training.use_class_weights else 1.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = _build_vtt_optimizer(
        model=model,
        model_cfg=model_cfg,
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.training.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_score = -1.0
    patience = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.training.epochs):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        for app, res, labels, face_ok, _paths in train_loader:
            mask = face_ok.bool()
            if not mask.any():
                continue
            app_v = app[mask].to(device)
            res_v = res[mask].to(device)
            y_v = labels[mask].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, app_logits, mot_logits, _weights = model(app_v, res_v)
                loss = criterion(logits, y_v)
                if model_cfg.mode == "fused" and model_cfg.aux_loss_weight > 0:
                    aux_loss = criterion(app_logits, y_v) + criterion(mot_logits, y_v)
                    loss = loss + model_cfg.aux_loss_weight * aux_loss
            scaler.scale(loss).backward()
            if use_amp:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * y_v.size(0)
            seen += int(y_v.size(0))
        scheduler.step()

        avg_loss = running_loss / max(seen, 1)
        y_val, val_logits, _, _, _, _ = _evaluate_vtt(model, val_loader, device, use_amp=use_amp)
        val_probs = logits_to_probs(val_logits)
        val_metrics = compute_classification_metrics(y_val, val_probs, threshold=0.5)
        dt = time.perf_counter() - t_ep
        print(
            f"[vtt:{model_cfg.mode}][seed={used_seed}] Epoch {epoch + 1}/{cfg.training.epochs} | "
            f"loss={avg_loss:.4f} | val_auc={val_metrics.roc_auc:.4f} | val_f1={val_metrics.f1:.4f} | {dt:.1f}s",
            flush=True,
        )
        score = val_metrics.roc_auc if val_metrics.roc_auc > 0.0 else val_metrics.f1
        if score > best_val_score:
            best_val_score = score
            patience = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_cfg.__dict__,
                    "image_size": cfg.preprocessing.image_size,
                    "num_frames": cfg.preprocessing.num_frames,
                    "seed": used_seed,
                },
                checkpoint_path,
            )
        else:
            patience += 1
        if patience >= cfg.training.early_stopping_patience:
            print(f"[vtt:{model_cfg.mode}][seed={used_seed}] Early stopping at epoch {epoch + 1}", flush=True)
            break

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    y_val, val_logits, _, _, _, val_no_face = _evaluate_vtt(model, val_loader, device, use_amp=use_amp)
    p_val = logits_to_probs(val_logits)
    threshold = select_optimal_threshold(y_val, p_val, criterion="f1")
    val_eval = compute_classification_metrics(y_val, p_val, threshold=threshold)

    y_test, test_logits, test_app_l, test_mot_l, test_paths, test_no_face = _evaluate_vtt(
        model, test_loader, device, use_amp=use_amp
    )
    p_test = logits_to_probs(test_logits)
    test_eval = compute_classification_metrics(y_test, p_test, threshold=threshold)

    payload: Dict[str, object] = {
        "model": f"vtt_{model_cfg.mode}",
        "mode": model_cfg.mode,
        "seed": used_seed,
        "device": str(device),
        "amp": use_amp,
        "threshold_selected_on": "validation",
        "threshold": threshold,
        "val_metrics": val_eval.to_dict(),
        "test_metrics": test_eval.to_dict(),
        "val_no_face_count": val_no_face,
        "test_no_face_count": test_no_face,
        "checkpoint_path": str(checkpoint_path),
        "validation_outputs": {
            "labels": y_val.tolist(),
            "logits": val_logits.tolist(),
        },
        "test_outputs": {
            "paths": test_paths,
            "labels": y_test.tolist(),
            "logits": test_logits.tolist(),
            "probs": p_test.tolist(),
            "appearance_probs": logits_to_probs(test_app_l).tolist(),
            "motion_probs": logits_to_probs(test_mot_l).tolist(),
        },
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dual-Stream VTT detector")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--mode", type=str, default=None, choices=["appearance_only", "motion_only", "fused"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = load_manifest(Path(args.manifest or cfg.paths.manifest_path))
    mode = args.mode or cfg.model.mode
    seed = cfg.training.seed if args.seed is None else args.seed
    results_dir = Path(cfg.paths.results_dir)
    ckpt_dir = Path(cfg.paths.checkpoints_dir)

    out_json = Path(args.output) if args.output else (results_dir / f"vtt_{mode}_seed{seed}.json")
    ckpt_path = ckpt_dir / f"vtt_{mode}_seed{seed}.pt"

    report = run_vtt_training(
        cfg=cfg,
        rows=rows,
        output_json=out_json,
        checkpoint_path=ckpt_path,
        mode=mode,
        seed=seed,
    )
    print(json.dumps({k: v for k, v in report.items() if k not in {"validation_outputs", "test_outputs"}}, indent=2))


if __name__ == "__main__":
    main()
