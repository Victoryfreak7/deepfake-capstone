#!/usr/bin/env python3
"""
Turnkey Kaggle scale-up runner for multi-part DFDC, FaceForensics++, and Celeb-DF v2.

Auto-discovers attached datasets under --input-root, writes a leakage-free config using
YuNet + label_smoothing=0.05 + strong_webcam_aug=true + balance_train_sampler=true,
runs training, optional FF++ -> Celeb-DF v2 cross-dataset evaluation, robustness, calibration,
ONNX exports, model card generation, and bundles outputs into a downloadable tar.gz archive.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
DEFAULT_YUNET_REL = Path("artifacts/models/face_detection_yunet_2023mar.onnx")


def discover_kaggle_datasets(input_root: Path) -> Dict[str, Any]:
    """Auto-discover DFDC metadata folders, FaceForensics++ splits, and Celeb-DF v2 list."""
    dfdc_roots: List[str] = []
    ffpp_root: Optional[str] = None
    ffpp_splits_dir: Optional[str] = None
    celebdf_root: Optional[str] = None
    celebdf_test_list: Optional[str] = None

    if input_root.exists():
        for meta in sorted(input_root.rglob("metadata.json")):
            parent = meta.parent
            # Ensure directory actually contains video files (avoid unrelated JSON metadata files)
            has_video = any(p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm"} for p in parent.iterdir() if p.is_file())
            if has_video:
                dfdc_roots.append(str(parent))

        for train_json in sorted(input_root.rglob("train.json")):
            sdir = train_json.parent
            if (sdir / "val.json").exists() and (sdir / "test.json").exists():
                ffpp_splits_dir = str(sdir)
                candidate_root = sdir.parent
                if candidate_root.exists():
                    ffpp_root = str(candidate_root)
                break

        for test_list in sorted(input_root.rglob("List_of_testing_videos.txt")):
            celebdf_test_list = str(test_list)
            celebdf_root = str(test_list.parent)
            break

    return {
        "dfdc_roots": dfdc_roots,
        "ffpp_root": ffpp_root,
        "ffpp_splits_dir": ffpp_splits_dir,
        "celebdf_root": celebdf_root,
        "celebdf_test_list": celebdf_test_list,
    }


def build_scaleup_config(
    discovered: Dict[str, Any],
    results_dir: str = "ml/results_scaleup",
    cache_dir: str = "ml/data/clip_cache_scaleup_yunet",
    manifest_path: str = "ml/data/manifest_scaleup.csv",
    appearance_backbone: str = "efficientnet_b0",
    epochs: int = 20,
    batch_size: int = 8,
    label_smoothing: float = 0.05,
    strong_webcam_aug: bool = True,
    balance_train_sampler: bool = True,
    num_workers: int = 2,
) -> Dict[str, Any]:
    dfdc_roots = list(discovered.get("dfdc_roots") or [])
    return {
        "paths": {
            "dfdc_root": dfdc_roots[0] if len(dfdc_roots) == 1 else None,
            "dfdc_roots": dfdc_roots if len(dfdc_roots) > 1 else None,
            "dfdc_metadata": None,
            "dfdc_identity_csv": None,
            "ffpp_root": discovered.get("ffpp_root"),
            "ffpp_splits_dir": discovered.get("ffpp_splits_dir"),
            "celebdf_root": discovered.get("celebdf_root"),
            "celebdf_test_list": discovered.get("celebdf_test_list"),
            "manifest_path": manifest_path,
            "results_dir": results_dir,
            "checkpoints_dir": f"{results_dir}/checkpoints",
        },
        "splits": {
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "seed": 42,
        },
        "preprocessing": {
            "num_frames": 16,
            "clip_stride": 8,
            "image_size": 224,
            "face_margin": 0.15,
            "min_face_size": 40,
            "min_detected_frames": 1,
            "face_detector": "yunet",
            "yunet_model_path": str(DEFAULT_YUNET_REL),
            "face_score_threshold": 0.6,
            "strong_webcam_aug": strong_webcam_aug,
            "cache_dir": cache_dir,
        },
        "model": {
            "mode": "fused",
            "appearance_backbone": appearance_backbone,
            "pretrained_appearance": True,
            "embed_dim": 192,
            "patch_size": 16,
            "spatial_depth": 4,
            "temporal_depth": 2,
            "num_heads": 3,
            "mlp_ratio": 4.0,
            "dropout": 0.1,
            "aux_loss_weight": 0.3,
            "baseline_backbone": "efficientnet_b0",
            "baseline_pretrained": True,
        },
        "training": {
            "seed": 42,
            "ablation_seeds": [42, 123, 999],
            "epochs": epochs,
            "batch_size": batch_size,
            "gradient_accumulation_steps": 1,
            "learning_rate": 0.0002,
            "weight_decay": 0.0001,
            "early_stopping_patience": 5,
            "use_class_weights": True,
            "balance_train_sampler": balance_train_sampler,
            "label_smoothing": label_smoothing,
            "num_workers": num_workers,
            "amp": True,
            "mps_autocast_dtype": None,
            "log_every_steps": 0,
            "deterministic": False,
        },
        "inference": {
            "clip_aggregation": "top_k_mean",
            "top_k_fraction": 0.25,
            "default_threshold": 0.5,
            "uncertain_low": 0.35,
            "uncertain_high": 0.65,
            "onnx_parity_atol": 0.0001,
            "onnx_opset": 17,
        },
        "robustness": {
            "crf_levels": [23, 32, 40],
            "heights": [720, 480, 240],
            "noise_sigma": 10.0,
            "crop_fraction": 0.08,
            "rotation_degrees": 5.0,
            "frame_drop_rate": 0.25,
        },
    }


def _ensure_yunet(repo_root: Path) -> Path:
    yunet_path = repo_root / DEFAULT_YUNET_REL
    if not yunet_path.exists():
        yunet_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading YuNet weights to {yunet_path} ...", flush=True)
        urllib.request.urlretrieve(YUNET_URL, yunet_path)
    return yunet_path


def _run(cmd: List[str], cwd: Path) -> None:
    print(f"\n=== RUN: {' '.join(cmd)} ===", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-discover Kaggle datasets and run hardened scale-up training.")
    parser.add_argument("--input-root", type=str, default="/kaggle/input")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--config-out", type=str, default="configs/scaleup_auto_kaggle.yaml")
    parser.add_argument("--results-dir", type=str, default="ml/results_scaleup")
    parser.add_argument("--archive-out", type=str, default="/kaggle/working/capstone_scaleup_outputs.tar.gz")
    parser.add_argument("--appearance-backbone", type=str, default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--run-ablations", action="store_true", help="Run full 3-seed ablations instead of seed=42 screen.")
    parser.add_argument("--dry-run", action="store_true", help="Discover datasets and write YAML config without training.")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    input_root = Path(args.input_root)
    discovered = discover_kaggle_datasets(input_root)
    print("Discovered datasets:", json.dumps(discovered, indent=2), flush=True)

    has_any = bool(discovered["dfdc_roots"] or discovered["ffpp_root"] or discovered["celebdf_root"])
    if not has_any:
        raise SystemExit(
            f"No datasets found under '{input_root}'. Attach DFDC part(s), FaceForensics++, "
            "or Celeb-DF v2 via Kaggle 'Add Input' first."
        )

    cfg_dict = build_scaleup_config(
        discovered,
        results_dir=args.results_dir,
        appearance_backbone=args.appearance_backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    cfg_path = repo_root / args.config_out
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")
    print(f"Wrote config to {cfg_path}", flush=True)

    if args.dry_run:
        return

    _ensure_yunet(repo_root)
    py = sys.executable
    cfg_rel = str(args.config_out)
    results_rel = args.results_dir
    ckpt_dir = f"{results_rel}/checkpoints"

    _run([py, "-u", "-m", "ml.src.data.make_splits", "--config", cfg_rel], cwd=repo_root)
    _run([py, "-u", "-m", "ml.src.training.train_baseline", "--config", cfg_rel], cwd=repo_root)

    if args.run_ablations:
        _run([py, "-u", "-m", "ml.src.training.run_ablations", "--config", cfg_rel], cwd=repo_root)
    else:
        _run([py, "-u", "-m", "ml.src.training.train_vtt", "--config", cfg_rel, "--mode", "appearance_only", "--seed", "42"], cwd=repo_root)
        _run([py, "-u", "-m", "ml.src.training.train_vtt", "--config", cfg_rel, "--mode", "fused", "--seed", "42"], cwd=repo_root)

    if discovered["ffpp_root"] and discovered["celebdf_root"]:
        _run([py, "-u", "-m", "ml.src.evaluation.cross_dataset", "--config", cfg_rel], cwd=repo_root)

    fused_json = repo_root / results_rel / "vtt_fused_seed42.json"
    fused_ckpt = repo_root / ckpt_dir / "vtt_fused_seed42.pt"
    if fused_json.exists() and fused_ckpt.exists():
        thr = str(json.loads(fused_json.read_text(encoding="utf-8"))["threshold"])
        _run([py, "-u", "-m", "ml.src.evaluation.eval_robustness", "--config", cfg_rel, "--checkpoint", f"{ckpt_dir}/vtt_fused_seed42.pt", "--threshold", thr], cwd=repo_root)
        _run([py, "-u", "-m", "ml.src.evaluation.calibration", "--run-json", f"{results_rel}/vtt_fused_seed42.json", "--results-dir", results_rel, "--config", cfg_rel, "--checkpoint", f"{ckpt_dir}/vtt_fused_seed42.pt"], cwd=repo_root)
        _run([py, "-u", "-m", "ml.src.inference.export_onnx", "--config", cfg_rel, "--checkpoint", f"{ckpt_dir}/vtt_fused_seed42.pt", "--fp32-out", "artifacts/vtt_scaleup.onnx", "--int8-out", "artifacts/vtt_scaleup.int8.onnx", "--benchmark-out", f"{results_rel}/onnx_benchmark.json", "--runs", "50"], cwd=repo_root)

    baseline_ckpt = repo_root / ckpt_dir / "baseline_efficientnet_b0.pt"
    if baseline_ckpt.exists():
        _run([py, "-u", "scripts/export_baseline_onnx.py", "--config", cfg_rel, "--checkpoint", f"{ckpt_dir}/baseline_efficientnet_b0.pt", "--fp32-out", "artifacts/baseline_scaleup.onnx", "--int8-out", "artifacts/baseline_scaleup.int8.onnx", "--benchmark-out", f"{results_rel}/baseline_onnx_benchmark.json", "--runs", "50"], cwd=repo_root)

    _run([py, "-u", "-m", "ml.src.evaluation.build_model_card", "--results-dir", results_rel, "--output", f"{results_rel}/MODEL_CARD.md"], cwd=repo_root)

    archive = Path(args.archive_out)
    archive.parent.mkdir(parents=True, exist_ok=True)
    _run(["tar", "-czf", str(archive), results_rel, "artifacts"], cwd=repo_root)
    print(f"\n=== DONE: {archive} ===", flush=True)


if __name__ == "__main__":
    main()
