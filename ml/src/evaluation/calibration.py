from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import roc_curve

from ml.src.config import AppMLConfig, ModelConfig, load_config
from ml.src.data.face_detection import FaceDetector, build_face_detector
from ml.src.data.preprocessing import apply_imagenet_norm, extract_synchronized_clip
from ml.src.evaluation.metrics import (
    compute_classification_metrics,
    compute_ece,
    logits_to_probs,
    select_optimal_threshold,
    summarize_reliability_bins,
)
from ml.src.models.vtt_detector import DualStreamVTT


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on validation logits by minimizing binary NLL."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.float64)
    if len(logits) == 0:
        return 1.0

    def _nll(log_t: np.ndarray) -> float:
        temp = float(np.exp(log_t[0]))
        scaled = np.clip(logits / temp, -50.0, 50.0)
        probs = 1.0 / (1.0 + np.exp(-scaled))
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)))

    res = minimize(_nll, x0=np.array([0.0]), bounds=[(-3.0, 3.0)], method="L-BFGS-B")
    return float(np.exp(res.x[0]))


def plot_reliability_diagram(
    y_true: np.ndarray,
    probs_before: np.ndarray,
    probs_after: np.ndarray,
    out_path: Path,
) -> None:
    bins_b = summarize_reliability_bins(y_true, probs_before, n_bins=10)
    bins_a = summarize_reliability_bins(y_true, probs_after, n_bins=10)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(
        [b["mean_confidence"] for b in bins_b if b["count"] > 0],
        [b["empirical_accuracy"] for b in bins_b if b["count"] > 0],
        marker="o",
        label=f"Before (ECE={compute_ece(y_true, probs_before):.4f})",
    )
    ax.plot(
        [b["mean_confidence"] for b in bins_a if b["count"] > 0],
        [b["empirical_accuracy"] for b in bins_a if b["count"] > 0],
        marker="s",
        label=f"After T-scaling (ECE={compute_ece(y_true, probs_after):.4f})",
    )
    ax.set_xlabel("Predicted Probability (Fake)")
    ax.set_ylabel("Empirical Fake Fraction")
    ax.set_title("Reliability Diagram (Test Split)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_and_confusion(
    y_true: np.ndarray,
    probs: np.ndarray,
    cm: list[list[int]],
    roc_path: Path,
    cm_path: Path,
) -> None:
    roc_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    if len(np.unique(y_true)) >= 2:
        fpr, tpr, _ = roc_curve(y_true, probs)
        ax.plot(fpr, tpr, label="Model ROC")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Test Split)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    arr = np.array(cm, dtype=np.int32)
    ax.imshow(arr, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Real", "Pred Fake"])
    ax.set_yticklabels(["True Real", "True Fake"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black")
    ax.set_title("Confusion Matrix (Test Split)")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)


def compute_clip_saliency(
    model: torch.nn.Module,
    appearance_tensor: torch.Tensor,
    residual_tensor: torch.Tensor,
) -> Tuple[np.ndarray, float]:
    """
    Compute gradient-based spatial saliency map [T, H, W] normalized to [0, 1]
    wrt input clip pixels without mutating model parameter gradients.
    """
    was_training = model.training
    model.eval()
    try:
        app = appearance_tensor.detach().clone().requires_grad_(True)
        res = residual_tensor.detach().clone().requires_grad_(True)
        out = model(app, res)
        logits = out[0] if isinstance(out, tuple) else out
        grads = torch.autograd.grad(logits.sum(), [app, res], allow_unused=True)

        stream_maps: List[np.ndarray] = []
        for grad in grads:
            if grad is not None:
                sal = grad.detach().abs().amax(dim=2).squeeze(0).cpu().numpy()
                sal_max = float(sal.max())
                stream_maps.append(sal / sal_max if sal_max > 1e-8 else sal)

        if not stream_maps:
            _, num_frames, _, height, width = appearance_tensor.shape
            return np.zeros((num_frames, height, width), dtype=np.float32), float(logits.detach().reshape(-1)[0].item())

        combined = np.mean(stream_maps, axis=0)
        c_min, c_max = float(combined.min()), float(combined.max())
        if c_max - c_min > 1e-8:
            normalized = ((combined - c_min) / (c_max - c_min)).astype(np.float32)
        else:
            normalized = np.zeros_like(combined, dtype=np.float32)
        return normalized, float(logits.detach().reshape(-1)[0].item())
    finally:
        model.train(was_training)


def _select_saliency_candidates(
    video_paths: Sequence[str | Path],
    labels: Sequence[int],
    probs: Sequence[float],
    threshold: float,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    correct: List[Dict[str, object]] = []
    wrong: List[Dict[str, object]] = []
    for idx, (path, label, prob) in enumerate(zip(video_paths, labels, probs)):
        true_lbl = int(label)
        p_val = float(prob)
        pred_lbl = 1 if p_val >= threshold else 0
        entry: Dict[str, object] = {
            "index": idx,
            "video_path": str(path),
            "true_label": true_lbl,
            "pred_label": pred_lbl,
            "prob": p_val,
            "error": abs(p_val - float(true_lbl)),
        }
        if pred_lbl == true_lbl:
            correct.append(entry)
        else:
            wrong.append(entry)

    correct.sort(key=lambda item: (float(item["error"]), int(item["index"])))
    wrong.sort(key=lambda item: (-float(item["error"]), int(item["index"])))
    return correct, wrong


def _plot_saliency_row(
    axes: Sequence[plt.Axes],
    frame_rgb: np.ndarray,
    saliency_hw: np.ndarray,
    row_title: str,
) -> None:
    ax_rgb, ax_heat, ax_overlay = axes[0], axes[1], axes[2]
    rgb_clipped = np.clip(frame_rgb, 0.0, 1.0)
    sal_clipped = np.clip(saliency_hw, 0.0, 1.0)

    ax_rgb.imshow(rgb_clipped)
    ax_rgb.set_title("Face Crop", fontsize=9)
    ax_rgb.axis("off")

    ax_heat.imshow(sal_clipped, cmap="jet", vmin=0.0, vmax=1.0)
    ax_heat.set_title(row_title, fontsize=9)
    ax_heat.axis("off")

    ax_overlay.imshow(rgb_clipped)
    ax_overlay.imshow(sal_clipped, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    ax_overlay.set_title("Saliency Overlay", fontsize=9)
    ax_overlay.axis("off")


def _label_name(label: int) -> str:
    return "Fake" if label == 1 else "Real"


def save_saliency_examples(
    model: torch.nn.Module,
    video_paths: Sequence[str | Path],
    labels: Sequence[int],
    probs: Sequence[float],
    out_dir: Path,
    threshold: float = 0.5,
    num_frames: int = 16,
    image_size: int = 224,
    face_margin: float = 0.15,
    min_detected_frames: int = 1,
    detector: Optional[FaceDetector] = None,
    max_correct: int = 3,
    max_wrong: int = 3,
    device: Optional[torch.device] = None,
    face_detector: str = "haar",
    min_face_size: int = 40,
    yunet_model_path: Optional[str | Path] = None,
    face_score_threshold: float = 0.6,
) -> Dict[str, object]:
    """
    Generate gradient-based spatial saliency heatmaps for up to `max_correct` correct
    and `max_wrong` wrong test examples and save individual PNGs + summary grid.
    """
    if not (len(video_paths) == len(labels) == len(probs)):
        raise ValueError("video_paths, labels, and probs must have the same length.")

    out_dir.mkdir(parents=True, exist_ok=True)
    if len(video_paths) == 0:
        return {"correct": [], "wrong": [], "grid_path": None, "examples": []}

    det = detector or build_face_detector(
        face_detector,
        min_face_size=min_face_size,
        yunet_model_path=yunet_model_path,
        score_threshold=face_score_threshold,
    )
    if device is None:
        first_param = next(model.parameters(), None)
        model_device = first_param.device if first_param is not None else torch.device("cpu")
    else:
        model_device = device

    correct_cands, wrong_cands = _select_saliency_candidates(video_paths, labels, probs, threshold)

    rendered_panels: List[Tuple[np.ndarray, np.ndarray, str]] = []
    correct_records: List[Dict[str, object]] = []
    wrong_records: List[Dict[str, object]] = []

    for bucket_name, candidates, limit, target_list in (
        ("correct", correct_cands, max_correct, correct_records),
        ("wrong", wrong_cands, max_wrong, wrong_records),
    ):
        for cand in candidates:
            if len(target_list) >= limit:
                break
            vpath = Path(str(cand["video_path"]))
            try:
                clip = extract_synchronized_clip(
                    video_path=vpath,
                    num_frames=num_frames,
                    image_size=image_size,
                    face_margin=face_margin,
                    min_detected_frames=min_detected_frames,
                    detector=det,
                )
            except Exception:
                continue
            if not clip.face_detected or clip.appearance is None or clip.residual is None:
                continue

            app_t = (
                torch.from_numpy(apply_imagenet_norm(clip.appearance))
                .permute(0, 3, 1, 2)
                .unsqueeze(0)
                .to(model_device)
            )
            res_t = (
                torch.from_numpy(clip.residual)
                .permute(0, 3, 1, 2)
                .unsqueeze(0)
                .to(model_device)
            )
            saliency, raw_logit = compute_clip_saliency(model, app_t, res_t)

            frame_scores = saliency.mean(axis=(1, 2))
            t_idx = int(np.argmax(frame_scores))
            frame_rgb = clip.appearance[t_idx]
            sal_hw = saliency[t_idx]

            rank = len(target_list) + 1
            status_tag = "CORRECT" if bucket_name == "correct" else "WRONG"
            title = (
                f"{status_tag} #{rank} | True: {_label_name(int(cand['true_label']))} | "
                f"Pred: {_label_name(int(cand['pred_label']))} ({float(cand['prob']):.2f}) | t={t_idx}"
            )
            img_path = out_dir / f"{bucket_name}_{rank}_{vpath.stem}.png"

            fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
            _plot_saliency_row(axes, frame_rgb, sal_hw, title)
            fig.tight_layout()
            fig.savefig(img_path, dpi=150)
            plt.close(fig)

            rendered_panels.append((frame_rgb, sal_hw, title))
            target_list.append(
                {
                    "status": bucket_name,
                    "video_path": str(vpath),
                    "true_label": int(cand["true_label"]),
                    "pred_label": int(cand["pred_label"]),
                    "prob": round(float(cand["prob"]), 4),
                    "raw_logit": round(raw_logit, 4),
                    "frame_index": t_idx,
                    "image_path": str(img_path),
                }
            )

    grid_path: Optional[Path] = None
    if rendered_panels:
        grid_path = out_dir / "saliency_examples.png"
        n_rows = len(rendered_panels)
        fig, axes_grid = plt.subplots(n_rows, 3, figsize=(10.5, 3.3 * n_rows), squeeze=False)
        for row_idx, (frame_rgb, sal_hw, title) in enumerate(rendered_panels):
            _plot_saliency_row(axes_grid[row_idx], frame_rgb, sal_hw, title)
        fig.suptitle("Gradient-Based Spatial Saliency (Test Examples)", fontsize=11)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
        fig.savefig(grid_path, dpi=150)
        plt.close(fig)

    return {
        "correct": correct_records,
        "wrong": wrong_records,
        "grid_path": str(grid_path) if grid_path else None,
        "examples": correct_records + wrong_records,
    }


def _load_vtt_from_checkpoint(
    checkpoint_path: Path,
    cfg: AppMLConfig,
    device: torch.device,
) -> Optional[Tuple[DualStreamVTT, int, int]]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "model_config" not in ckpt:
        return None
    raw_mcfg = ckpt["model_config"] or cfg.model.__dict__
    mcfg = ModelConfig(**{k: v for k, v in raw_mcfg.items() if k in ModelConfig.__dataclass_fields__})
    num_frames = int(ckpt.get("num_frames", cfg.preprocessing.num_frames))
    image_size = int(ckpt.get("image_size", cfg.preprocessing.image_size))
    model = DualStreamVTT(mcfg, image_size=image_size, num_frames=num_frames).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, num_frames, image_size


def run_calibration_from_report(
    run_json_path: Path,
    results_dir: Path,
    config_path: Optional[Path] = None,
    checkpoint_path: Optional[Path] = None,
) -> Tuple[Dict[str, object], float]:
    data = json.loads(run_json_path.read_text(encoding="utf-8"))
    val_out = data.get("validation_outputs", {})
    test_out = data.get("test_outputs", {})

    val_logits = np.array(val_out.get("logits", []), dtype=np.float64)
    val_labels = np.array(val_out.get("labels", []), dtype=np.int32)
    test_logits = np.array(test_out.get("logits", []), dtype=np.float64)
    test_labels = np.array(test_out.get("labels", []), dtype=np.int32)
    unscaled_threshold = float(data.get("threshold", 0.5))

    temperature = fit_temperature_scaling(val_logits, val_labels)
    val_probs_scaled = logits_to_probs(val_logits / temperature)
    scaled_threshold = (
        select_optimal_threshold(val_labels, val_probs_scaled, criterion="f1")
        if val_logits.size > 0 and val_labels.size > 0
        else unscaled_threshold
    )

    probs_before = logits_to_probs(test_logits)
    probs_after = logits_to_probs(test_logits / temperature)

    ece_before = compute_ece(test_labels, probs_before)
    ece_after = compute_ece(test_labels, probs_after)
    metrics_before = compute_classification_metrics(test_labels, probs_before, threshold=unscaled_threshold)
    metrics_after = compute_classification_metrics(test_labels, probs_after, threshold=scaled_threshold)

    results_dir.mkdir(parents=True, exist_ok=True)
    rel_plot = results_dir / "reliability_diagram.png"
    roc_plot = results_dir / "roc_curve.png"
    cm_plot = results_dir / "confusion_matrix.png"

    plot_reliability_diagram(test_labels, probs_before, probs_after, rel_plot)
    plot_roc_and_confusion(test_labels, probs_after, metrics_after.confusion_matrix, roc_plot, cm_plot)

    plots: Dict[str, object] = {
        "reliability_diagram": str(rel_plot),
        "roc_curve": str(roc_plot),
        "confusion_matrix": str(cm_plot),
    }

    saliency_report: Optional[Dict[str, object]] = None
    ckpt_candidate = checkpoint_path or (Path(data["checkpoint_path"]) if data.get("checkpoint_path") else None)
    test_paths = test_out.get("paths", [])
    if ckpt_candidate is not None and ckpt_candidate.exists() and len(test_paths) == len(test_labels) and len(test_paths) > 0:
        cfg_file = config_path or Path("configs/default.yaml")
        cfg = load_config(cfg_file) if cfg_file.exists() else AppMLConfig()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loaded = _load_vtt_from_checkpoint(ckpt_candidate, cfg, device)
        if loaded is not None:
            model, num_frames, image_size = loaded
            saliency_report = save_saliency_examples(
                model=model,
                video_paths=test_paths,
                labels=test_labels.tolist(),
                probs=probs_after.tolist(),
                out_dir=results_dir / "saliency",
                threshold=scaled_threshold,
                num_frames=num_frames,
                image_size=image_size,
                face_margin=cfg.preprocessing.face_margin,
                min_detected_frames=cfg.preprocessing.min_detected_frames,
                device=device,
                face_detector=cfg.preprocessing.face_detector,
                min_face_size=cfg.preprocessing.min_face_size,
                yunet_model_path=cfg.preprocessing.yunet_model_path,
                face_score_threshold=cfg.preprocessing.face_score_threshold,
            )
            if saliency_report.get("grid_path"):
                plots["saliency_examples"] = saliency_report["grid_path"]

    payload: Dict[str, object] = {
        "source_run_json": str(run_json_path),
        "fitted_on": "validation_only",
        "temperature": round(temperature, 6),
        "test_ece_before": round(ece_before, 6),
        "test_ece_after": round(ece_after, 6),
        "threshold_unscaled": unscaled_threshold,
        "threshold": scaled_threshold,
        "test_metrics_before_scaling": metrics_before.to_dict(),
        "test_metrics_after_scaling": metrics_after.to_dict(),
        "plots": plots,
    }
    if saliency_report is not None:
        payload["saliency"] = saliency_report

    (results_dir / "calibration.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, temperature


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit validation temperature scaling, plot calibration, and save saliency maps")
    parser.add_argument("--run-json", type=str, required=True, help="JSON output from train_vtt.py")
    parser.add_argument("--results-dir", type=str, default="ml/results")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    payload, _temp = run_calibration_from_report(
        Path(args.run_json),
        Path(args.results_dir),
        config_path=Path(args.config) if args.config else None,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
