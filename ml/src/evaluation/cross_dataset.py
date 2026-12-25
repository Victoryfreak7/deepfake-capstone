from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ml.src.config import AppMLConfig, load_config
from ml.src.data.face_detection import build_face_detector
from ml.src.data.make_splits import (
    ManifestRow,
    build_celebdf_test_rows,
    load_manifest,
)
from ml.src.data.preprocessing import apply_imagenet_norm, extract_synchronized_clip
from ml.src.evaluation.metrics import compute_classification_metrics, logits_to_probs
from ml.src.models.baseline import FrameEfficientNetBaseline
from ml.src.models.vtt_detector import DualStreamVTT
from ml.src.training.train_baseline import run_baseline_training
from ml.src.training.train_vtt import run_vtt_training


def _score_rows_with_vtt(
    model: DualStreamVTT,
    rows: List[ManifestRow],
    cfg: AppMLConfig,
    device: torch.device,
) -> Tuple[List[Dict[str, object]], int]:
    detector = build_face_detector(
        cfg.preprocessing.face_detector,
        cfg.preprocessing.min_face_size,
        yunet_model_path=cfg.preprocessing.yunet_model_path,
        score_threshold=cfg.preprocessing.face_score_threshold,
    )
    model.eval()
    records: List[Dict[str, object]] = []
    no_face = 0

    with torch.no_grad():
        for row in rows:
            clip = extract_synchronized_clip(
                video_path=row.video_path,
                num_frames=cfg.preprocessing.num_frames,
                image_size=cfg.preprocessing.image_size,
                face_margin=cfg.preprocessing.face_margin,
                min_detected_frames=cfg.preprocessing.min_detected_frames,
                detector=detector,
            )
            if not clip.face_detected or clip.appearance is None or clip.residual is None:
                no_face += 1
                continue

            app_t = torch.from_numpy(apply_imagenet_norm(clip.appearance)).permute(0, 3, 1, 2).unsqueeze(0).to(device)
            res_t = torch.from_numpy(clip.residual).permute(0, 3, 1, 2).unsqueeze(0).to(device)
            logits, app_l, mot_l, weights = model(app_t, res_t)

            prob = float(logits_to_probs(np.array([logits.item()]))[0])
            app_p = float(logits_to_probs(np.array([app_l.item()]))[0])
            mot_p = float(logits_to_probs(np.array([mot_l.item()]))[0])
            records.append(
                {
                    "video_path": row.video_path,
                    "label": int(row.label),
                    "prob": prob,
                    "appearance_prob": app_p,
                    "motion_prob": mot_p,
                    "fusion_weights": [float(w) for w in weights[0].detach().cpu().tolist()],
                    "detected_frame_count": clip.detected_frame_count,
                    "total_frame_count": clip.total_frame_count,
                }
            )
    return records, no_face


def _score_rows_with_baseline(
    model: FrameEfficientNetBaseline,
    rows: List[ManifestRow],
    cfg: AppMLConfig,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, int]:
    detector = build_face_detector(
        cfg.preprocessing.face_detector,
        cfg.preprocessing.min_face_size,
        yunet_model_path=cfg.preprocessing.yunet_model_path,
        score_threshold=cfg.preprocessing.face_score_threshold,
    )
    model.eval()
    labels: List[int] = []
    probs: List[float] = []
    no_face = 0

    with torch.no_grad():
        for row in rows:
            clip = extract_synchronized_clip(
                video_path=row.video_path,
                num_frames=cfg.preprocessing.num_frames,
                image_size=cfg.preprocessing.image_size,
                face_margin=cfg.preprocessing.face_margin,
                min_detected_frames=cfg.preprocessing.min_detected_frames,
                detector=detector,
            )
            if not clip.face_detected or clip.appearance is None:
                no_face += 1
                continue
            app_t = torch.from_numpy(apply_imagenet_norm(clip.appearance)).permute(0, 3, 1, 2).unsqueeze(0).to(device)
            p_vid, _ = model(app_t)
            labels.append(int(row.label))
            probs.append(float(p_vid.item()))
    return np.array(labels, dtype=np.int32), np.array(probs, dtype=np.float64), no_face


def extract_worst_errors(
    records: List[Dict[str, object]],
    threshold: float,
    num_frames: int,
    limit: int = 20,
) -> List[Dict[str, object]]:
    errors: List[Dict[str, object]] = []
    for rec in records:
        label = int(rec["label"])
        prob = float(rec["prob"])
        pred = 1 if prob >= threshold else 0
        if pred != label:
            evidence_note: Optional[str] = None
            detected = int(rec.get("detected_frame_count", num_frames))
            if detected < max(1, num_frames // 2):
                evidence_note = f"Partial face detection ({detected}/{num_frames} frames)."
            elif abs(float(rec.get("appearance_prob", prob)) - float(rec.get("motion_prob", prob))) > 0.35:
                evidence_note = (
                    f"Stream disagreement (appearance={rec['appearance_prob']:.3f}, "
                    f"motion={rec['motion_prob']:.3f})."
                )
            errors.append(
                {
                    "video_path": rec["video_path"],
                    "true_label": label,
                    "predicted_label": pred,
                    "prob_fake": round(prob, 4),
                    "confidence_error": round(abs(prob - label), 4),
                    "appearance_prob": round(float(rec.get("appearance_prob", prob)), 4),
                    "motion_prob": round(float(rec.get("motion_prob", prob)), 4),
                    "detected_frame_count": detected,
                    "evidence_note": evidence_note or "No direct preprocessing anomaly observed.",
                }
            )
    errors.sort(key=lambda e: float(e["confidence_error"]), reverse=True)
    return errors[:limit]


def format_cross_dataset_markdown(report: Dict[str, object]) -> str:
    lines = [
        "# Cross-Dataset Evaluation (Train: FaceForensics++ Only -> Test: Celeb-DF v2)",
        "",
        f"Verified Celeb-DF raw->canonical label mapping: `{report['celebdf_label_convention']}`",
        "",
        "| Model | Eval Domain | ROC-AUC | F1 | Recall | Specificity | No-Face Count |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model_key, label in (("baseline", "EfficientNet-B0 Baseline"), ("vtt_fused", "Dual-Stream VTT (Fused)")):
        entry = report[model_key]
        in_m = entry["in_domain"]
        cr_m = entry["cross_domain"]
        drops = entry["drop"]
        lines.append(
            f"| {label} | FaceForensics++ Test (In-Domain) | {in_m['roc_auc']:.4f} | {in_m['f1']:.4f} | "
            f"{in_m['recall']:.4f} | {in_m['specificity']:.4f} | {entry['in_domain_no_face']} |"
        )
        lines.append(
            f"| {label} | Celeb-DF v2 Test (Cross-Domain) | {cr_m['roc_auc']:.4f} | {cr_m['f1']:.4f} | "
            f"{cr_m['recall']:.4f} | {cr_m['specificity']:.4f} | {entry['cross_domain_no_face']} |"
        )
        lines.append(
            f"| {label} | **Drop (Cross - In-Domain)** | **{drops['roc_auc']:+.4f}** | "
            f"**{drops['f1']:+.4f}** | **{drops['recall']:+.4f}** | **{drops['specificity']:+.4f}** | - |"
        )

    lines.extend(["", "## Worst Cross-Dataset Errors (Up to 20)", ""])
    worst = report.get("worst_errors", [])
    if not worst:
        lines.append("No classification errors recorded.")
    else:
        lines.append("| Video | True | Prob Fake | App Prob | Mot Prob | Detected Frames | Evidence Note |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for err in worst:
            lines.append(
                f"| `{Path(err['video_path']).name}` | {err['true_label']} | {err['prob_fake']:.4f} | "
                f"{err['appearance_prob']:.4f} | {err['motion_prob']:.4f} | "
                f"{err['detected_frame_count']} | {err['evidence_note']} |"
            )
    return "\n".join(lines) + "\n"


def run_cross_dataset_evaluation(
    cfg: AppMLConfig,
    ffpp_rows: List[ManifestRow],
    celebdf_rows: List[ManifestRow],
    celebdf_convention: Dict[str, int],
    results_dir: Path,
    checkpoints_dir: Path,
) -> Dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    base_ckpt = checkpoints_dir / "ffpp_baseline.pt"
    base_json = results_dir / "ffpp_baseline.json"
    base_res = run_baseline_training(cfg, rows=ffpp_rows, output_json=base_json, checkpoint_path=base_ckpt)

    vtt_ckpt = checkpoints_dir / "ffpp_vtt_fused.pt"
    vtt_json = results_dir / "ffpp_vtt_fused.json"
    vtt_res = run_vtt_training(
        cfg, rows=ffpp_rows, output_json=vtt_json, checkpoint_path=vtt_ckpt, mode="fused"
    )

    # Evaluate Baseline on Celeb-DF
    base_model = FrameEfficientNetBaseline(pretrained=False).to(device)
    base_model.load_state_dict(torch.load(base_ckpt, map_location=device, weights_only=True)["model_state_dict"])
    b_thr = float(base_res["threshold"])
    y_b_celeb, p_b_celeb, b_celeb_nof = _score_rows_with_baseline(base_model, celebdf_rows, cfg, device)
    b_celeb_metrics = compute_classification_metrics(y_b_celeb, p_b_celeb, threshold=b_thr).to_dict()
    b_in = base_res["test_metrics"]

    # Evaluate Fused VTT on Celeb-DF
    vtt_model = DualStreamVTT(
        cfg.model, image_size=cfg.preprocessing.image_size, num_frames=cfg.preprocessing.num_frames
    ).to(device)
    vtt_model.load_state_dict(torch.load(vtt_ckpt, map_location=device, weights_only=True)["model_state_dict"])
    v_thr = float(vtt_res["threshold"])
    v_records, v_celeb_nof = _score_rows_with_vtt(vtt_model, celebdf_rows, cfg, device)
    y_v_celeb = np.array([r["label"] for r in v_records], dtype=np.int32)
    p_v_celeb = np.array([r["prob"] for r in v_records], dtype=np.float64)
    v_celeb_metrics = compute_classification_metrics(y_v_celeb, p_v_celeb, threshold=v_thr).to_dict()
    v_in = vtt_res["test_metrics"]

    def _drops(in_m: dict, cr_m: dict) -> Dict[str, float]:
        return {k: round(float(cr_m[k]) - float(in_m[k]), 4) for k in ("roc_auc", "f1", "recall", "specificity")}

    worst_errors = extract_worst_errors(
        v_records, threshold=v_thr, num_frames=cfg.preprocessing.num_frames, limit=20
    )

    report: Dict[str, object] = {
        "train_dataset": "faceforensics",
        "cross_dataset": "celebdf_v2",
        "celebdf_label_convention": celebdf_convention,
        "baseline": {
            "in_domain": b_in,
            "cross_domain": b_celeb_metrics,
            "drop": _drops(b_in, b_celeb_metrics),
            "in_domain_no_face": base_res["test_no_face_count"],
            "cross_domain_no_face": b_celeb_nof,
        },
        "vtt_fused": {
            "in_domain": v_in,
            "cross_domain": v_celeb_metrics,
            "drop": _drops(v_in, v_celeb_metrics),
            "in_domain_no_face": vtt_res["test_no_face_count"],
            "cross_domain_no_face": v_celeb_nof,
        },
        "worst_errors": worst_errors,
    }

    (results_dir / "cross_dataset.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (results_dir / "cross_dataset.md").write_text(format_cross_dataset_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="FF++ only -> Celeb-DF v2 zero-shot evaluation")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = load_manifest(Path(args.manifest or cfg.paths.manifest_path))
    ffpp_rows = [r for r in rows if r.dataset == "faceforensics"]
    if not ffpp_rows:
        raise ValueError("No FaceForensics++ rows found in manifest.")

    if not cfg.paths.celebdf_root:
        raise ValueError("paths.celebdf_root must be configured for cross-dataset evaluation.")

    celeb_rows, convention = build_celebdf_test_rows(
        Path(cfg.paths.celebdf_root),
        test_list_path=Path(cfg.paths.celebdf_test_list) if cfg.paths.celebdf_test_list else None,
    )
    report = run_cross_dataset_evaluation(
        cfg=cfg,
        ffpp_rows=ffpp_rows,
        celebdf_rows=celeb_rows,
        celebdf_convention=convention,
        results_dir=Path(cfg.paths.results_dir),
        checkpoints_dir=Path(cfg.paths.checkpoints_dir),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
