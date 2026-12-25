from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ml.src.config import AppMLConfig, load_config
from ml.src.data.face_detection import build_face_detector
from ml.src.data.make_splits import ManifestRow, load_manifest
from ml.src.data.preprocessing import apply_imagenet_norm, extract_synchronized_clip
from ml.src.evaluation.metrics import compute_classification_metrics, logits_to_probs
from ml.src.models.vtt_detector import DualStreamVTT


@dataclass(frozen=True)
class DegradationSpec:
    name: str
    ffmpeg_vf: str | None = None
    crf: int | None = None


def build_degradation_specs(cfg: AppMLConfig) -> List[DegradationSpec]:
    specs = [DegradationSpec(name="clean")]
    for crf in cfg.robustness.crf_levels:
        specs.append(DegradationSpec(name=f"crf_{crf}", crf=int(crf)))
    for h in cfg.robustness.heights:
        specs.append(DegradationSpec(name=f"height_{h}", ffmpeg_vf=f"scale=-2:{int(h)}"))
    specs.append(
        DegradationSpec(
            name=f"gaussian_noise_{int(cfg.robustness.noise_sigma)}",
            ffmpeg_vf=f"noise=alls={int(cfg.robustness.noise_sigma)}:allf=t",
        )
    )
    keep = max(0.5, 1.0 - float(cfg.robustness.crop_fraction))
    specs.append(
        DegradationSpec(
            name=f"crop_{int(round(cfg.robustness.crop_fraction * 100))}pct",
            ffmpeg_vf=f"crop=iw*{keep:.3f}:ih*{keep:.3f}",
        )
    )
    deg = float(cfg.robustness.rotation_degrees)
    specs.append(
        DegradationSpec(
            name=f"rotate_{int(round(deg))}deg",
            ffmpeg_vf=f"rotate={deg}*PI/180:fillcolor=black",
        )
    )
    specs.append(
        DegradationSpec(
            name=f"frame_drop_{int(round(cfg.robustness.frame_drop_rate * 100))}pct",
            ffmpeg_vf="select='not(mod(n\\,4))',setpts=N/FRAME_RATE/TB",
        )
    )
    return specs


def degrade_video_with_ffmpeg(
    src_video: Path,
    dst_video: Path,
    spec: DegradationSpec,
    timeout_sec: int = 30,
) -> Path:
    if spec.name == "clean":
        return src_video

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_video)]
    if spec.ffmpeg_vf:
        cmd.extend(["-vf", spec.ffmpeg_vf])
    cmd.extend(["-c:v", "libx264", "-preset", "ultrafast"])
    if spec.crf is not None:
        cmd.extend(["-crf", str(spec.crf)])
    else:
        cmd.extend(["-crf", "23"])
    cmd.extend(["-an", str(dst_video)])

    subprocess.run(cmd, check=True, timeout=timeout_sec)
    return dst_video


def plot_robustness_results(conditions: List[Dict[str, object]], out_plot: Path) -> None:
    names = [str(c["condition"]) for c in conditions]
    aucs = [float(c["roc_auc"]) for c in conditions]
    recalls = [float(c["recall"]) for c in conditions]

    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, aucs, width, label="ROC-AUC")
    ax.bar(x + width / 2, recalls, width, label="Fake Recall")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Robustness Under ffmpeg Degradations (Real & Fake Test Videos)")
    ax.legend()
    fig.tight_layout()
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=150)
    plt.close(fig)


def evaluate_robustness(
    cfg: AppMLConfig,
    test_rows: List[ManifestRow],
    scorer: Callable[[Path], Tuple[bool, float]],
    threshold: float,
    results_dir: Path,
) -> Dict[str, object]:
    specs = build_degradation_specs(cfg)
    condition_reports: List[Dict[str, object]] = []
    print(f"[robustness] Evaluating {len(specs)} degradation conditions across {len(test_rows)} test videos...", flush=True)

    with tempfile.TemporaryDirectory(prefix="deepfake_robust_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for cond_idx, spec in enumerate(specs, start=1):
            t_cond = time.perf_counter()
            print(f"[robustness] ({cond_idx}/{len(specs)}) Running '{spec.name}'...", flush=True)
            y_true: List[int] = []
            y_prob: List[float] = []
            face_failures = 0
            decode_failures = 0

            for idx, row in enumerate(test_rows):
                src_path = Path(row.video_path)
                target_path = tmp_root / f"{spec.name}_{idx}.mp4"
                try:
                    degraded = degrade_video_with_ffmpeg(src_path, target_path, spec)
                    face_ok, prob = scorer(degraded)
                except Exception:
                    decode_failures += 1
                    continue

                if not face_ok:
                    face_failures += 1
                    continue
                y_true.append(int(row.label))
                y_prob.append(float(prob))

            if y_true:
                m = compute_classification_metrics(
                    np.array(y_true, dtype=np.int32),
                    np.array(y_prob, dtype=np.float64),
                    threshold=threshold,
                )
                auc, rec, f1, acc, spec_val = m.roc_auc, m.recall, m.f1, m.accuracy, m.specificity
            else:
                auc = rec = f1 = acc = spec_val = 0.0

            condition_reports.append(
                {
                    "condition": spec.name,
                    "total_videos": len(test_rows),
                    "evaluated_videos": len(y_true),
                    "face_detection_failures": face_failures,
                    "face_failure_rate": round(face_failures / max(len(test_rows), 1), 4),
                    "decode_failures": decode_failures,
                    "roc_auc": round(auc, 4),
                    "recall": round(rec, 4),
                    "specificity": round(spec_val, 4),
                    "f1": round(f1, 4),
                    "accuracy": round(acc, 4),
                }
            )
            print(
                f"[robustness] ({cond_idx}/{len(specs)}) '{spec.name}' | eval={len(y_true)}/{len(test_rows)} | "
                f"face_fail={face_failures} | auc={auc:.4f} | recall={rec:.4f} | {time.perf_counter() - t_cond:.1f}s",
                flush=True,
            )

    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "robustness_plot.png"
    plot_robustness_results(condition_reports, plot_path)

    md_lines = [
        "# Robustness & Evasion Evaluation",
        "",
        "| Condition | Evaluated | Face Failures | Failure Rate | ROC-AUC | Fake Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in condition_reports:
        md_lines.append(
            f"| `{c['condition']}` | {c['evaluated_videos']}/{c['total_videos']} | "
            f"{c['face_detection_failures']} | {c['face_failure_rate']:.2%} | "
            f"{c['roc_auc']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} |"
        )

    payload = {
        "threshold": threshold,
        "conditions": condition_reports,
        "plot_path": str(plot_path),
    }
    (results_dir / "robustness.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (results_dir / "robustness.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[robustness] Saved {results_dir / 'robustness.json'} and {plot_path}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate robustness under ffmpeg degradations")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--manifest", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = load_manifest(Path(args.manifest or cfg.paths.manifest_path))
    test_rows = [r for r in rows if r.split == "test"]
    if not test_rows:
        raise ValueError("No test rows found in manifest.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = DualStreamVTT(
        cfg.model, image_size=cfg.preprocessing.image_size, num_frames=cfg.preprocessing.num_frames
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    detector = build_face_detector(
        cfg.preprocessing.face_detector,
        cfg.preprocessing.min_face_size,
        yunet_model_path=cfg.preprocessing.yunet_model_path,
        score_threshold=cfg.preprocessing.face_score_threshold,
    )

    def _scorer(video_path: Path) -> Tuple[bool, float]:
        clip = extract_synchronized_clip(
            video_path=video_path,
            num_frames=cfg.preprocessing.num_frames,
            image_size=cfg.preprocessing.image_size,
            face_margin=cfg.preprocessing.face_margin,
            min_detected_frames=cfg.preprocessing.min_detected_frames,
            detector=detector,
        )
        if not clip.face_detected or clip.appearance is None or clip.residual is None:
            return False, 0.0
        app_t = torch.from_numpy(apply_imagenet_norm(clip.appearance)).permute(0, 3, 1, 2).unsqueeze(0).to(device)
        res_t = torch.from_numpy(clip.residual).permute(0, 3, 1, 2).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _, _, _ = model(app_t, res_t)
        prob = float(logits_to_probs(np.array([logits.item()]))[0])
        return True, prob

    report = evaluate_robustness(
        cfg=cfg,
        test_rows=test_rows,
        scorer=_scorer,
        threshold=args.threshold,
        results_dir=Path(cfg.paths.results_dir),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
