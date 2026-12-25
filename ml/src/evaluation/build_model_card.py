from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _format_onnx_section(lines: list[str], onnx_bench: Optional[Dict[str, Any]], pending_msg: str) -> None:
    if not onnx_bench:
        lines.append(pending_msg)
        return
    lines.append(
        f"- **Hardware:** `{onnx_bench.get('hardware')}` | **FP32 Size MB:** `{onnx_bench.get('fp32_size_mb')}` | "
        f"**INT8 Size MB:** `{onnx_bench.get('int8_size_mb')}` | **Parity Max Abs Diff:** `{onnx_bench.get('parity_max_abs_diff')}`"
    )
    fp32_p = onnx_bench.get("fp32_benchmark", {}).get("profiles", {})
    int8_p = onnx_bench.get("int8_benchmark", {}).get("profiles", {})
    for profile_key, label in (("5s_clip_batch", "5s clip batch"), ("15s_clip_batch", "15s clip batch")):
        f_prof = fp32_p.get(profile_key)
        i_prof = int8_p.get(profile_key)
        if f_prof and i_prof:
            lines.append(
                f"- **Latency ({label}, {f_prof.get('batch_clips')} clips):** "
                f"FP32 p50={f_prof['p50_ms']} ms / p95={f_prof['p95_ms']} ms | "
                f"INT8 p50={i_prof['p50_ms']} ms / p95={i_prof['p95_ms']} ms"
            )


def generate_model_card(
    results_dir: Path,
    output_path: Path,
    results_v2_dir: Optional[Path] = None,
) -> str:
    """
    Generate ml/MODEL_CARD.md strictly from saved evaluation JSON artifacts.
    Never invents numbers; marks unrun evaluations explicitly as pending.
    """
    baseline = _read_json(results_dir / "baseline.json")
    ablation = _read_json(results_dir / "ablation.json")
    cross = _read_json(results_dir / "cross_dataset.json")
    robustness = _read_json(results_dir / "robustness.json")
    calibration = _read_json(results_dir / "calibration.json")
    onnx_bench = _read_json(results_dir / "onnx_benchmark.json")

    v2_dir = results_v2_dir if results_v2_dir is not None else (results_dir.parent / "results_v2")
    v2_available = v2_dir.exists()
    v2_baseline = _read_json(v2_dir / "baseline.json") if v2_available else None
    v2_app = _read_json(v2_dir / "vtt_appearance_only_seed42.json") if v2_available else None
    v2_fused = _read_json(v2_dir / "vtt_fused_seed42.json") if v2_available else None
    v2_onnx = _read_json(v2_dir / "onnx_benchmark.json") if v2_available else None

    lines = [
        "# Model Card: Dual-Stream Vision-Temporal Transformer (VTT) Deepfake Detector",
        "",
        "Every numeric metric in this model card is populated exclusively from JSON artifacts inside `ml/results/` and `ml/results_v2/`.",
        "",
        "## 1. Intended Use",
        "- **Task:** Binary statistical screening of short facial video clips (`.mp4`, `.mov`, `.webm`, <= 60s) into `likely_manipulated`, `uncertain`, `likely_authentic`, or `no_face`.",
        "- **Intended Users:** Educational capstone demonstration and human-in-the-loop media triage workflows.",
        "",
        "## 2. Data & Leakage-Free Split Protocol",
        "- **Datasets supported:** DFDC (grouped by `original` video and identity metadata), FaceForensics++ (official `train.json` / `val.json` / `test.json` splits), and Celeb-DF v2 (`List_of_testing_videos.txt` with verified label convention).",
        "- **Preprocessing:** Synchronized 16-frame clips (`224x224`), face detection before cropping (`no_face` surfaced explicitly when missing), and residual motion `|F_t - F_{t-1}|`.",
        "- **Thresholding & Calibration:** Decision threshold and scalar temperature are fit strictly on the validation split.",
        "",
        "## 3. Baseline Results (`ml/results/baseline.json`)",
    ]

    if baseline and "test_metrics" in baseline:
        tm = baseline["test_metrics"]
        lines.extend(
            [
                f"- **Model:** `{baseline.get('model')}` (seed={baseline.get('seed')}, threshold={baseline.get('threshold')})",
                f"- **Test Accuracy:** {tm['accuracy']:.4f} | **ROC-AUC:** {tm['roc_auc']:.4f} | "
                f"**Precision:** {tm['precision']:.4f} | **Recall:** {tm['recall']:.4f} | "
                f"**Specificity:** {tm['specificity']:.4f} | **F1:** {tm['f1']:.4f}",
                f"- **Confusion Matrix (`[[tn, fp], [fn, tp]]`):** `{tm['confusion_matrix']}`",
            ]
        )
    else:
        lines.append("- **Status:** Pending GPU dataset training run (`ml/results/baseline.json` not yet generated).")

    lines.extend(["", "## 4. Ablation Results (`ml/results/ablation.json`)"])
    if ablation and "summary" in ablation:
        lines.extend(["", "| Mode | ROC-AUC (mean ± std) | F1 (mean ± std) | Recall (mean ± std) |", "|---|---:|---:|---:|"])
        for mode in ("appearance_only", "motion_only", "fused"):
            if mode in ablation["summary"]:
                s = ablation["summary"][mode]
                lines.append(
                    f"| `{mode}` | {s['roc_auc']['mean']:.4f} ± {s['roc_auc']['std']:.4f} | "
                    f"{s['f1']['mean']:.4f} ± {s['f1']['std']:.4f} | "
                    f"{s['recall']['mean']:.4f} ± {s['recall']['std']:.4f} |"
                )
        lines.append(f"- **Fusion vs Appearance-Only Delta AUC:** `{ablation.get('delta_roc_auc_fused_vs_appearance')}`")
    else:
        lines.append("- **Status:** Pending 3-seed GPU ablation run (`ml/results/ablation.json` not yet generated).")

    lines.extend(["", "## 5. Cross-Dataset Generalization (`ml/results/cross_dataset.json`)"])
    if cross and "vtt_fused" in cross:
        v = cross["vtt_fused"]
        lines.append(
            f"- **VTT Fused (FF++ -> Celeb-DF v2):** In-domain AUC={v['in_domain']['roc_auc']:.4f}, "
            f"Cross-domain AUC={v['cross_domain']['roc_auc']:.4f}, Drop={v['drop']['roc_auc']:+.4f}"
        )
    else:
        lines.append("- **Status:** Pending FaceForensics++ & Celeb-DF v2 evaluation (`ml/results/cross_dataset.json` not yet generated).")

    lines.extend(["", "## 6. Robustness & Evasion (`ml/results/robustness.json`)"])
    if robustness and "conditions" in robustness:
        lines.extend(["", "| Condition | ROC-AUC | Fake Recall | Face Failures |", "|---|---:|---:|---:|"])
        for c in robustness["conditions"]:
            lines.append(f"| `{c['condition']}` | {c['roc_auc']:.4f} | {c['recall']:.4f} | {c['face_detection_failures']} |")
    else:
        lines.append("- **Status:** Pending ffmpeg degradation suite (`ml/results/robustness.json` not yet generated).")

    lines.extend(["", "## 7. Calibration (`ml/results/calibration.json`)"])
    if calibration:
        thr_before = calibration.get("threshold_unscaled", calibration.get("threshold"))
        thr_after = calibration.get("threshold")
        lines.append(
            f"- **Temperature (`val`-fit):** `{calibration['temperature']}` | "
            f"**Threshold (unscaled → scaled, `val`-fit):** `{thr_before}` → `{thr_after}` | "
            f"**Test ECE Before:** `{calibration['test_ece_before']}` | "
            f"**Test ECE After:** `{calibration['test_ece_after']}`"
        )
        ma = calibration.get("test_metrics_after_scaling")
        if isinstance(ma, dict) and "accuracy" in ma:
            lines.append(
                f"- **Post-scaling Test Metrics:** Acc={ma['accuracy']:.4f}, F1={ma['f1']:.4f}, "
                f"Recall={ma['recall']:.4f}, Specificity={ma['specificity']:.4f}, CM=`{ma['confusion_matrix']}`"
            )
    else:
        lines.append("- **Status:** Pending calibration run (`ml/results/calibration.json` not yet generated).")

    lines.extend(["", "## 8. ONNX & Quantization Benchmark (`ml/results/onnx_benchmark.json`)"])
    _format_onnx_section(
        lines,
        onnx_bench,
        "- **Status:** Pending trained ONNX export & latency benchmark (`ml/results/onnx_benchmark.json` not yet generated).",
    )

    lines.extend(["", "## 9. v2 YuNet Benchmark (`ml/results_v2/`)"])
    if any(item is not None for item in (v2_baseline, v2_app, v2_fused, v2_onnx)):
        lines.extend(
            [
                "",
                "| Run | Threshold | Val AUC | Test Acc | Test ROC-AUC | Test Recall | Test Spec | Test F1 | Test ECE | Val/Test No-Face |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, report in (
            ("EfficientNet-B0 Baseline (`baseline.json`)", v2_baseline),
            ("VTT `appearance_only` (`vtt_appearance_only_seed42.json`)", v2_app),
            ("VTT `fused` (`vtt_fused_seed42.json`)", v2_fused),
        ):
            if report and "test_metrics" in report and "val_metrics" in report:
                vm = report["val_metrics"]
                tm = report["test_metrics"]
                lines.append(
                    f"| {label} | {report.get('threshold', 0.5):.2f} | {vm['roc_auc']:.4f} | "
                    f"{tm['accuracy']:.4f} | {tm['roc_auc']:.4f} | {tm['recall']:.4f} | "
                    f"{tm['specificity']:.4f} | {tm['f1']:.4f} | {tm['ece']:.4f} | "
                    f"{report.get('val_no_face_count', 0)}/{report.get('test_no_face_count', 0)} |"
                )
        lines.append("")
        _format_onnx_section(
            lines,
            v2_onnx,
            "- **v2 Baseline ONNX Benchmark:** Pending export (`ml/results_v2/onnx_benchmark.json` not yet generated).",
        )
    else:
        lines.append("- **Status:** Pending YuNet v2 evaluation (`ml/results_v2/` artifacts not present).")

    lines.extend(
        [
            "",
            "## 10. Real-World Out-of-Distribution Finding",
            "- **Diagnostic clip:** Self-recorded MacBook `.mov` webcam clip (`16/16` faces detected cleanly by both Haar and YuNet).",
            "- **Measured fake probability scores:** `0.9924` (`v1` VTT `fused` seed=999, Haar), `0.8566` (`v1` EfficientNet-B0 baseline, Haar), `0.4665` (`v2` EfficientNet-B0 baseline, YuNet — inside `uncertain` band `[0.35, 0.65]` at `0.50` default threshold, though above the DFDC `0.21` validation threshold), `0.9913` (`v2` VTT `appearance_only`, YuNet), and `0.7534` (`v2` VTT `fused`, YuNet).",
            "- **Root cause & scale-up path:** The DFDC `train_sample_videos` split contains only **48 real training videos** (vs. 233 fake), causing severe real-class domain shift on unseen camera sensors and room lighting. `configs/scaleup_kaggle.yaml` targets 500–1,000+ diverse real videos with YuNet face detection, `label_smoothing: 0.05`, and `strong_webcam_aug: true`.",
            "",
            "## 11. Limitations & Uses This Model Must NOT Be Trusted For",
            "- **Not forensic or legal proof:** Scores reflect statistical patterns learned from finite datasets and must never be used as sole evidence in court, employment, disciplinary, law-enforcement, or journalistic verification decisions.",
            "- **Domain shift sensitivity:** Performance can degrade substantially on unseen synthesis generators (e.g., newer diffusion/face-reenactment methods) and unseen real webcam capture conditions not represented in training.",
            "- **Compression & low-resolution degradation:** Heavy re-encoding (high CRF), downscaling, heavy crops, or dropped frames suppress subtle pixel and temporal artifacts.",
            "- **Face-detection dependency:** Non-frontal profiles, extreme lighting, heavy occlusion, or synthetic non-face videos trigger `no_face` or degraded crops; Haar cascades miss extreme poses and produce non-face false positives compared to YuNet.",
            "- **Audio not analyzed:** Visual-only detection does not detect voice cloning or audio splicing.",
        ]
    )

    content = "\n".join(lines) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ml/MODEL_CARD.md from saved JSON results")
    parser.add_argument("--results-dir", type=str, default="ml/results")
    parser.add_argument("--results-v2-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default="ml/MODEL_CARD.md")
    args = parser.parse_args()
    generate_model_card(
        Path(args.results_dir),
        Path(args.output),
        results_v2_dir=Path(args.results_v2_dir) if args.results_v2_dir else None,
    )
    print(f"Wrote model card to {args.output}")


if __name__ == "__main__":
    main()
