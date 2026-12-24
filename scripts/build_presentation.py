from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


class SlideDeck(FPDF):
    """Dark-themed A4 landscape presentation builder grounded strictly in ml/results/*.json."""

    def header(self) -> None:
        self.set_fill_color(20, 20, 24)
        self.rect(0, 0, 297, 210, "F")
        self.set_fill_color(222, 255, 154)
        self.rect(0, 0, 297, 2.5, "F")

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 155, 165)
        self.cell(0, 8, f"Deepfake Detector Capstone | Page {self.page_no()}", align="C")

    def slide_title(self, title: str, subtitle: str = "") -> None:
        self.set_xy(14, 14)
        self.set_font("Helvetica", "B", 22)
        self.set_text_color(222, 255, 154)
        self.cell(0, 10, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if subtitle:
            self.set_x(14)
            self.set_font("Helvetica", "I", 12)
            self.set_text_color(56, 189, 248)
            self.cell(0, 7, subtitle, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(4)

    def add_bullets(self, items: List[str], font_size: int = 12) -> None:
        for line in items:
            if not line:
                self.ln(3)
                continue
            if line.endswith(":") and not line.startswith(("-", "  -")):
                self.set_x(14)
                self.set_font("Helvetica", "B", font_size + 1)
                self.set_text_color(56, 189, 248)
                self.multi_cell(269, 7, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                continue

            indent = 24 if line.startswith("  -") else (18 if line.startswith("-") else 14)
            self.set_x(indent)
            self.set_font("Helvetica", "", font_size)
            self.set_text_color(235, 240, 245)
            self.multi_cell(283 - indent, 6.5, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def add_mono_block(self, text: str, font_size: int = 10) -> None:
        self.set_x(14)
        self.set_font("Courier", "B", font_size)
        self.set_text_color(222, 255, 154)
        self.multi_cell(269, 6, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def build_presentation(results_dir: Path, output_pdf: Path) -> Path:
    baseline = _read_json(results_dir / "baseline.json")
    ablation = _read_json(results_dir / "ablation.json")
    cross = _read_json(results_dir / "cross_dataset.json")
    robustness = _read_json(results_dir / "robustness.json")
    calibration = _read_json(results_dir / "calibration.json")
    onnx_bench = _read_json(results_dir / "onnx_benchmark.json")

    pdf = SlideDeck(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)

    # Slide 1: Title
    pdf.add_page()
    pdf.set_xy(14, 52)
    pdf.set_font("Helvetica", "B", 32)
    pdf.set_text_color(255, 255, 255)
    pdf.multi_cell(269, 14, "Dual-Stream Vision-Temporal Transformer\nBased DeepFake Video Detection", align="C")
    pdf.ln(8)
    pdf.set_font("Helvetica", "", 15)
    pdf.set_text_color(222, 255, 154)
    pdf.cell(
        0,
        9,
        "Capstone Project Report | Reproducible ML, Queued ONNX Worker & Grounded UI",
        align="C",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(8)
    pdf.set_font("Helvetica", "", 13)
    pdf.set_text_color(200, 208, 218)
    pdf.multi_cell(
        0,
        7.5,
        "Saksham Kapoor (22BKT0056)\nGuide: Prof. Satyajit Mohanty\nDecember 2026",
        align="C",
    )

    # Slide 2: Introduction & Threat Context
    pdf.add_page()
    pdf.slide_title("1. Introduction & Threat Context", "Background")
    pdf.add_bullets([
        "Evolution of Synthetic Video Manipulation:",
        "- Early generators showed obvious low-res artifacts and unnatural eye/mouth motion.",
        "- Modern GANs, autoencoders, and diffusion pipelines produce realistic single-frame textures.",
        "",
        "High-Risk Abuse Vectors & Why Statistical Triage Helps:",
        "- Political disinformation, impersonation fraud, and non-consensual synthetic media.",
        "- Automated detectors serve as triage screening tools (statistical evidence, never forensic proof).",
    ])

    # Slide 3: Problem Statement & Evaluation Integrity
    pdf.add_page()
    pdf.slide_title("2. Problem Statement & Evaluation Integrity", "Temporal & Leakage Gaps")
    pdf.add_bullets([
        "1. Spatial-Only Blind Spots:",
        "  - Frame-level CNNs inspect isolated images and miss temporal flicker across consecutive frames.",
        "2. Data Leakage in Naive Splits:",
        "  - Splitting videos randomly puts fakes and their source originals in both train and test.",
        "  - Models memorize actor/background shortcuts, inflating reported accuracy and recall.",
        "3. Project Objectives:",
        "  - Enforce source-grouped splits, benchmark against EfficientNet-B0, test cross-dataset drop,",
        "    and deploy safely via an isolated ONNX worker with strict upload validation.",
    ])

    # Slide 4: Leakage-Resistant Data Pipeline
    pdf.add_page()
    pdf.slide_title("3. Leakage-Resistant Data & Preprocessing Pipeline", "ml/src/data/")
    pdf.add_bullets([
        "Manifest Schema (video_path, dataset, label, source_id, split):",
        "- FaceForensics++: official train.json / val.json / test.json pair partitions.",
        "- DFDC: Union-Find clustering by metadata.json 'original' + optional identity CSV.",
        "- Celeb-DF v2: List_of_testing_videos.txt label convention verified directly from paths.",
        "- Automated leakage test fails if any source_id or original crosses splits.",
        "",
        "Synchronized 16-Frame Face Clips:",
        "- OpenCV Haar cascade detects faces per clip with smoothed bounding boxes (224x224).",
        "- Missing faces return explicit status='no_face' instead of silent center-crop fallback.",
        "- Residual motion stream computes |F_t - F_(t-1)| with R_0 = 0.",
    ])

    # Slide 5: Model Architecture & Loss
    pdf.add_page()
    pdf.slide_title("4. Baseline & Dual-Stream VTT Architecture", "ml/src/models/ & ml/src/training/")
    pdf.add_bullets([
        "Frame-Level Baseline (train_baseline.py):",
        "- Pretrained EfficientNet-B0 scores frames independently and averages probabilities per video.",
        "- Decision threshold selected strictly on validation predictions.",
        "",
        "Dual-Stream VTT (vtt_detector.py):",
        "- Config modes: appearance_only, motion_only, and fused (3-seed ablations).",
        "- Appearance Stream: spatial ViT backbone + TemporalTransformer across 16 frames.",
        "- Residual Motion Stream: patch ViT + temporal self-attention over frame differences.",
        "- Gated AttentionFusion + auxiliary per-stream heads trained with BCEWithLogitsLoss + aux_loss_weight.",
    ])

    # Slide 6: Baseline & 3-Seed Ablation Results (Dynamic from JSON)
    pdf.add_page()
    pdf.slide_title("5. Baseline & 3-Seed Ablation Results", "Populated from baseline.json & ablation.json")
    rows_txt = ["Model / Mode            | ROC-AUC          | F1               | Recall           | Spec"]
    rows_txt.append("-" * 88)
    if baseline and "test_metrics" in baseline:
        bm = baseline["test_metrics"]
        rows_txt.append(
            f"EfficientNet-B0 Base    | {bm['roc_auc']:.4f}           | {bm['f1']:.4f}           | "
            f"{bm['recall']:.4f}           | {bm['specificity']:.4f}"
        )
    else:
        rows_txt.append("EfficientNet-B0 Base    | Pending GPU Run  | Pending GPU Run  | Pending GPU Run  | Pending")

    if ablation and "summary" in ablation:
        for mode in ("appearance_only", "motion_only", "fused"):
            if mode in ablation["summary"]:
                s = ablation["summary"][mode]
                rows_txt.append(
                    f"VTT {mode:<19} | {s['roc_auc']['mean']:.4f}+/-{s['roc_auc']['std']:.4f} | "
                    f"{s['f1']['mean']:.4f}+/-{s['f1']['std']:.4f} | "
                    f"{s['recall']['mean']:.4f}+/-{s['recall']['std']:.4f} | {s['specificity']['mean']:.4f}"
                )
    else:
        for mode in ("appearance_only", "motion_only", "fused"):
            rows_txt.append(f"VTT {mode:<19} | Pending GPU Run  | Pending GPU Run  | Pending GPU Run  | Pending")

    pdf.add_mono_block("\n".join(rows_txt), font_size=10)
    pdf.ln(6)
    if ablation and ablation.get("delta_roc_auc_fused_vs_appearance") is not None:
        delta = float(ablation["delta_roc_auc_fused_vs_appearance"])
        verdict_txt = "beat" if ablation.get("fusion_beats_appearance_only") else "did NOT beat"
        pdf.add_bullets([f"- Finding: fused {verdict_txt} appearance_only on mean ROC-AUC (delta = {delta:+.4f})."])
    else:
        pdf.add_bullets(["- Status: Run ml/src/training/train_baseline.py & run_ablations.py on Colab/Kaggle GPU to populate."])

    # Slide 7: Cross-Dataset & Robustness (Dynamic from JSON)
    pdf.add_page()
    pdf.slide_title("6. Cross-Dataset Generalization & Robustness", "cross_dataset.json & robustness.json")
    cd_lines: List[str] = ["Zero-Shot FF++ -> Celeb-DF v2:"]
    if cross and "vtt_fused" in cross:
        v = cross["vtt_fused"]
        cd_lines.append(
            f"- VTT Fused AUC: {v['in_domain']['roc_auc']:.4f} (FF++) -> {v['cross_domain']['roc_auc']:.4f} (Celeb-DF), "
            f"Drop = {v['drop']['roc_auc']:+.4f}"
        )
    else:
        cd_lines.append("- Pending GPU Run (cross_dataset.json not yet generated).")

    cd_lines.extend(["", "ffmpeg Degradation Suite (CRF 23/32/40, 720/480/240p, Noise, Crop, Rotate, Frame Drop):"])
    if robustness and "conditions" in robustness:
        for cond in robustness["conditions"][:6]:
            cd_lines.append(
                f"- {cond['condition']}: AUC={cond['roc_auc']:.4f}, Recall={cond['recall']:.4f}, "
                f"No-Face={cond['face_detection_failures']}"
            )
    else:
        cd_lines.append("- Pending GPU Run (robustness.json not yet generated).")
    pdf.add_bullets(cd_lines, font_size=11)

    rob_plot = results_dir / "robustness_plot.png"
    if rob_plot.exists():
        pdf.image(str(rob_plot), x=175, y=108, w=105)

    # Slide 8: Calibration & ONNX Benchmarks (Dynamic from JSON)
    pdf.add_page()
    pdf.slide_title("7. Calibration & ONNX Runtime Deployment", "calibration.json & onnx_benchmark.json")
    cal_lines: List[str] = ["Validation-Only Temperature Scaling:"]
    if calibration:
        cal_lines.append(
            f"- Fitted T = {calibration['temperature']} | Test ECE: {calibration['test_ece_before']} -> {calibration['test_ece_after']}"
        )
    else:
        cal_lines.append("- Pending calibration run (calibration.json not yet generated).")

    cal_lines.extend(["", "ONNX Parity & INT8 CPU Benchmark:"])
    if onnx_bench:
        cal_lines.append(
            f"- Hardware: {onnx_bench.get('hardware')} | FP32={onnx_bench.get('fp32_size_mb')} MB | "
            f"INT8={onnx_bench.get('int8_size_mb')} MB | Parity Max Diff={onnx_bench.get('parity_max_abs_diff')}"
        )
    else:
        cal_lines.append("- Pending export_onnx.py run (onnx_benchmark.json not yet generated).")
    pdf.add_bullets(cal_lines, font_size=11)

    rel_plot = results_dir / "reliability_diagram.png"
    if rel_plot.exists():
        pdf.image(str(rel_plot), x=180, y=95, w=95)

    # Slide 9: Secure Queued Web Service
    pdf.add_page()
    pdf.slide_title("8. Private Queued Inference Service", "FastAPI + PostgreSQL + Redis/RQ + MinIO/S3 + React")
    pdf.add_bullets([
        "Access Control & Consent:",
        "- Short-lived JWT auth, explicit consent_at timestamp, and owner_id enforcement on every job action.",
        "- Direct browser upload via size-bounded presigned POST (content-length-range) to private S3/MinIO.",
        "",
        "Hostile Media Validation (backend/app/services/validation.py):",
        "- Checks byte size, magic-byte file signature (ISO BMFF / WebM EBML), and ffprobe with timeout.",
        "- Allows only MP4/MOV/WebM within 60s duration, 1080p height, and 60 fps limits.",
        "- Non-root RQ worker cleans temp directories in finally; raw uploads expire after 24 hours.",
    ])

    # Slide 10: Grounded Explainer & Limitations
    pdf.add_page()
    pdf.slide_title("9. Grounded Explainer & Non-Trusted Uses", "backend/app/services/explainer.py & MODEL_CARD.md")
    pdf.add_bullets([
        "Grounded Explanation Guardrails:",
        "- Sends ONLY structured result_json to optional LLM; validates every timestamp range and % in code.",
        "- Rejects unsupported visual claims (e.g., blinking/lip-sync) and falls back to a deterministic template.",
        "- Always states outputs are statistical evidence, not proof.",
        "",
        "Uses This System Must NOT Be Trusted For:",
        "- Courtroom/legal proof, criminal or employment decisions without human forensic review.",
        "- Heavy re-encoded/low-resolution videos, extreme poses triggering no_face, or audio-only deepfakes.",
    ])

    # Slide 11: Verification & Thank You
    pdf.add_page()
    pdf.slide_title("10. Verification Status & Conclusion", "CI, Docker Compose & AWS Readiness")
    pdf.add_bullets([
        "Implemented & Verified:",
        "- Ruff lint, Alembic PostgreSQL migration, 35 passing pytest checks (1 optional local-clip skip).",
        "- React + TypeScript + Tailwind production build, GitHub Actions CI & AWS EC2/S3 deployment guide.",
        "- Next: run GPU training/evaluation scripts and regenerate MODEL_CARD.md + this slide deck.",
    ])
    pdf.ln(10)
    pdf.set_font("Helvetica", "B", 26)
    pdf.set_text_color(222, 255, 154)
    pdf.cell(0, 12, "Thank You  |  Questions?", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(170, 180, 190)
    pdf.cell(0, 8, "Saksham Kapoor (22BKT0056)  |  saksham.kapoor2022@vitstudent.ac.in", align="C")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_pdf))
    return output_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Build presentation PDF from saved ml/results/*.json")
    parser.add_argument("--results-dir", type=str, default="ml/results")
    parser.add_argument("--output", type=str, default="DeepFake_Project_Presentation.pdf")
    args = parser.parse_args()

    out = build_presentation(Path(args.results_dir), Path(args.output))
    print(f"Generated presentation: {out}")


if __name__ == "__main__":
    main()
