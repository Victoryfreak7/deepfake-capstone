#!/usr/bin/env python3
"""
Evaluate a consented cohort of authentic real-world clips (e.g., 50-100 webcam/phone videos).

This is a secondary domain-shift sanity check, NOT a labeled deepfake benchmark.
It reports false-positive, uncertain, and no_face/abstention rates only, and writes
zero file paths or filenames into the public aggregate summary JSON.
Uses ONNX Runtime only (no PyTorch or scikit-learn dependency).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.src.config import load_config  # noqa: E402
from ml.src.data.face_detection import build_face_detector  # noqa: E402
from ml.src.data.preprocessing import apply_imagenet_norm, extract_overlapping_clips  # noqa: E402
from ml.src.inference.engine import (  # noqa: E402
    ONNXDeepfakeEngine,
    aggregate_clip_scores,
    classify_verdict,
)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


def summarize_authentic_cohort(
    records: Sequence[Dict[str, Any]],
    threshold: float,
    uncertain_low: float = 0.35,
    uncertain_high: float = 0.65,
) -> Dict[str, Any]:
    """
    Summarize screening outcomes on consented authentic (label=0) clips.
    Each record expects keys: {"status": "ok"|"no_face"|"error", "prob": float|None}.
    """
    total = len(records)
    scored = [r for r in records if r.get("status") == "ok" and r.get("prob") is not None]
    no_face_clips = sum(1 for r in records if r.get("status") == "no_face")
    error_clips = sum(1 for r in records if r.get("status") not in {"ok", "no_face"})

    uncertain_count = 0
    false_positive_count = 0
    false_positive_outside_uncertain_count = 0
    probs: List[float] = []

    for r in scored:
        prob = float(r["prob"])
        probs.append(prob)
        is_uncertain = uncertain_low < uncertain_high and uncertain_low <= prob <= uncertain_high
        if is_uncertain:
            uncertain_count += 1
        if prob >= threshold:
            false_positive_count += 1
            if not is_uncertain:
                false_positive_outside_uncertain_count += 1

    abstention_count = no_face_clips + error_clips + uncertain_count
    scored_count = len(scored)

    score_quantiles: Dict[str, Optional[float]] = {
        "mean": round(float(np.mean(probs)), 4) if probs else None,
        "p50": round(float(np.percentile(probs, 50)), 4) if probs else None,
        "p90": round(float(np.percentile(probs, 90)), 4) if probs else None,
        "max": round(float(np.max(probs)), 4) if probs else None,
    }

    return {
        "report_type": "authentic_footage_sanity_check_not_benchmark",
        "total_clips": total,
        "scored_clips": scored_count,
        "no_face_clips": no_face_clips,
        "error_clips": error_clips,
        "coverage_rate": round(float(scored_count / max(total, 1)), 4),
        "no_face_rate": round(float(no_face_clips / max(total, 1)), 4),
        "uncertain_count": uncertain_count,
        "abstention_count": abstention_count,
        "abstention_rate": round(float(abstention_count / max(total, 1)), 4),
        "threshold": float(threshold),
        "uncertain_band": [float(uncertain_low), float(uncertain_high)],
        "false_positive_count": false_positive_count,
        "false_positive_outside_uncertain_count": false_positive_outside_uncertain_count,
        "false_positive_rate_conditional_on_scored": round(float(false_positive_count / max(scored_count, 1)), 4),
        "false_positive_rate_overall": round(float(false_positive_count / max(total, 1)), 4),
        "score_summary": score_quantiles,
    }


def _build_auto_onnx_scorer(
    onnx_path: Path,
    model_version: str,
    cfg_path: Path,
    threshold: float,
    uncertain_low: float,
    uncertain_high: float,
) -> Callable[[Path], Dict[str, Any]]:
    import onnxruntime as ort

    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found at: {onnx_path}")

    cfg = load_config(cfg_path)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in session.get_inputs()]

    if "appearance" in input_names and "residual" in input_names:
        del session
        engine = ONNXDeepfakeEngine(
            onnx_path=onnx_path,
            model_version=model_version,
            num_frames=cfg.preprocessing.num_frames,
            stride=cfg.preprocessing.clip_stride,
            image_size=cfg.preprocessing.image_size,
            face_margin=cfg.preprocessing.face_margin,
            min_face_size=cfg.preprocessing.min_face_size,
            min_detected_frames=cfg.preprocessing.min_detected_frames,
            threshold=threshold,
            uncertain_low=uncertain_low,
            uncertain_high=uncertain_high,
            face_detector=cfg.preprocessing.face_detector,
            yunet_model_path=cfg.preprocessing.yunet_model_path,
            face_score_threshold=cfg.preprocessing.face_score_threshold,
            clip_aggregation=cfg.inference.clip_aggregation,
            top_k_fraction=cfg.inference.top_k_fraction,
        )

        def _score_vtt(video_path: Path) -> Dict[str, Any]:
            res = engine.predict_video(video_path)
            if res.get("status") == "no_face":
                return {"status": "no_face", "prob": None, "verdict": "no_face"}
            return {
                "status": "ok",
                "prob": float(res.get("probability") or 0.0),
                "verdict": str(res.get("verdict") or "uncertain"),
            }

        return _score_vtt

    if input_names == ["appearance"]:
        detector = build_face_detector(
            cfg.preprocessing.face_detector,
            min_face_size=cfg.preprocessing.min_face_size,
            yunet_model_path=cfg.preprocessing.yunet_model_path,
            score_threshold=cfg.preprocessing.face_score_threshold,
        )

        def _score_baseline(video_path: Path) -> Dict[str, Any]:
            clips = extract_overlapping_clips(
                video_path=video_path,
                num_frames=cfg.preprocessing.num_frames,
                stride=cfg.preprocessing.clip_stride,
                image_size=cfg.preprocessing.image_size,
                face_margin=cfg.preprocessing.face_margin,
                min_detected_frames=cfg.preprocessing.min_detected_frames,
                detector=detector,
            )
            valid = [c for c in clips if c.face_detected and c.appearance is not None]
            if not valid:
                return {"status": "no_face", "prob": None, "verdict": "no_face"}
            app_batch = np.stack(
                [np.transpose(apply_imagenet_norm(c.appearance), (0, 3, 1, 2)) for c in valid],
                axis=0,
            ).astype(np.float32)
            probs = np.asarray(session.run(None, {"appearance": app_batch})[0], dtype=np.float64).reshape(-1)
            video_prob = aggregate_clip_scores(
                probs.tolist(),
                method=cfg.inference.clip_aggregation,
                top_k_fraction=cfg.inference.top_k_fraction,
            )
            return {
                "status": "ok",
                "prob": float(video_prob),
                "verdict": classify_verdict(video_prob, threshold, uncertain_low, uncertain_high),
            }

        return _score_baseline

    raise ValueError(
        f"Unsupported ONNX input signature {input_names}; expected ['appearance', 'residual'] (VTT) or ['appearance'] (baseline)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Secondary authentic-footage sanity check (false-positive and abstention rates only)."
    )
    parser.add_argument("--clips-dir", type=str, required=True, help="Local directory of consented real video clips.")
    parser.add_argument("--onnx", type=str, required=True, help="Exported FP32 ONNX model path (VTT or baseline).")
    parser.add_argument("--config", type=str, default="configs/protocol_v1_ffpp_celebdf.yaml")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--uncertain-low", type=float, default=0.35)
    parser.add_argument("--uncertain-high", type=float, default=0.65)
    parser.add_argument("--model-version", type=str, default="protocol-v1-candidate")
    parser.add_argument(
        "--output-json",
        type=str,
        default="ml/results_protocol_v1/authentic_cohort_summary.json",
    )
    parser.add_argument(
        "--private-csv-out",
        type=str,
        default=None,
        help="Optional private per-clip CSV path kept outside Git.",
    )
    args = parser.parse_args()

    clips_dir = Path(args.clips_dir)
    if not clips_dir.is_dir():
        raise SystemExit(f"Clips directory not found: {clips_dir}")

    clip_paths = sorted(p for p in clips_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not clip_paths:
        raise SystemExit(f"No video files found in: {clips_dir}")

    scorer = _build_auto_onnx_scorer(
        onnx_path=Path(args.onnx),
        model_version=args.model_version,
        cfg_path=Path(args.config),
        threshold=args.threshold,
        uncertain_low=args.uncertain_low,
        uncertain_high=args.uncertain_high,
    )

    records: List[Dict[str, Any]] = []
    private_rows: List[Dict[str, Any]] = []
    for clip_path in clip_paths:
        clip_hash = hashlib.sha256(str(clip_path).encode("utf-8")).hexdigest()[:16]
        try:
            out = scorer(clip_path)
            rec = {"status": out["status"], "prob": out["prob"]}
            verdict = out["verdict"]
        except Exception:
            rec = {"status": "error", "prob": None}
            verdict = "error"
        records.append(rec)
        private_rows.append(
            {
                "clip_hash": clip_hash,
                "filename": clip_path.name,
                "status": rec["status"],
                "prob": "" if rec["prob"] is None else round(float(rec["prob"]), 6),
                "verdict": verdict,
            }
        )

    summary = summarize_authentic_cohort(
        records=records,
        threshold=args.threshold,
        uncertain_low=args.uncertain_low,
        uncertain_high=args.uncertain_high,
    )
    summary["model_version"] = args.model_version
    summary["onnx_filename"] = Path(args.onnx).name

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.private_csv_out:
        csv_path = Path(args.private_csv_out)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=["clip_hash", "filename", "status", "prob", "verdict"])
            writer.writeheader()
            writer.writerows(private_rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
