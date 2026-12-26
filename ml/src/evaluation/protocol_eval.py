#!/usr/bin/env python3
"""
Protocol v1 frozen system-level evaluator (FF++ validation -> single untouched Celeb-DF v2 test).

Stages:
  - freeze-val: score FF++ validation split with exported ONNX (or precomputed JSONL),
                select threshold_f1 and threshold_recall_95 strictly on validation,
                and write release_manifest.json locking all artifact SHA-256 hashes.
  - external-once: verify release_manifest.json SHA-256 hashes, enforce a hard one-shot
                   Celeb-DF lock file, score Celeb-DF v2 once, save per-video predictions
                   privately outside Git, and write sanitized aggregate JSON + report table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ml.src.config import load_config
from ml.src.data.make_splits import ManifestRow, load_manifest
from ml.src.evaluation.metrics import (
    compute_system_level_report,
    infer_manipulation_type,
    select_optimal_threshold,
    select_threshold_for_target_recall,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def _load_predictions_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            records.append(
                {
                    "video_id": str(item.get("video_id", "")),
                    "label": int(item["label"]),
                    "status": str(item["status"]),
                    "prob": None if item.get("prob") is None else float(item["prob"]),
                    "manipulation_type": str(item.get("manipulation_type") or ("real" if int(item["label"]) == 0 else "fake")),
                }
            )
    return records


def _write_private_predictions_jsonl(records: Sequence[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec) + "\n")


def _score_rows_with_onnx(
    rows: Sequence[ManifestRow],
    onnx_path: Path,
    model_version: str,
    cfg_path: Path,
) -> List[Dict[str, Any]]:
    import onnxruntime as ort

    from ml.src.data.face_detection import build_face_detector
    from ml.src.data.preprocessing import apply_imagenet_norm, extract_overlapping_clips
    from ml.src.inference.engine import ONNXDeepfakeEngine, aggregate_clip_scores

    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found at: {onnx_path}")

    cfg = load_config(cfg_path)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    probe_session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in probe_session.get_inputs()]

    if "appearance" in input_names and "residual" in input_names:
        del probe_session
        engine = ONNXDeepfakeEngine(
            onnx_path=onnx_path,
            model_version=model_version,
            num_frames=cfg.preprocessing.num_frames,
            stride=cfg.preprocessing.clip_stride,
            image_size=cfg.preprocessing.image_size,
            face_margin=cfg.preprocessing.face_margin,
            min_face_size=cfg.preprocessing.min_face_size,
            min_detected_frames=cfg.preprocessing.min_detected_frames,
            face_detector=cfg.preprocessing.face_detector,
            yunet_model_path=cfg.preprocessing.yunet_model_path,
            face_score_threshold=cfg.preprocessing.face_score_threshold,
            clip_aggregation=cfg.inference.clip_aggregation,
            top_k_fraction=cfg.inference.top_k_fraction,
        )

        def _predict_one(video_path: str) -> tuple[str, Optional[float]]:
            res = engine.predict_video(video_path)
            if res.get("status") == "no_face":
                return "no_face", None
            return "ok", float(res.get("probability") or 0.0)

    elif input_names == ["appearance"]:
        detector = build_face_detector(
            cfg.preprocessing.face_detector,
            min_face_size=cfg.preprocessing.min_face_size,
            yunet_model_path=cfg.preprocessing.yunet_model_path,
            score_threshold=cfg.preprocessing.face_score_threshold,
        )

        def _predict_one(video_path: str) -> tuple[str, Optional[float]]:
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
                return "no_face", None
            app_batch = np.stack(
                [np.transpose(apply_imagenet_norm(c.appearance), (0, 3, 1, 2)) for c in valid],
                axis=0,
            ).astype(np.float32)
            probs = np.asarray(probe_session.run(None, {"appearance": app_batch})[0], dtype=np.float64).reshape(-1)
            video_prob = aggregate_clip_scores(
                probs.tolist(),
                method=cfg.inference.clip_aggregation,
                top_k_fraction=cfg.inference.top_k_fraction,
            )
            return "ok", float(video_prob)

    else:
        raise ValueError(
            f"Unsupported ONNX input signature {input_names}; expected ['appearance', 'residual'] (VTT) or ['appearance'] (baseline)."
        )

    records: List[Dict[str, Any]] = []
    for row in rows:
        digest_id = hashlib.sha256(row.video_path.encode("utf-8")).hexdigest()[:16]
        manip = infer_manipulation_type(row.video_path, row.label)
        try:
            status, prob = _predict_one(row.video_path)
        except Exception:
            status = "error"
            prob = None
        records.append(
            {
                "video_id": digest_id,
                "label": int(row.label),
                "status": status,
                "prob": prob,
                "manipulation_type": manip,
            }
        )
    return records


def build_release_manifest(
    release_id: str,
    config_path: Path,
    checkpoint_path: Path,
    onnx_path: Path,
    yunet_path: Optional[Path],
    threshold_f1: float,
    threshold_recall_target: float,
    target_recall: float,
    val_summary: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "protocol_version": "evaluation_protocol_v1",
        "release_id": release_id,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _current_git_commit(),
        "config_filename": config_path.name,
        "config_sha256": sha256_file(config_path),
        "checkpoint_filename": checkpoint_path.name,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "onnx_filename": onnx_path.name,
        "onnx_sha256": sha256_file(onnx_path),
        "yunet_filename": yunet_path.name if yunet_path else None,
        "yunet_sha256": sha256_file(yunet_path) if (yunet_path and yunet_path.exists()) else None,
        "selection_metric": "ffpp_val_roc_auc",
        "target_recall": float(target_recall),
        "threshold_f1": float(threshold_f1),
        "threshold_recall_target": float(threshold_recall_target),
        "ffpp_val_coverage_rate": val_summary.get("coverage_rate"),
        "ffpp_val_roc_auc": (val_summary.get("metrics_at_f1_threshold") or {}).get("roc_auc"),
    }


def verify_manifest_hashes(
    manifest: Dict[str, Any],
    config_path: Path,
    checkpoint_path: Path,
    onnx_path: Path,
    yunet_path: Optional[Path] = None,
) -> None:
    checks = [
        ("config_sha256", config_path),
        ("checkpoint_sha256", checkpoint_path),
        ("onnx_sha256", onnx_path),
    ]
    if manifest.get("yunet_sha256") and yunet_path is not None:
        checks.append(("yunet_sha256", yunet_path))
    for key, p in checks:
        if not p.is_file():
            raise FileNotFoundError(f"Locked artifact missing for {key}: {p}")
        actual = sha256_file(p)
        expected = str(manifest.get(key) or "")
        if actual != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {key} ({p.name}): expected {expected[:12]}..., got {actual[:12]}..."
            )


def check_or_create_external_lock(
    lock_path: Path,
    manifest: Dict[str, Any],
    allow_rerun: bool = False,
) -> Dict[str, Any]:
    """Enforce single-shot external evaluation against Celeb-DF v2."""
    if lock_path.exists() and not allow_rerun:
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        raise RuntimeError(
            f"External evaluation lock already exists at {lock_path} "
            f"(release_id={existing.get('release_id')}, executed_at={existing.get('executed_at_utc')}). "
            "Refusing to re-run Celeb-DF v2 to prevent test-set peeking. "
            "Pass --allow-rerun-override only for a separately documented audit."
        )
    lock_payload = {
        "protocol_version": "evaluation_protocol_v1",
        "release_id": manifest.get("release_id"),
        "onnx_sha256": manifest.get("onnx_sha256"),
        "checkpoint_sha256": manifest.get("checkpoint_sha256"),
        "threshold_f1": manifest.get("threshold_f1"),
        "threshold_recall_target": manifest.get("threshold_recall_target"),
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "rerun_override_used": bool(allow_rerun),
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
    return lock_payload


def _fmt_ci(ci_map: Dict[str, Any], key: str) -> str:
    entry = ci_map.get(key)
    if not isinstance(entry, dict):
        return "n/a"
    return f"{entry['point']:.4f} [{entry['low']:.4f}, {entry['high']:.4f}]"


def format_protocol_comparison_md(
    release_manifest: Dict[str, Any],
    ffpp_val: Dict[str, Any],
    celebdf_test: Dict[str, Any],
) -> str:
    v_f1 = ffpp_val.get("metrics_at_f1_threshold") or {}
    c_f1 = celebdf_test.get("metrics_at_f1_threshold") or {}
    v_rec = ffpp_val.get("metrics_at_recall_target") or {}
    c_rec = celebdf_test.get("metrics_at_recall_target") or {}
    v_ci = ffpp_val.get("bootstrap_95_ci_at_f1_threshold") or {}
    c_ci = celebdf_test.get("bootstrap_95_ci_at_f1_threshold") or {}

    delta_roc = float(c_f1.get("roc_auc", 0.0)) - float(v_f1.get("roc_auc", 0.0))
    delta_pr = float(c_f1.get("pr_auc", 0.0)) - float(v_f1.get("pr_auc", 0.0))
    target_pct = int(round(float(release_manifest.get("target_recall", 0.95)) * 100))

    lines = [
        "# Protocol v1 Evaluation Report: FF++ Validation vs Untouched Celeb-DF v2",
        "",
        f"- **Release ID:** `{release_manifest.get('release_id')}`",
        f"- **Git Commit:** `{release_manifest.get('git_commit')}`",
        f"- **ONNX SHA-256:** `{release_manifest.get('onnx_sha256')}`",
        f"- **Threshold (val F1):** `{release_manifest.get('threshold_f1')}` | **Threshold (val ≥{target_pct}% fake recall):** `{release_manifest.get('threshold_recall_target')}`",
        "- **Scope:** Classification metrics are **conditional on scored videos**; coverage and `no_face` counts are reported explicitly.",
        "",
        "| Metric | FF++ Validation | Celeb-DF v2 (Untouched Once) | Delta (Ext - Val) |",
        "|---|---:|---:|---:|",
        f"| Total / Scored Videos | {ffpp_val['total_videos']} / {ffpp_val['scored_videos']} | {celebdf_test['total_videos']} / {celebdf_test['scored_videos']} | — |",
        f"| Coverage / `no_face` Rate | {ffpp_val['coverage_rate']:.4f} / {ffpp_val['no_face_rate']:.4f} | {celebdf_test['coverage_rate']:.4f} / {celebdf_test['no_face_rate']:.4f} | — |",
        f"| ROC-AUC (95% CI) | {_fmt_ci(v_ci, 'roc_auc')} | {_fmt_ci(c_ci, 'roc_auc')} | {delta_roc:+.4f} |",
        f"| PR-AUC (95% CI) | {_fmt_ci(v_ci, 'pr_auc')} | {_fmt_ci(c_ci, 'pr_auc')} | {delta_pr:+.4f} |",
        f"| F1 @ val-F1 thr | {v_f1.get('f1', 0.0):.4f} | {c_f1.get('f1', 0.0):.4f} | {float(c_f1.get('f1', 0.0)) - float(v_f1.get('f1', 0.0)):+.4f} |",
        f"| Confusion Matrix @ val-F1 thr | `{v_f1.get('confusion_matrix')}` | `{c_f1.get('confusion_matrix')}` | — |",
        f"| FPR @ val ≥{target_pct}% recall thr | {v_rec.get('fpr', 0.0):.4f} | {c_rec.get('fpr', 0.0):.4f} | {float(c_rec.get('fpr', 0.0)) - float(v_rec.get('fpr', 0.0)):+.4f} |",
        f"| Recall @ val ≥{target_pct}% recall thr | {v_rec.get('recall', 0.0):.4f} | {c_rec.get('recall', 0.0):.4f} | {float(c_rec.get('recall', 0.0)) - float(v_rec.get('recall', 0.0)):+.4f} |",
        f"| Confusion Matrix @ val ≥{target_pct}% recall thr | `{v_rec.get('confusion_matrix')}` | `{c_rec.get('confusion_matrix')}` | — |",
        "",
        "## Per-Manipulation Breakdown (Conditional on Scored Videos)",
        "",
        "| Split | Manipulation | Scored / Total Fake | `no_face` | ROC-AUC | PR-AUC | Recall @ val-F1 thr |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split_label, rep in (("FF++ val", ffpp_val), ("Celeb-DF v2", celebdf_test)):
        for mtype, stats in (rep.get("per_manipulation_type") or {}).items():
            auc_s = "n/a" if stats["roc_auc"] is None else f"{stats['roc_auc']:.4f}"
            pr_s = "n/a" if stats["pr_auc"] is None else f"{stats['pr_auc']:.4f}"
            rec_s = "n/a" if stats["recall_at_f1_thr"] is None else f"{stats['recall_at_f1_thr']:.4f}"
            lines.append(
                f"| {split_label} | `{mtype}` | {stats['scored_fake_videos']} / {stats['total_fake_videos']} | "
                f"{stats['no_face_fake_videos']} | {auc_s} | {pr_s} | {rec_s} |"
            )

    lines.extend(
        [
            "",
            "The FF++ validation → Celeb-DF v2 shift is a primary result reflecting cross-dataset generalization limits.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen Protocol v1 evaluator (FF++ val -> single Celeb-DF test)")
    parser.add_argument("--stage", choices=["freeze-val", "external-once"], required=True)
    parser.add_argument("--config", type=str, default="configs/protocol_v1_ffpp_celebdf.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--release-id", type=str, default="baseline-v3-ffpp-celebdf")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="ml/results_protocol_v1")
    parser.add_argument("--private-predictions-out", type=str, default="artifacts/private_eval/predictions.jsonl")
    parser.add_argument("--predictions-jsonl", type=str, default=None, help="Optional precomputed JSONL (testing/audit)")
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-rerun-override", action="store_true")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = Path(args.manifest or cfg.paths.manifest_path)
    ckpt_path = Path(args.checkpoint)
    onnx_path = Path(args.onnx)
    yunet_path = Path(cfg.preprocessing.yunet_model_path) if cfg.preprocessing.yunet_model_path else None

    if args.stage == "freeze-val":
        if args.predictions_jsonl:
            records = _load_predictions_jsonl(Path(args.predictions_jsonl))
        else:
            rows = [r for r in load_manifest(manifest_file) if r.dataset == "faceforensics" and r.split == "val"]
            if not rows:
                raise SystemExit("No FF++ validation rows found in manifest.")
            records = _score_rows_with_onnx(rows, onnx_path, args.release_id, cfg_path)

        scored = [r for r in records if r["status"] == "ok" and r["prob"] is not None]
        y_val = np.array([int(r["label"]) for r in scored], dtype=np.int32)
        p_val = np.array([float(r["prob"]) for r in scored], dtype=np.float64)
        thr_f1 = select_optimal_threshold(y_val, p_val, criterion="f1")
        thr_rec_info = select_threshold_for_target_recall(y_val, p_val, target_recall=args.target_recall)
        thr_rec = float(thr_rec_info["threshold"])

        val_summary = compute_system_level_report(
            records=records,
            threshold_f1=thr_f1,
            threshold_recall_target=thr_rec,
            target_recall=args.target_recall,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
        release_manifest = build_release_manifest(
            release_id=args.release_id,
            config_path=cfg_path,
            checkpoint_path=ckpt_path,
            onnx_path=onnx_path,
            yunet_path=yunet_path,
            threshold_f1=thr_f1,
            threshold_recall_target=thr_rec,
            target_recall=args.target_recall,
            val_summary=val_summary,
        )
        _write_private_predictions_jsonl(records, Path(args.private_predictions_out))
        (results_dir / "ffpp_val_summary.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")
        (results_dir / "release_manifest.json").write_text(json.dumps(release_manifest, indent=2), encoding="utf-8")
        print(json.dumps(release_manifest, indent=2))
        return

    # Stage: external-once
    rel_path = results_dir / "release_manifest.json"
    val_path = results_dir / "ffpp_val_summary.json"
    if not rel_path.exists() or not val_path.exists():
        raise SystemExit("Run --stage freeze-val first to create release_manifest.json and ffpp_val_summary.json.")
    release_manifest = json.loads(rel_path.read_text(encoding="utf-8"))
    val_summary = json.loads(val_path.read_text(encoding="utf-8"))

    verify_manifest_hashes(release_manifest, cfg_path, ckpt_path, onnx_path, yunet_path)
    lock_path = results_dir / "celebdf_eval.lock.json"
    lock_payload = check_or_create_external_lock(lock_path, release_manifest, allow_rerun=args.allow_rerun_override)

    if args.predictions_jsonl:
        ext_records = _load_predictions_jsonl(Path(args.predictions_jsonl))
    else:
        ext_rows = [r for r in load_manifest(manifest_file) if r.dataset == "celebdf" and r.split == "test"]
        if not ext_rows:
            raise SystemExit("No Celeb-DF v2 test rows found in manifest.")
        ext_records = _score_rows_with_onnx(ext_rows, onnx_path, str(release_manifest["release_id"]), cfg_path)

    ext_summary = compute_system_level_report(
        records=ext_records,
        threshold_f1=float(release_manifest["threshold_f1"]),
        threshold_recall_target=float(release_manifest["threshold_recall_target"]),
        target_recall=float(release_manifest["target_recall"]),
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    _write_private_predictions_jsonl(ext_records, Path(args.private_predictions_out))

    aggregate = {
        "protocol_version": "evaluation_protocol_v1",
        "release_manifest": release_manifest,
        "external_lock": lock_payload,
        "ffpp_validation": val_summary,
        "celebdf_external_once": ext_summary,
    }
    report_md = format_protocol_comparison_md(release_manifest, val_summary, ext_summary)
    (results_dir / "protocol_v1_aggregate.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    (results_dir / "protocol_v1_report.md").write_text(report_md, encoding="utf-8")
    print(report_md)


if __name__ == "__main__":
    main()
