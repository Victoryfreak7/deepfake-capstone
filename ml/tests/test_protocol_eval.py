from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ml.src.evaluation.metrics import (
    bootstrap_stratified_ci,
    compute_pr_auc,
    compute_system_level_report,
    infer_manipulation_type,
    select_threshold_for_target_recall,
)
from ml.src.evaluation.protocol_eval import (
    build_release_manifest,
    check_or_create_external_lock,
    format_protocol_comparison_md,
    verify_manifest_hashes,
)
from scripts.eval_authentic_cohort import summarize_authentic_cohort


def test_compute_pr_auc_normal_single_class_and_empty() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert compute_pr_auc(y, p) == pytest.approx(1.0)
    assert compute_pr_auc(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3])) == 0.0
    assert compute_pr_auc(np.array([]), np.array([])) == 0.0


def test_select_threshold_for_target_recall_picks_highest_exact() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.45, 0.7, 0.5, 0.6, 0.8, 0.9])
    # Highest threshold keeping >= 0.75 fake recall (3/4 fakes) is 0.6 (catches 0.6, 0.8, 0.9; 1 FP at 0.7).
    res = select_threshold_for_target_recall(y, p, target_recall=0.75)
    assert res["target_met"] is True
    assert res["threshold"] == pytest.approx(0.6)
    assert res["achieved_recall"] == pytest.approx(0.75)
    assert res["achieved_fpr"] == pytest.approx(0.25)
    assert res["achieved_specificity"] == pytest.approx(0.75)

    # Empty / single-class fallback
    empty_res = select_threshold_for_target_recall(np.array([]), np.array([]), target_recall=0.95)
    assert empty_res["target_met"] is False
    assert empty_res["threshold"] == 0.5


def test_bootstrap_stratified_ci_deterministic_and_bounded() -> None:
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0.05, 0.15, 0.25, 0.4, 0.55, 0.45, 0.65, 0.75, 0.85, 0.95])
    ci_a = bootstrap_stratified_ci(y, p, threshold=0.5, n_resamples=200, seed=42)
    ci_b = bootstrap_stratified_ci(y, p, threshold=0.5, n_resamples=200, seed=42)
    assert ci_a == ci_b
    for key in ("roc_auc", "pr_auc", "f1", "specificity", "fpr", "recall", "accuracy"):
        entry = ci_a[key]
        assert entry["low"] <= entry["point"] <= entry["high"]
        assert entry["n_resamples"] == 200
        assert entry["ci"] == 0.95

    assert bootstrap_stratified_ci(np.array([1, 1]), np.array([0.8, 0.9]), n_resamples=50) == {}


def test_infer_manipulation_type() -> None:
    assert infer_manipulation_type("/kaggle/input/ffpp/manipulated_sequences/Deepfakes/c23/001_002.mp4", 1) == "Deepfakes"
    assert infer_manipulation_type("/kaggle/input/ffpp/manipulated_sequences/Face2Face/c23/001_002.mp4", 1) == "Face2Face"
    assert infer_manipulation_type("/kaggle/input/celebdf/Celeb-synthesis/id0_id1_0001.mp4", 1) == "Celeb-synthesis"
    assert infer_manipulation_type("/kaggle/input/ffpp/original_sequences/youtube/c23/001.mp4", 0) == "original"
    assert infer_manipulation_type("/tmp/other/clip.mp4", 0) == "real"
    assert infer_manipulation_type("/tmp/other/clip.mp4", 1) == "fake"


def test_compute_system_level_report_preserves_coverage_and_breakdown() -> None:
    records = [
        {"label": 0, "status": "ok", "prob": 0.1, "manipulation_type": "original"},
        {"label": 0, "status": "ok", "prob": 0.2, "manipulation_type": "original"},
        {"label": 0, "status": "no_face", "prob": None, "manipulation_type": "original"},
        {"label": 1, "status": "ok", "prob": 0.8, "manipulation_type": "Deepfakes"},
        {"label": 1, "status": "ok", "prob": 0.4, "manipulation_type": "Face2Face"},
        {"label": 1, "status": "no_face", "prob": None, "manipulation_type": "Face2Face"},
        {"label": 1, "status": "error", "prob": None, "manipulation_type": "NeuralTextures"},
    ]
    rep = compute_system_level_report(
        records=records,
        threshold_f1=0.5,
        threshold_recall_target=0.4,
        target_recall=0.95,
        n_bootstrap=100,
        seed=42,
    )
    assert rep["metrics_scope"] == "conditional_on_scored_videos"
    assert rep["total_videos"] == 7
    assert rep["scored_videos"] == 4
    assert rep["no_face_count"] == 2
    assert rep["decode_error_count"] == 1
    assert rep["coverage_rate"] == pytest.approx(4 / 7)
    assert rep["no_face_rate"] == pytest.approx(2 / 7)
    assert rep["metrics_at_f1_threshold"]["roc_auc"] == pytest.approx(1.0)
    assert rep["metrics_at_f1_threshold"]["pr_auc"] == pytest.approx(1.0)
    assert rep["metrics_at_recall_target"]["recall"] == pytest.approx(1.0)
    assert rep["metrics_at_recall_target"]["fpr"] == pytest.approx(0.0)
    assert "Deepfakes" in rep["per_manipulation_type"]
    assert rep["per_manipulation_type"]["Face2Face"]["no_face_fake_videos"] == 1
    assert rep["per_manipulation_type"]["Face2Face"]["total_fake_videos"] == 2
    assert rep["per_manipulation_type"]["Face2Face"]["scored_fake_videos"] == 1


def test_release_manifest_hash_verification_and_external_lock(tmp_path: Path) -> None:
    cfg_p = tmp_path / "cfg.yaml"
    ckpt_p = tmp_path / "model.pt"
    onnx_p = tmp_path / "model.onnx"
    yunet_p = tmp_path / "yunet.onnx"
    cfg_p.write_text("seed: 42\n", encoding="utf-8")
    ckpt_p.write_bytes(b"ckpt-bytes")
    onnx_p.write_bytes(b"onnx-bytes")
    yunet_p.write_bytes(b"yunet-bytes")

    manifest = build_release_manifest(
        release_id="baseline-v3-test",
        config_path=cfg_p,
        checkpoint_path=ckpt_p,
        onnx_path=onnx_p,
        yunet_path=yunet_p,
        threshold_f1=0.5,
        threshold_recall_target=0.3,
        target_recall=0.95,
        val_summary={"coverage_rate": 0.98, "metrics_at_f1_threshold": {"roc_auc": 0.91}},
    )
    verify_manifest_hashes(manifest, cfg_p, ckpt_p, onnx_p, yunet_p)

    onnx_p.write_bytes(b"tampered-bytes")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_manifest_hashes(manifest, cfg_p, ckpt_p, onnx_p, yunet_p)

    lock_p = tmp_path / "celebdf_eval.lock.json"
    check_or_create_external_lock(lock_p, manifest, allow_rerun=False)
    with pytest.raises(RuntimeError, match="already exists"):
        check_or_create_external_lock(lock_p, manifest, allow_rerun=False)
    rerun = check_or_create_external_lock(lock_p, manifest, allow_rerun=True)
    assert rerun["rerun_override_used"] is True


def test_protocol_eval_cli_offline_sanitized_and_locked(tmp_path: Path) -> None:
    cfg_p = tmp_path / "proto.yaml"
    cfg_p.write_text(
        "preprocessing:\n  yunet_model_path: null\n",
        encoding="utf-8",
    )
    ckpt_p = tmp_path / "ckpt.pt"
    onnx_p = tmp_path / "model.onnx"
    ckpt_p.write_bytes(b"ckpt")
    onnx_p.write_bytes(b"onnx")

    val_jsonl = tmp_path / "val.jsonl"
    ext_jsonl = tmp_path / "ext.jsonl"
    val_rows = [
        {"video_id": "v1", "label": 0, "status": "ok", "prob": 0.1, "manipulation_type": "original"},
        {"video_id": "v2", "label": 0, "status": "ok", "prob": 0.25, "manipulation_type": "original"},
        {"video_id": "v3", "label": 0, "status": "no_face", "prob": None, "manipulation_type": "original"},
        {"video_id": "v4", "label": 1, "status": "ok", "prob": 0.85, "manipulation_type": "Deepfakes"},
        {"video_id": "v5", "label": 1, "status": "ok", "prob": 0.65, "manipulation_type": "FaceSwap"},
    ]
    ext_rows = [
        {"video_id": "e1", "label": 0, "status": "ok", "prob": 0.2, "manipulation_type": "Celeb-real"},
        {"video_id": "e2", "label": 0, "status": "ok", "prob": 0.7, "manipulation_type": "YouTube-real"},
        {"video_id": "e3", "label": 1, "status": "ok", "prob": 0.75, "manipulation_type": "Celeb-synthesis"},
        {"video_id": "e4", "label": 1, "status": "no_face", "prob": None, "manipulation_type": "Celeb-synthesis"},
    ]
    val_jsonl.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
    ext_jsonl.write_text("\n".join(json.dumps(r) for r in ext_rows) + "\n", encoding="utf-8")

    results_dir = tmp_path / "results"
    private_val = tmp_path / "private" / "val_pred.jsonl"
    private_ext = tmp_path / "private" / "ext_pred.jsonl"

    base_cmd = [
        sys.executable,
        "-m",
        "ml.src.evaluation.protocol_eval",
        "--config",
        str(cfg_p),
        "--checkpoint",
        str(ckpt_p),
        "--onnx",
        str(onnx_p),
        "--results-dir",
        str(results_dir),
        "--n-bootstrap",
        "100",
    ]
    subprocess.run(
        base_cmd + ["--stage", "freeze-val", "--predictions-jsonl", str(val_jsonl), "--private-predictions-out", str(private_val)],
        check=True,
    )
    subprocess.run(
        base_cmd + ["--stage", "external-once", "--predictions-jsonl", str(ext_jsonl), "--private-predictions-out", str(private_ext)],
        check=True,
    )

    agg_text = (results_dir / "protocol_v1_aggregate.json").read_text(encoding="utf-8")
    md_text = (results_dir / "protocol_v1_report.md").read_text(encoding="utf-8")
    assert "/Users/" not in agg_text and "/kaggle/" not in agg_text
    assert "/Users/" not in md_text and "/kaggle/" not in md_text
    assert "Celeb-synthesis" in md_text
    assert "FF++ Validation" in md_text and "Celeb-DF v2" in md_text

    # Verify Markdown helper works directly
    agg = json.loads(agg_text)
    assert "ROC-AUC (95% CI)" in format_protocol_comparison_md(
        agg["release_manifest"], agg["ffpp_validation"], agg["celebdf_external_once"]
    )

    # Second external-once run must fail due to lock file
    second = subprocess.run(
        base_cmd + ["--stage", "external-once", "--predictions-jsonl", str(ext_jsonl), "--private-predictions-out", str(private_ext)],
        capture_output=True,
        text=True,
    )
    assert second.returncode != 0
    assert "already exists" in second.stderr


def test_summarize_authentic_cohort_rates_and_sanitization() -> None:
    records = [
        {"status": "ok", "prob": 0.10},
        {"status": "ok", "prob": 0.45},  # uncertain, below thr=0.5
        {"status": "ok", "prob": 0.55},  # uncertain, >= thr=0.5
        {"status": "ok", "prob": 0.90},  # FP outside uncertain
        {"status": "no_face", "prob": None},
        {"status": "error", "prob": None},
    ]
    summary = summarize_authentic_cohort(records, threshold=0.5, uncertain_low=0.35, uncertain_high=0.65)
    assert summary["report_type"] == "authentic_footage_sanity_check_not_benchmark"
    assert summary["total_clips"] == 6
    assert summary["scored_clips"] == 4
    assert summary["no_face_clips"] == 1
    assert summary["error_clips"] == 1
    assert summary["uncertain_count"] == 2
    assert summary["abstention_count"] == 4
    assert summary["abstention_rate"] == pytest.approx(4 / 6, abs=1e-4)
    assert summary["false_positive_count"] == 2
    assert summary["false_positive_outside_uncertain_count"] == 1
    assert summary["false_positive_rate_conditional_on_scored"] == pytest.approx(0.5)
    assert summary["false_positive_rate_overall"] == pytest.approx(2 / 6, abs=1e-4)
    raw = json.dumps(summary)
    assert "/Users/" not in raw and "filename" not in raw
