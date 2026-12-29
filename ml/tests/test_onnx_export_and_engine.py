from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from ml.src.config import ModelConfig, load_config
from ml.src.data.face_detection import FaceBox, HaarFaceDetector
from ml.src.inference.engine import (
    ONNXDeepfakeEngine,
    aggregate_clip_scores,
    evaluate_clip_aggregation_on_validation,
)
from ml.src.inference.export_onnx import export_and_benchmark
from ml.src.models.vtt_detector import DualStreamVTT


def _write_video(path: Path, num_frames: int = 24, size: tuple[int, int] = (96, 96)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, size)
    for i in range(num_frames):
        frame = np.full((size[1], size[0], 3), (i * 8) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


class _StubFaceDetector(HaarFaceDetector):
    def __init__(self) -> None:
        pass

    def detect_largest_face(self, frame_bgr: np.ndarray) -> Optional[FaceBox]:
        return FaceBox(x=12, y=12, w=48, h=48)


def test_onnx_export_parity_quantization_and_engine(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml")
    cfg.model = ModelConfig(
        mode="fused",
        appearance_backbone="patch_vit",
        pretrained_appearance=False,
        embed_dim=32,
        patch_size=16,
        spatial_depth=1,
        temporal_depth=1,
        num_heads=2,
    )
    cfg.preprocessing.num_frames = 16
    cfg.preprocessing.image_size = 64

    model = DualStreamVTT(cfg.model, image_size=64, num_frames=16)
    ckpt = tmp_path / "tiny_vtt.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": cfg.model.__dict__,
            "image_size": 64,
            "num_frames": 16,
        },
        ckpt,
    )

    fp32 = tmp_path / "tiny.onnx"
    int8 = tmp_path / "tiny.int8.onnx"
    bench = tmp_path / "bench.json"

    report = export_and_benchmark(ckpt, cfg, fp32, int8, bench, runs=2)
    assert report["parity_passed"] is True
    assert fp32.exists() and int8.exists() and bench.exists()

    blank_vid = tmp_path / "no_face.mp4"
    _write_video(blank_vid, num_frames=20)
    engine_no_face = ONNXDeepfakeEngine(fp32, model_version="test-v1", num_frames=16, stride=8, image_size=64)
    res_nf = engine_no_face.predict_video(blank_vid)
    assert res_nf["status"] == "no_face"
    assert res_nf["verdict"] == "no_face"
    assert res_nf["probability"] is None
    assert res_nf["segments"] == []

    face_vid = tmp_path / "with_face.mp4"
    _write_video(face_vid, num_frames=24)
    engine_face = ONNXDeepfakeEngine(
        fp32,
        model_version="test-v1",
        num_frames=16,
        stride=8,
        image_size=64,
        detector=_StubFaceDetector(),
    )
    res_ok = engine_face.predict_video(face_vid)
    assert res_ok["status"] == "ok"
    assert res_ok["verdict"] in {"likely_manipulated", "uncertain", "likely_authentic"}
    assert 0.0 <= float(res_ok["probability"]) <= 1.0
    assert "appearance" in res_ok["stream_scores"] and "motion" in res_ok["stream_scores"]
    assert len(res_ok["segments"]) >= 2
    assert res_ok["segments"][0]["end_sec"] > res_ok["segments"][0]["start_sec"]


def test_clip_aggregation_and_val_comparison() -> None:
    assert abs(aggregate_clip_scores([0.1, 0.2, 0.8, 0.9], method="top_k_mean", top_k_fraction=0.25) - 0.9) < 1e-6
    val_eval = evaluate_clip_aggregation_on_validation(
        clip_scores_by_video={"v0": [0.1, 0.2], "v1": [0.2, 0.9]},
        labels_by_video={"v0": 0, "v1": 1},
    )
    assert val_eval["top_k_mean"]["roc_auc"] == 1.0


def test_engine_supports_single_stream_baseline_onnx(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    # Build a minimal pure-Python single-stream ONNX: appearance [B, T, C, H, W] -> (video_probs [B], frame_logits [B, T])
    x = helper.make_tensor_value_info("appearance", TensorProto.FLOAT, ["batch", 16, 3, 64, 64])
    video_probs = helper.make_tensor_value_info("video_probs", TensorProto.FLOAT, ["batch"])
    frame_logits = helper.make_tensor_value_info("frame_logits", TensorProto.FLOAT, ["batch", 16])
    axes_chw = helper.make_tensor("axes_chw", TensorProto.INT64, [3], [2, 3, 4])
    n_mean = helper.make_node("ReduceMean", ["appearance", "axes_chw"], ["frame_logits"], keepdims=0)
    n_sig = helper.make_node("Sigmoid", ["frame_logits"], ["frame_probs"])
    axis_t = helper.make_tensor("axis_t", TensorProto.INT64, [1], [1])
    n_vprob = helper.make_node("ReduceMean", ["frame_probs", "axis_t"], ["video_probs"], keepdims=0)
    graph = helper.make_graph([n_mean, n_sig, n_vprob], "tiny_baseline", [x], [video_probs, frame_logits], [axes_chw, axis_t])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx_path = tmp_path / "tiny_baseline.onnx"
    onnx.save(model, str(onnx_path))

    face_vid = tmp_path / "with_face_base.mp4"
    _write_video(face_vid, num_frames=24)
    engine = ONNXDeepfakeEngine(
        onnx_path,
        model_version="baseline-test",
        num_frames=16,
        stride=8,
        image_size=64,
        threshold=0.64,
        detector=_StubFaceDetector(),
    )
    assert engine.is_single_stream is True
    res = engine.predict_video(face_vid, batch_size=2)
    assert res["status"] == "ok"
    assert res["stream_scores"]["motion"] is None
    assert res["stream_scores"]["appearance"] == res["probability"]
    assert res["metadata"]["schema"] == "single_stream_baseline"
    assert len(res["segments"]) >= 2
    assert "motion_score" not in res["segments"][0]


def test_engine_imports_without_training_dependencies() -> None:
    code = (
        "import sys; "
        "[sys.modules.__setitem__(m, None) for m in "
        "('torch','torchvision','timm','sklearn','matplotlib','scipy')]; "
        "from ml.src.inference.engine import ONNXDeepfakeEngine; "
        "print('ISOLATION_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ISOLATION_OK" in proc.stdout
