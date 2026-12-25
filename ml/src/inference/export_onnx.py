from __future__ import annotations

import argparse
import json
import platform
import resource
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from ml.src.config import AppMLConfig, ModelConfig, load_config
from ml.src.evaluation.metrics import compute_classification_metrics, logits_to_probs
from ml.src.models.vtt_detector import DualStreamVTT


def export_vtt_to_onnx(
    model: DualStreamVTT,
    onnx_path: Path,
    num_frames: int = 16,
    image_size: int = 224,
    opset: int = 17,
    atol: float = 1e-4,
) -> Dict[str, object]:
    model_cpu = model.to("cpu").eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_app = torch.randn(2, num_frames, 3, image_size, image_size, dtype=torch.float32)
    dummy_res = torch.randn(2, num_frames, 3, image_size, image_size, dtype=torch.float32)

    with torch.no_grad():
        pt_out = model_cpu(dummy_app, dummy_res)

    torch.onnx.export(
        model_cpu,
        (dummy_app, dummy_res),
        str(onnx_path),
        input_names=["appearance", "residual"],
        output_names=["logits", "appearance_logits", "motion_logits", "fusion_weights"],
        dynamic_axes={
            "appearance": {0: "batch_size"},
            "residual": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "appearance_logits": {0: "batch_size"},
            "motion_logits": {0: "batch_size"},
            "fusion_weights": {0: "batch_size"},
        },
        opset_version=opset,
        dynamo=False,
    )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_out = session.run(
        None,
        {"appearance": dummy_app.numpy(), "residual": dummy_res.numpy()},
    )

    max_diff = max(
        float(np.max(np.abs(pt_t.numpy() - ort_t)))
        for pt_t, ort_t in zip(pt_out, ort_out)
    )
    parity_ok = max_diff <= atol
    if not parity_ok:
        raise AssertionError(f"ONNX parity check failed: max_abs_diff={max_diff} > atol={atol}")

    return {
        "onnx_path": str(onnx_path),
        "fp32_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 4),
        "parity_max_abs_diff": max_diff,
        "parity_atol": atol,
        "parity_passed": parity_ok,
    }


def quantize_onnx_int8(fp32_path: Path, int8_path: Path) -> Dict[str, object]:
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    return {
        "int8_path": str(int8_path),
        "int8_size_mb": round(int8_path.stat().st_size / (1024 * 1024), 4),
    }


def benchmark_onnx_session(
    onnx_path: Path,
    num_frames: int = 16,
    image_size: int = 224,
    runs: int = 50,
    clip_counts: Tuple[int, int] = (2, 4),  # e.g. ~5s (2 clips) vs ~15s (4 clips)
) -> Dict[str, object]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    rng = np.random.default_rng(42)
    results: Dict[str, Dict[str, float]] = {}

    for label, batch_clips in (("5s_clip_batch", clip_counts[0]), ("15s_clip_batch", clip_counts[1])):
        app = rng.standard_normal((batch_clips, num_frames, 3, image_size, image_size), dtype=np.float32)
        res = rng.standard_normal((batch_clips, num_frames, 3, image_size, image_size), dtype=np.float32)

        # Warmup
        for _ in range(3):
            session.run(None, {"appearance": app, "residual": res})

        latencies_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            session.run(None, {"appearance": app, "residual": res})
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.array(latencies_ms, dtype=np.float64)
        results[label] = {
            "runs": runs,
            "batch_clips": batch_clips,
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
        }

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_ram_mb = rss_raw / (1024 * 1024) if platform.system() == "Darwin" else rss_raw / 1024.0
    return {
        "hardware": f"{platform.system()} {platform.machine()} ({platform.processor() or 'cpu'})",
        "peak_rss_mb": round(peak_ram_mb, 2),
        "profiles": results,
    }


def export_and_benchmark(
    checkpoint_path: Path,
    cfg: AppMLConfig,
    fp32_out: Path,
    int8_out: Path,
    benchmark_out: Path,
    runs: int = 50,
    val_npz: Optional[Path] = None,
) -> Dict[str, object]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    raw_mcfg = ckpt.get("model_config") or cfg.model.__dict__
    mcfg = ModelConfig(**{k: v for k, v in raw_mcfg.items() if k in ModelConfig.__dataclass_fields__})
    num_frames = int(ckpt.get("num_frames", cfg.preprocessing.num_frames))
    image_size = int(ckpt.get("image_size", cfg.preprocessing.image_size))

    model = DualStreamVTT(mcfg, image_size=image_size, num_frames=num_frames)
    model.load_state_dict(ckpt["model_state_dict"])

    fp32_info = export_vtt_to_onnx(
        model=model,
        onnx_path=fp32_out,
        num_frames=num_frames,
        image_size=image_size,
        opset=cfg.inference.onnx_opset,
        atol=cfg.inference.onnx_parity_atol,
    )
    int8_info = quantize_onnx_int8(fp32_out, int8_out)
    fp32_bench = benchmark_onnx_session(fp32_out, num_frames=num_frames, image_size=image_size, runs=runs)
    int8_bench = benchmark_onnx_session(int8_out, num_frames=num_frames, image_size=image_size, runs=runs)

    auc_change: Optional[Dict[str, float]] = None
    if val_npz and val_npz.exists():
        data = np.load(val_npz)
        app_v, res_v, y_v = data["appearance"], data["residual"], data["labels"]
        s_fp32 = ort.InferenceSession(str(fp32_out), providers=["CPUExecutionProvider"])
        s_int8 = ort.InferenceSession(str(int8_out), providers=["CPUExecutionProvider"])
        p_fp32 = logits_to_probs(s_fp32.run(None, {"appearance": app_v, "residual": res_v})[0])
        p_int8 = logits_to_probs(s_int8.run(None, {"appearance": app_v, "residual": res_v})[0])
        auc_fp32 = compute_classification_metrics(y_v, p_fp32).roc_auc
        auc_int8 = compute_classification_metrics(y_v, p_int8).roc_auc
        auc_change = {
            "fp32_auc": round(auc_fp32, 4),
            "int8_auc": round(auc_int8, 4),
            "delta_auc": round(auc_int8 - auc_fp32, 4),
        }

    report: Dict[str, object] = {
        **fp32_info,
        **int8_info,
        "hardware": fp32_bench["hardware"],
        "fp32_benchmark": fp32_bench,
        "int8_benchmark": int8_bench,
        "auc_comparison": auc_change,
    }
    benchmark_out.parent.mkdir(parents=True, exist_ok=True)
    benchmark_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VTT to ONNX, quantize INT8, and benchmark CPU latency")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--fp32-out", type=str, default="artifacts/vtt_detector.onnx")
    parser.add_argument("--int8-out", type=str, default="artifacts/vtt_detector.int8.onnx")
    parser.add_argument("--benchmark-out", type=str, default="ml/results/onnx_benchmark.json")
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = export_and_benchmark(
        checkpoint_path=Path(args.checkpoint),
        cfg=cfg,
        fp32_out=Path(args.fp32_out),
        int8_out=Path(args.int8_out),
        benchmark_out=Path(args.benchmark_out),
        runs=args.runs,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
