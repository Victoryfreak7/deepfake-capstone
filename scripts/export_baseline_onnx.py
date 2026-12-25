from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.src.config import AppMLConfig, load_config  # noqa: E402
from ml.src.evaluation.metrics import compute_classification_metrics  # noqa: E402
from ml.src.inference.export_onnx import quantize_onnx_int8  # noqa: E402
from ml.src.models.baseline import FrameEfficientNetBaseline  # noqa: E402


def _make_realistic_imagenet_batch(
    batch_size: int = 2,
    num_frames: int = 16,
    image_size: int = 224,
) -> torch.Tensor:
    """Create deterministic smooth ImageNet-normalized tensors for numerical ONNX parity."""
    y_grad = torch.linspace(0.1, 0.9, image_size, dtype=torch.float32).view(1, 1, 1, image_size, 1)
    x_grad = torch.linspace(0.1, 0.9, image_size, dtype=torch.float32).view(1, 1, 1, 1, image_size)
    t_mod = torch.linspace(0.0, 0.15, num_frames, dtype=torch.float32).view(1, num_frames, 1, 1, 1)
    b_mod = torch.linspace(0.0, 0.1, batch_size, dtype=torch.float32).view(batch_size, 1, 1, 1, 1)
    rgb_01 = torch.clamp(0.45 * y_grad + 0.45 * x_grad + t_mod - b_mod, 0.0, 1.0).expand(
        batch_size, num_frames, 3, image_size, image_size
    )
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1)
    return ((rgb_01 - mean) / std).contiguous()


def export_baseline_to_onnx(
    model: FrameEfficientNetBaseline,
    onnx_path: Path,
    num_frames: int = 16,
    image_size: int = 224,
    opset: int = 17,
    atol: float = 1e-4,
) -> Dict[str, object]:
    """Export FrameEfficientNetBaseline to FP32 ONNX and verify PyTorch-vs-ONNX parity."""
    model_cpu = model.to("cpu").eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_app = _make_realistic_imagenet_batch(batch_size=2, num_frames=num_frames, image_size=image_size)
    with torch.no_grad():
        pt_probs, pt_logits = model_cpu(dummy_app)

    torch.onnx.export(
        model_cpu,
        (dummy_app,),
        str(onnx_path),
        input_names=["appearance"],
        output_names=["video_probs", "frame_logits"],
        dynamic_axes={
            "appearance": {0: "batch_size"},
            "video_probs": {0: "batch_size"},
            "frame_logits": {0: "batch_size"},
        },
        opset_version=opset,
        dynamo=False,
    )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_probs, ort_logits = session.run(None, {"appearance": dummy_app.numpy()})

    prob_diff = float(np.max(np.abs(pt_probs.numpy() - ort_probs)))
    logit_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
    max_diff = max(prob_diff, logit_diff)
    parity_ok = max_diff <= atol
    if not parity_ok:
        raise AssertionError(
            f"Baseline ONNX parity check failed: prob_diff={prob_diff}, logit_diff={logit_diff} > atol={atol}"
        )

    return {
        "onnx_path": str(onnx_path),
        "fp32_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 4),
        "parity_max_abs_diff": max_diff,
        "prob_parity_max_abs_diff": prob_diff,
        "logit_parity_max_abs_diff": logit_diff,
        "parity_atol": atol,
        "parity_passed": parity_ok,
    }


def benchmark_baseline_onnx_session(
    onnx_path: Path,
    num_frames: int = 16,
    image_size: int = 224,
    runs: int = 50,
    clip_counts: Tuple[int, int] = (2, 4),
) -> Dict[str, object]:
    """Benchmark baseline ONNX Runtime CPU latency for ~5s and ~15s clip batches."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    results: Dict[str, Dict[str, float]] = {}
    for label, batch_clips in (("5s_clip_batch", clip_counts[0]), ("15s_clip_batch", clip_counts[1])):
        app = _make_realistic_imagenet_batch(
            batch_size=batch_clips,
            num_frames=num_frames,
            image_size=image_size,
        ).numpy()

        for _ in range(3):
            session.run(None, {"appearance": app})

        latencies_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            session.run(None, {"appearance": app})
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


def export_and_benchmark_baseline(
    checkpoint_path: Path,
    cfg: AppMLConfig,
    fp32_out: Path,
    int8_out: Path,
    benchmark_out: Path,
    runs: int = 50,
    val_npz: Optional[Path] = None,
) -> Dict[str, object]:
    """Export baseline PyTorch checkpoint to FP32 + INT8 ONNX, benchmark CPU latency, and write JSON."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = FrameEfficientNetBaseline(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    num_frames = int(ckpt.get("num_frames", cfg.preprocessing.num_frames))
    image_size = int(ckpt.get("image_size", cfg.preprocessing.image_size))

    fp32_info = export_baseline_to_onnx(
        model=model,
        onnx_path=fp32_out,
        num_frames=num_frames,
        image_size=image_size,
        opset=cfg.inference.onnx_opset,
        atol=cfg.inference.onnx_parity_atol,
    )
    int8_info = quantize_onnx_int8(fp32_out, int8_out)
    fp32_bench = benchmark_baseline_onnx_session(fp32_out, num_frames=num_frames, image_size=image_size, runs=runs)
    int8_bench = benchmark_baseline_onnx_session(int8_out, num_frames=num_frames, image_size=image_size, runs=runs)

    auc_change: Optional[Dict[str, float]] = None
    if val_npz and val_npz.exists():
        data = np.load(val_npz)
        app_v, y_v = data["appearance"].astype(np.float32), data["labels"]
        with torch.no_grad():
            pt_probs, _ = model(torch.from_numpy(app_v))
        s_fp32 = ort.InferenceSession(str(fp32_out), providers=["CPUExecutionProvider"])
        s_int8 = ort.InferenceSession(str(int8_out), providers=["CPUExecutionProvider"])
        p_fp32 = s_fp32.run(None, {"appearance": app_v})[0]
        p_int8 = s_int8.run(None, {"appearance": app_v})[0]
        auc_pt = compute_classification_metrics(y_v, pt_probs.numpy()).roc_auc
        auc_fp32 = compute_classification_metrics(y_v, p_fp32).roc_auc
        auc_int8 = compute_classification_metrics(y_v, p_int8).roc_auc
        auc_change = {
            "pytorch_auc": round(auc_pt, 4),
            "fp32_auc": round(auc_fp32, 4),
            "int8_auc": round(auc_int8, 4),
            "delta_fp32_vs_pytorch": round(auc_fp32 - auc_pt, 4),
            "delta_int8_vs_fp32": round(auc_int8 - auc_fp32, 4),
        }

    report: Dict[str, object] = {
        "model": "efficientnet_b0_frame_avg",
        "backbone": ckpt.get("backbone", cfg.model.baseline_backbone),
        "seed": ckpt.get("seed", cfg.training.seed),
        "checkpoint_path": str(checkpoint_path),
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
    parser = argparse.ArgumentParser(
        description="Export FrameEfficientNetBaseline to FP32/INT8 ONNX and benchmark CPU latency"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="ml/results_v2/checkpoints/baseline_efficientnet_b0.pt",
    )
    parser.add_argument("--fp32-out", type=str, default="artifacts/baseline_yunet.onnx")
    parser.add_argument("--int8-out", type=str, default="artifacts/baseline_yunet.int8.onnx")
    parser.add_argument("--benchmark-out", type=str, default="ml/results_v2/onnx_benchmark.json")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--val-npz", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = export_and_benchmark_baseline(
        checkpoint_path=Path(args.checkpoint),
        cfg=cfg,
        fp32_out=Path(args.fp32_out),
        int8_out=Path(args.int8_out),
        benchmark_out=Path(args.benchmark_out),
        runs=args.runs,
        val_npz=Path(args.val_npz) if args.val_npz else None,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
