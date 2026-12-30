#!/usr/bin/env python3
"""Export a timm still-image EfficientNet-B0 checkpoint to FP32 ONNX and verify parity."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_image_onnx(
    checkpoint_path: Path,
    onnx_out: Path,
    backbone: str = "efficientnet_b0",
    image_size: int = 224,
    atol: float = 1e-4,
    report_out: Path | None = None,
) -> dict[str, object]:
    model = timm.create_model(backbone, pretrained=False, num_classes=1)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    rng = np.random.default_rng(42)
    dummy_np = rng.standard_normal((2, 3, image_size, image_size), dtype=np.float32)
    dummy_pt = torch.from_numpy(dummy_np)
    with torch.no_grad():
        pt_logits = model(dummy_pt).squeeze(-1).numpy()

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy_pt,),
        str(onnx_out),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"image": dummy_np})[0].reshape(-1)
    logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    pt_probs = 1.0 / (1.0 + np.exp(-np.clip(pt_logits, -50, 50)))
    ort_probs = 1.0 / (1.0 + np.exp(-np.clip(ort_logits, -50, 50)))
    prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))

    if max(logit_diff, prob_diff) > atol:
        raise AssertionError(
            f"Image ONNX parity failed: logit_diff={logit_diff}, prob_diff={prob_diff} > atol={atol}"
        )

    report = {
        "model": "image_baseline_efficientnet_b0",
        "backbone": backbone,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "onnx_filename": onnx_out.name,
        "onnx_sha256": _sha256(onnx_out),
        "fp32_size_mb": round(onnx_out.stat().st_size / (1024 * 1024), 4),
        "image_size": image_size,
        "logit_parity_max_abs_diff": logit_diff,
        "prob_parity_max_abs_diff": prob_diff,
        "parity_atol": atol,
        "parity_passed": True,
    }
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export still-image EfficientNet-B0 checkpoint to ONNX.")
    parser.add_argument(
        "--checkpoint",
        default="ml/results_images/checkpoints/image_baseline_efficientnet_b0.pt",
    )
    parser.add_argument("--onnx-out", default="artifacts/image_baseline_v1.onnx")
    parser.add_argument("--report-out", default="ml/results_images/onnx_benchmark.json")
    parser.add_argument("--atol", type=float, default=2.5e-4)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    report = export_image_onnx(
        checkpoint_path=Path(args.checkpoint),
        onnx_out=Path(args.onnx_out),
        atol=args.atol,
        report_out=Path(args.report_out),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
