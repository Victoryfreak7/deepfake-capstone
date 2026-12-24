# Reproducibility & Kaggle/Colab GPU Training Guide

## 1. Why Seeds Alone Do Not Guarantee Bitwise GPU Identicality
`ml/src/utils/seed.py` seeds Python, NumPy, and PyTorch PRNGs, and supports `deterministic=True`. However, across GPUs (or CUDA/cuDNN versions), parallel floating-point atomic additions and kernel selection algorithms are non-associative, so floating-point roundoff can still differ slightly across runs or hardware unless deterministic algorithms are strictly enforced (often at a throughput cost). Every experiment therefore saves its exact config, seed, and JSON outputs, and ablations run across **3 seeds (`[42, 123, 999]`)** to report mean and standard deviation.

## 2. Step-by-Step Training & Evaluation Pipeline

Run these steps on your Kaggle or Colab GPU environment with paths configured in `configs/default.yaml` (never commit datasets, videos, or weights to Git).

1. **Build leakage-free manifest CSV (Step A2):**
   ```bash
   python -m ml.src.data.make_splits --config configs/default.yaml
   ```
   Verifies zero `source_id` / `original` cross-split leakage, verifies Celeb-DF v2 label convention from `List_of_testing_videos.txt`, and prints simulated random-split leakage for comparison.

2. **Train EfficientNet-B0 frame-level baseline (Step A3):**
   ```bash
   python -m ml.src.training.train_baseline --config configs/default.yaml
   ```
   Writes `ml/results/baseline.json` (with validation-selected threshold) and `ml/results/checkpoints/baseline_efficientnet_b0.pt`.

3. **Run 3-seed dual-stream VTT ablations (Step A4):**
   ```bash
   python -m ml.src.training.run_ablations --config configs/default.yaml
   ```
   Trains `appearance_only`, `motion_only`, and `fused` (with auxiliary per-stream heads) across seeds `42`, `123`, `999` and writes `ml/results/ablation.json` and `ml/results/ablation.md`.

4. **Zero-shot cross-dataset evaluation: FF++ -> Celeb-DF v2 (Step A5):**
   ```bash
   python -m ml.src.evaluation.cross_dataset --config configs/default.yaml
   ```
   Trains only on FaceForensics++, evaluates on the official Celeb-DF v2 test list without fine-tuning, and writes `ml/results/cross_dataset.json` and `ml/results/cross_dataset.md`.

5. **Robustness & evasion evaluation via ffmpeg (Step A6):**
   ```bash
   python -m ml.src.evaluation.eval_robustness \
     --config configs/default.yaml \
     --checkpoint ml/results/checkpoints/vtt_fused_seed42.pt \
     --threshold 0.5
   ```
   Degrades both real and fake test clips before face detection (`crf 23/32/40`, `height 720/480/240`, Gaussian noise, crop, 5-degree rotation, frame dropping) and writes `ml/results/robustness.json`, `ml/results/robustness.md`, and `ml/results/robustness_plot.png`.

6. **Validation temperature scaling, plots & model card (Step A7):**
   ```bash
   python -m ml.src.evaluation.calibration --run-json ml/results/vtt_fused_seed42.json
   python -m ml.src.evaluation.build_model_card
   ```

7. **ONNX export, parity check, INT8 quantization & CPU benchmark (Step B1):**
   ```bash
   python -m ml.src.inference.export_onnx \
     --config configs/default.yaml \
     --checkpoint ml/results/checkpoints/vtt_fused_seed42.pt
   ```
   Writes `artifacts/vtt_detector.onnx`, `artifacts/vtt_detector.int8.onnx`, and `ml/results/onnx_benchmark.json`.
