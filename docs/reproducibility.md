# Reproducibility & Training Guide

## 1. Why Seeds Alone Do Not Guarantee Bitwise GPU Identicality
`ml/src/utils/seed.py` seeds Python, NumPy, and PyTorch PRNGs, and supports `deterministic=True`. Across GPUs (or CUDA/cuDNN versions), parallel floating-point atomic additions and kernel selection algorithms are non-associative, so floating-point roundoff can still differ slightly across hardware unless deterministic algorithms are strictly enforced (often at a throughput cost). Every experiment therefore saves its exact config, seed, and JSON outputs, and ablations run across **3 seeds (`[42, 123, 999]`)** to report mean and standard deviation.

## 2. Configs & Artifact Directories
- `configs/default.yaml` — Base Haar pipeline config (`ml/results/`).
- `configs/dfdc_local.yaml` — Low-RAM Apple Silicon (MPS `bfloat16`, `batch_size=1`, `grad_accum=8`) local DFDC config.
- `configs/ffpp_celebdf_template.yaml` — YuNet template for zero-shot `FaceForensics++ → Celeb-DF v2` evaluation (`ml/results_cross_dataset/`).
- `configs/scaleup_kaggle.yaml` — YuNet scale-up config for larger diverse Kaggle datasets (see [docs/kaggle_scaleup.md](kaggle_scaleup.md)).
- Saved benchmark outputs:
  - `ml/results_protocol_v1/` — **Protocol v1 (YuNet, FF++ `c23` → untouched Celeb-DF v2)** results (`0.9896` → `0.7539` ROC-AUC, `0` `no_face`; promoted `baseline-v3-ffpp-celebdf`).
  - `ml/results/` — **v1 (Haar)** DFDC 400-video sample results (`train=281 [48 real, 233 fake]`, `val=59 [14 real, 45 fake]`, `test=60 [15 real, 45 fake]`; `244` unique `source_id` groups, `0` cross-split overlap; simulated naive random split leaks `152` videos across `55` groups).
  - `ml/results_v2/` — **v2 (YuNet)** DFDC 400-video sample results (`0 val / 0 test` `no_face`).

## 3. Step-by-Step Training & Evaluation Pipeline

Never commit raw datasets, videos, `.npz` caches, `.pt`/`.onnx` weights, or `.env` files to Git.

1. **Build leakage-free manifest CSV:**
   ```bash
   python -m ml.src.data.make_splits --config configs/default.yaml
   ```
   Verifies zero `source_id` / `original_id` cross-split leakage, verifies Celeb-DF v2 raw-to-canonical label convention from `List_of_testing_videos.txt`, and prints simulated naive random-split leakage for comparison.

2. **Train EfficientNet-B0 frame-level baseline:**
   ```bash
   python -m ml.src.training.train_baseline --config configs/default.yaml
   ```
   Writes `baseline.json` (with validation-selected threshold) and `checkpoints/baseline_efficientnet_b0.pt` under `paths.results_dir`.

3. **Run 3-seed dual-stream VTT ablations:**
   ```bash
   python -m ml.src.training.run_ablations --config configs/default.yaml
   ```
   Trains `appearance_only`, `motion_only`, and `fused` (with auxiliary per-stream heads) across seeds `42`, `123`, `999` and writes `ablation.json` and `ablation.md`.

4. **Frozen cross-dataset evaluation (`FaceForensics++ c23 → Celeb-DF v2`, completed in `ml/results_protocol_v1/`):**
   See [docs/evaluation_protocol_v1.md](evaluation_protocol_v1.md) and `ml/src/evaluation/protocol_eval.py` (`--stage freeze-val` followed by single-shot `--stage external-once`). Legacy exploratory script: `python -m ml.src.evaluation.cross_dataset --config configs/ffpp_celebdf_template.yaml`.

5. **Robustness & evasion evaluation via `ffmpeg`:**
   ```bash
   python -m ml.src.evaluation.eval_robustness \
     --config configs/default.yaml \
     --checkpoint ml/results/checkpoints/vtt_fused_seed999.pt \
     --threshold 0.11
   ```
   Degrades both real and fake test clips before face detection (`crf 23/32/40`, `height 720/480/240`, Gaussian noise, crop, 5-degree rotation, frame dropping) and writes `robustness.json`, `robustness.md`, and `robustness_plot.png`.

6. **Validation temperature scaling, threshold re-selection, plots & model card:**
   ```bash
   python -m ml.src.evaluation.calibration --run-json ml/results/vtt_fused_seed999.json
   python -m ml.src.evaluation.build_model_card
   ```
   Fits temperature strictly on validation logits **and** re-selects the decision threshold on scaled validation predictions (for v1 `vtt_fused_seed999`, `T=4.366096`, `threshold_unscaled=0.11` → `threshold=0.35`, test ECE `0.118151` → `0.197302`, specificity `0.5000` unscaled / `0.0000` if keeping `0.11` post-scaling / `0.4286` re-selected, accuracy `0.8571`).

7. **ONNX export, parity check, INT8 quantization & CPU benchmark:**
   - **VTT checkpoint (v1 results in `ml/results/onnx_benchmark.json`, `Linux x86_64`):**
     ```bash
     python -m ml.src.inference.export_onnx \
       --config configs/default.yaml \
       --checkpoint ml/results/checkpoints/vtt_fused_seed999.pt
     ```
     Writes `artifacts/vtt_detector.onnx` (`36.4331 MB`, parity `max_abs_diff = 1.9073486328125e-06`), `artifacts/vtt_detector.int8.onnx` (`10.2583 MB`), and `ml/results/onnx_benchmark.json` (`15s_clip_batch` CPU p95: FP32 `1762.98 ms` / INT8 `1768.03 ms`). Note: standalone macOS ONNX Runtime evaluation on the 56 face-detected test clips measured FP32 ROC-AUC `0.8810` and INT8 ROC-AUC `0.8827`.
   - **EfficientNet-B0 YuNet baseline checkpoint (v2 results in `ml/results_v2/onnx_benchmark.json`, `Darwin arm64`):**
     ```bash
     python scripts/export_baseline_onnx.py \
       --config configs/default.yaml \
       --checkpoint ml/results_v2/checkpoints/baseline_efficientnet_b0.pt \
       --fp32-out artifacts/baseline_yunet.onnx \
       --int8-out artifacts/baseline_yunet.int8.onnx \
       --benchmark-out ml/results_v2/onnx_benchmark.json
     ```
     Uses separate output paths so `artifacts/vtt_detector.onnx` is not overwritten. Measured on `Darwin arm64`: FP32 `15.2935 MB` (parity `max_abs_diff = 6.759166717529297e-05`, `atol = 0.0001`, passed; `15s_clip_batch` p95 `1204.47 ms`), INT8 `4.1908 MB` (`15s_clip_batch` p95 `2516.38 ms`; `auc_comparison: null`).

## 4. Note on Local Real-World Sanity Checks
Recorded webcam checks (such as our self-recorded MacBook `.mov` clip where both Haar and YuNet detected `16/16` faces) are out-of-distribution diagnostics, **not** reproducible benchmark splits. Do not commit personal videos or record them as dataset metrics.
