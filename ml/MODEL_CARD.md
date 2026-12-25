# Model Card: Dual-Stream Vision-Temporal Transformer (VTT) Deepfake Detector

Every numeric metric in this model card is populated exclusively from JSON artifacts inside `ml/results/` and `ml/results_v2/`.

## 1. Intended Use
- **Task:** Binary statistical screening of short facial video clips (`.mp4`, `.mov`, `.webm`, <= 60s) into `likely_manipulated`, `uncertain`, `likely_authentic`, or `no_face`.
- **Intended Users:** Educational capstone demonstration and human-in-the-loop media triage workflows.

## 2. Data & Leakage-Free Split Protocol
- **Datasets supported:** DFDC (grouped by `original` video and identity metadata), FaceForensics++ (official `train.json` / `val.json` / `test.json` splits), and Celeb-DF v2 (`List_of_testing_videos.txt` with verified label convention).
- **Preprocessing:** Synchronized 16-frame clips (`224x224`), face detection before cropping (`no_face` surfaced explicitly when missing), and residual motion `|F_t - F_{t-1}|`.
- **Thresholding & Calibration:** Decision threshold and scalar temperature are fit strictly on the validation split.

## 3. Baseline Results (`ml/results/baseline.json`)
- **Model:** `efficientnet_b0_frame_avg` (seed=42, threshold=0.39)
- **Test Accuracy:** 0.9464 | **ROC-AUC:** 0.9507 | **Precision:** 0.9333 | **Recall:** 1.0000 | **Specificity:** 0.7857 | **F1:** 0.9655
- **Confusion Matrix (`[[tn, fp], [fn, tp]]`):** `[[11, 3], [0, 42]]`

## 4. Ablation Results (`ml/results/ablation.json`)

| Mode | ROC-AUC (mean ± std) | F1 (mean ± std) | Recall (mean ± std) |
|---|---:|---:|---:|
| `appearance_only` | 0.8880 ± 0.0096 | 0.9248 ± 0.0049 | 0.9762 ± 0.0000 |
| `motion_only` | 0.6542 ± 0.0450 | 0.8571 ± 0.0000 | 1.0000 ± 0.0000 |
| `fused` | 0.8594 ± 0.0375 | 0.9220 ± 0.0085 | 0.9841 ± 0.0112 |
- **Fusion vs Appearance-Only Delta AUC:** `-0.02862811791383224`

## 5. Cross-Dataset Generalization (`ml/results/cross_dataset.json`)
- **Status:** Pending FaceForensics++ & Celeb-DF v2 evaluation (`ml/results/cross_dataset.json` not yet generated).

## 6. Robustness & Evasion (`ml/results/robustness.json`)

| Condition | ROC-AUC | Fake Recall | Face Failures |
|---|---:|---:|---:|
| `clean` | 0.9014 | 1.0000 | 4 |
| `crf_23` | 0.8904 | 1.0000 | 3 |
| `crf_32` | 0.8588 | 1.0000 | 4 |
| `crf_40` | 0.7415 | 1.0000 | 4 |
| `height_720` | 0.8265 | 0.9762 | 4 |
| `height_480` | 0.8389 | 1.0000 | 3 |
| `height_240` | 0.7798 | 1.0000 | 26 |
| `gaussian_noise_10` | 0.8265 | 1.0000 | 4 |
| `crop_8pct` | 0.8704 | 1.0000 | 3 |
| `rotate_5deg` | 0.9003 | 1.0000 | 3 |
| `frame_drop_25pct` | 0.9201 | 1.0000 | 4 |

## 7. Calibration (`ml/results/calibration.json`)
- **Temperature (`val`-fit):** `4.366096` | **Threshold (unscaled → scaled, `val`-fit):** `0.11` → `0.35` | **Test ECE Before:** `0.118151` | **Test ECE After:** `0.197302`
- **Post-scaling Test Metrics:** Acc=0.8571, F1=0.9130, Recall=1.0000, Specificity=0.4286, CM=`[[6, 8], [0, 42]]`

## 8. ONNX & Quantization Benchmark (`ml/results/onnx_benchmark.json`)
- **Hardware:** `Linux x86_64 (x86_64)` | **FP32 Size MB:** `36.4331` | **INT8 Size MB:** `10.2583` | **Parity Max Abs Diff:** `1.9073486328125e-06`
- **Latency (5s clip batch, 2 clips):** FP32 p50=802.49 ms / p95=844.27 ms | INT8 p50=843.14 ms / p95=882.24 ms
- **Latency (15s clip batch, 4 clips):** FP32 p50=1706.11 ms / p95=1762.98 ms | INT8 p50=1713.77 ms / p95=1768.03 ms

## 9. v2 YuNet Benchmark (`ml/results_v2/`)

| Run | Threshold | Val AUC | Test Acc | Test ROC-AUC | Test Recall | Test Spec | Test F1 | Test ECE | Val/Test No-Face |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 Baseline (`baseline.json`) | 0.21 | 0.9333 | 0.9167 | 0.9556 | 1.0000 | 0.6667 | 0.9474 | 0.0866 | 0/0 |
| VTT `appearance_only` (`vtt_appearance_only_seed42.json`) | 0.15 | 0.7698 | 0.9000 | 0.8770 | 0.9556 | 0.7333 | 0.9348 | 0.0889 | 0/0 |
| VTT `fused` (`vtt_fused_seed42.json`) | 0.48 | 0.6778 | 0.8167 | 0.8259 | 0.9333 | 0.4667 | 0.8842 | 0.1401 | 0/0 |

- **Hardware:** `Darwin arm64 (arm)` | **FP32 Size MB:** `15.2935` | **INT8 Size MB:** `4.1908` | **Parity Max Abs Diff:** `6.759166717529297e-05`
- **Latency (5s clip batch, 2 clips):** FP32 p50=580.79 ms / p95=827.03 ms | INT8 p50=1075.06 ms / p95=1088.08 ms
- **Latency (15s clip batch, 4 clips):** FP32 p50=1152.35 ms / p95=1204.47 ms | INT8 p50=2142.86 ms / p95=2516.38 ms

## 10. Real-World Out-of-Distribution Finding
- **Diagnostic clip:** Self-recorded MacBook `.mov` webcam clip (`16/16` faces detected cleanly by both Haar and YuNet).
- **Measured fake probability scores:** `0.9924` (`v1` VTT `fused` seed=999, Haar), `0.8566` (`v1` EfficientNet-B0 baseline, Haar), `0.4665` (`v2` EfficientNet-B0 baseline, YuNet — inside `uncertain` band `[0.35, 0.65]` at `0.50` default threshold, though above the DFDC `0.21` validation threshold), `0.9913` (`v2` VTT `appearance_only`, YuNet), and `0.7534` (`v2` VTT `fused`, YuNet).
- **Root cause & scale-up path:** The DFDC `train_sample_videos` split contains only **48 real training videos** (vs. 233 fake), causing severe real-class domain shift on unseen camera sensors and room lighting. `configs/scaleup_kaggle.yaml` targets 500–1,000+ diverse real videos with YuNet face detection, `label_smoothing: 0.05`, and `strong_webcam_aug: true`.

## 11. Limitations & Uses This Model Must NOT Be Trusted For
- **Not forensic or legal proof:** Scores reflect statistical patterns learned from finite datasets and must never be used as sole evidence in court, employment, disciplinary, law-enforcement, or journalistic verification decisions.
- **Domain shift sensitivity:** Performance can degrade substantially on unseen synthesis generators (e.g., newer diffusion/face-reenactment methods) and unseen real webcam capture conditions not represented in training.
- **Compression & low-resolution degradation:** Heavy re-encoding (high CRF), downscaling, heavy crops, or dropped frames suppress subtle pixel and temporal artifacts.
- **Face-detection dependency:** Non-frontal profiles, extreme lighting, heavy occlusion, or synthetic non-face videos trigger `no_face` or degraded crops; Haar cascades miss extreme poses and produce non-face false positives compared to YuNet.
- **Audio not analyzed:** Visual-only detection does not detect voice cloning or audio splicing.
