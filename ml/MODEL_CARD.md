# Model Card: Dual-Stream Vision-Temporal Transformer (VTT) Deepfake Detector

Every numeric metric in this model card is populated exclusively from JSON artifacts inside `ml/results/`.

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

## 9. Limitations & Uses This Model Must NOT Be Trusted For
- **Not forensic or legal proof:** Scores reflect statistical patterns learned from finite datasets and must never be used as sole evidence in court, employment, disciplinary, law-enforcement, or journalistic verification decisions.
- **Domain shift sensitivity:** Performance can degrade substantially on unseen synthesis generators (e.g., newer diffusion/face-reenactment methods) not represented in training.
- **Compression & low-resolution degradation:** Heavy re-encoding (high CRF), downscaling, heavy crops, or dropped frames suppress subtle pixel and temporal artifacts.
- **Face-detection dependency:** Non-frontal profiles, extreme lighting, heavy occlusion, or synthetic non-face videos trigger `no_face` or degraded crops; Haar cascade detection is CPU-friendly but misses extreme poses.
- **Audio not analyzed:** Visual-only detection does not detect voice cloning or audio splicing.
