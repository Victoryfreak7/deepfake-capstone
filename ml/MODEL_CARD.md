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
- **Status:** Pending GPU dataset training run (`ml/results/baseline.json` not yet generated).

## 4. Ablation Results (`ml/results/ablation.json`)
- **Status:** Pending 3-seed GPU ablation run (`ml/results/ablation.json` not yet generated).

## 5. Cross-Dataset Generalization (`ml/results/cross_dataset.json`)
- **Status:** Pending FaceForensics++ & Celeb-DF v2 evaluation (`ml/results/cross_dataset.json` not yet generated).

## 6. Robustness & Evasion (`ml/results/robustness.json`)
- **Status:** Pending ffmpeg degradation suite (`ml/results/robustness.json` not yet generated).

## 7. Calibration (`ml/results/calibration.json`)
- **Status:** Pending calibration run (`ml/results/calibration.json` not yet generated).

## 8. ONNX & Quantization Benchmark (`ml/results/onnx_benchmark.json`)
- **Status:** Pending trained ONNX export & latency benchmark (`ml/results/onnx_benchmark.json` not yet generated).

## 9. Limitations & Uses This Model Must NOT Be Trusted For
- **Not forensic or legal proof:** Scores reflect statistical patterns learned from finite datasets and must never be used as sole evidence in court, employment, disciplinary, law-enforcement, or journalistic verification decisions.
- **Domain shift sensitivity:** Performance can degrade substantially on unseen synthesis generators (e.g., newer diffusion/face-reenactment methods) not represented in training.
- **Compression & low-resolution degradation:** Heavy re-encoding (high CRF), downscaling, heavy crops, or dropped frames suppress subtle pixel and temporal artifacts.
- **Face-detection dependency:** Non-frontal profiles, extreme lighting, heavy occlusion, or synthetic non-face videos trigger `no_face` or degraded crops; Haar cascade detection is CPU-friendly but misses extreme poses.
- **Audio not analyzed:** Visual-only detection does not detect voice cloning or audio splicing.
