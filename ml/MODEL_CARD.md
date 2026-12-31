# Model Card: Deepfake Screening Detector (`baseline-v3-ffpp-celebdf` & Ablations)

Every numeric metric in this model card is populated exclusively from saved evaluation JSON artifacts inside `ml/results_protocol_v1/` (promoted Protocol v1 study), `ml/results/` (v1 DFDC Haar development evidence), and `ml/results_v2/` (v2 DFDC YuNet development evidence).

## 0. Promoted Release: Protocol v1 (`ml/results_protocol_v1/`)
- **Release ID:** `baseline-v3-ffpp-celebdf` (`efficientnet_b0_frame_avg`, `YuNet`, FP32 ONNX, `top_k_mean(0.25)`, `stride=8`, `seed=42`, commit `a4c5997`)
- **Artifact SHA-256:** ONNX `41224b83e6ceb7cbb34852f9c8e1e9ba52a7dc9a626635b074750b6d0d9816a5` | Checkpoint `a08542c4c8aa8a673daccf4bf9b5b8ba92955778e61b137977cca0958a0c8eff` | YuNet `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- **Training set:** FaceForensics++ official `train.json` (`c23`, `3,600` videos: `720` real, `2,880` fake; `label_smoothing=0.05`, `strong_webcam_aug=true`, `balance_train_sampler=true`). Naive random splitting on the combined manifest would have leaked `5,263 / 5,518` videos (`530` source groups).
- **License restriction:** FaceForensics++ and Celeb-DF v2 are for **non-commercial academic research only**.

### FF++ Model Selection (Single-Clip, `val=700`, `test=700`, `0` `no_face`)
- **`YuNet + EfficientNet-B0` (promoted):** val ROC-AUC `0.9900`, val F1 `0.9812`, val spec `0.9357`, val ECE `0.0491` (`thr=0.31`); FF++ test ROC-AUC `0.9844`, test F1 `0.9706`, test spec `0.8714`, test ECE `0.0425`.
- **`DualStreamVTT` (`mode=fused`, ablation appendix only):** val ROC-AUC `0.9554`, val F1 `0.9205`, val spec `0.9286`, val ECE `0.1774` (`thr=0.10`); FF++ test ROC-AUC `0.9332`, test F1 `0.9044`, test spec `0.9071`, test ECE `0.1808`.

### Full System-Level Evaluation: FF++ Validation vs Untouched Celeb-DF v2 (`protocol_v1_aggregate.json`)
- **Thresholds (val-only):** `threshold_f1 = 0.64` | `threshold_recall_95 = 0.829718`
- **Scoring parity:** Executed on Kaggle `T4` via `baseline_efficientnet_b0.pt` FP32 CUDA parity-verified against `baseline_v3_ffpp.onnx` (`max_abs_diff = 3.457e-06` FF++ val, `1.013e-05` Celeb-DF v2).

| Metric | FF++ Validation (`700/700`) | Celeb-DF v2 Untouched Once (`518/518`) | Delta (Ext − Val) |
|---|---:|---:|---:|
| Coverage / `no_face` Rate | `1.0000 / 0.0000` | `1.0000 / 0.0000` | — |
| ROC-AUC (95% CI, 2,000 resamples) | `0.9896 [0.9826, 0.9953]` | `0.7539 [0.7124, 0.7949]` | `-0.2357` |
| PR-AUC (95% CI, 2,000 resamples) | `0.9975 [0.9957, 0.9989]` | `0.8585 [0.8313, 0.8843]` | `-0.1389` |
| F1 @ val-F1 thr (`0.64`) | `0.9794` (`[[130, 10], [13, 547]]`, FPR `7.1%`) | `0.7861` (`[[98, 80], [68, 272]]`, FPR `44.9%`) | `-0.1933` |
| FPR @ val ≥95% recall thr (`0.829718`) | `0.0214` (rec `0.9500`, `[[137, 3], [28, 532]]`) | `0.2640` (rec `0.6059`, `[[131, 47], [134, 206]]`) | `+0.2426` |

- **Per-manipulation ROC-AUC:** `FaceSwap` `0.9983`, `Deepfakes` `0.9954`, `Face2Face` `0.9921`, `NeuralTextures` `0.9724`, unseen `Celeb-synthesis` `0.7539`.
- **ONNX Benchmark (`Linux x86_64`, `ml/results_protocol_v1/onnx_benchmark.json`):** FP32 `15.2935 MB` (`prob_diff = 3.03e-5`, `logit_diff = 1.85e-4`, `atol = 0.00025`, passed); 15s batch `p50 = 643.00 ms` / `p95 = 687.09 ms` (5s `p95 = 317.14 ms`). INT8 `4.1908 MB` ran ~12× slower (`15s p95 = 8105.95 ms`), so FP32 is deployed.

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

## 5. Cross-Dataset Generalization (`ml/results_protocol_v1/protocol_v1_aggregate.json`)
- **Completed under frozen Protocol v1** — see Section 0 (`0.9896` FF++ val → `0.7539` untouched Celeb-DF v2, `Δ ROC-AUC = -0.2357`, `celebdf_eval.lock.json` recorded).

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
- **Diagnostic clip (daytime):** Self-recorded MacBook `.mov` webcam clip (`16/16` faces detected cleanly by both Haar and YuNet).
- **Measured fake probability scores:** `0.9924` (`v1` VTT `fused` seed=999, Haar), `0.8566` (`v1` EfficientNet-B0 baseline, Haar), `0.4665` (`v2` EfficientNet-B0 baseline, YuNet), `0.9913` (`v2` VTT `appearance_only`, YuNet), `0.7534` (`v2` VTT `fused`, YuNet), **`0.6262` (`mean 0.3114`)** (`v3` promoted FF++ `baseline-v3-ffpp-celebdf`, YuNet — `32/32` clips, below frozen thresholds `0.64` / `0.829718`, inside `uncertain` band `[0.35, 0.65]`), and **`0.4380` (`mean 0.1157`, `mot 0.1840`)** (`v3` FF++ VTT `fused` ablation, YuNet).
- **Night-time low-light clip (single example, not a rate):** A separate self-recorded authentic night-time MacBook `.mov` clip scored **`0.9680`** on `baseline-v3-ffpp-celebdf` (`likely_manipulated` — confirmed false positive).
- **Takeaway:** Moving from `48` real DFDC videos to `720` real FF++ videos markedly lowered real-clip mean probability (`0.3114` baseline, `0.1157` VTT), though `top_k_mean(0.25)` remains sensitive to outlier clips (`max 0.9243`). A single clip is not a benchmark; use `scripts/eval_authentic_cohort.py` across 50–100 consented clips for cohort-level FP/abstention rates.

## 10b. Still-Image Cross-Generator Study (`ml/results_images/`)
- **Experiment:** `image_protocol_v1_140k_genimage_b0` (`timm` `efficientnet_b0`, `224×224`, seed `42`, best epoch `3`, early stop epoch `7`).
- **Leak-free split (`69,000` balanced images; `rvf10k` excluded to prevent `140k` leakage; Celeb-DF v2 untouched):**
  - `train` (`50,000`: `25k` real / `25k` fake), `val` (`8,500`), `test` (`8,500`) from `xhlulu/140k-real-and-fake-faces` (official splits) + 5 `tiny-genimage` generators (`sdv5`, `midjourney`, `adm`, `glide`, `biggan`).
  - `external_test` (`2,000`: `1,000` real / `1,000` fake) from **strictly unseen** `tiny-genimage` generators (`vqdm` + `wukong`).
- **Metrics @ frozen val-F1 threshold `0.52` (`ml/results_images/image_baseline.json`):**
  - `val` (`8,500`): ROC-AUC **`0.9974`**, PR-AUC `0.9973`, F1 `0.9803`, Recall `0.9753`, Spec `0.9854`, FPR `1.46%` (`[[4188, 62], [105, 4145]]`).
  - `test` (`8,500`): ROC-AUC **`0.9975`**, PR-AUC `0.9976`, F1 `0.9799`, Recall `0.9744`, Spec `0.9856`, FPR `1.44%` (`[[4189, 61], [109, 4141]]`).
  - `external_test` (`2,000`, unseen `vqdm` + `wukong`): ROC-AUC **`0.8269`** (`Δ = -0.1706`), PR-AUC `0.8565`, F1 `0.6402`, Recall **`0.4910`** (`509/1000` missed fakes), Spec `0.9570`, FPR **`4.30%`** (`[[957, 43], [509, 491]]`).
- **ONNX Export (`ml/results_images/onnx_benchmark.json`):** FP32 `artifacts/image_baseline_v1.onnx` (`15.2683 MB`, SHA-256 `a092c590def13ab5a6fa6fc7b39d657cafbd30d642ffb464a55e615e6fb13cb3`, checkpoint SHA-256 `fe5d14e2f1ec5e81d917c21d45d7f3b0a521285cee0a3f1bc40fabbb9638a401`, `logit_diff = 3.82e-05`, `prob_diff = 9.54e-06`, `passed = true`).
- **v2 Multi-Backbone Ensemble & Distillation (`ml/results_images_v2/distill_report.json`):**
  - Frozen `DINOv2-L` (`vit_large_patch14_dinov2.lvd142m`) + `OpenCLIP-L` (`vit_large_patch14_clip_224.laion2b`) probes with `1` robustly-augmented training view (JPEG, low-light, blur, downscale).
  - Unseen `VQDM + Wukong` (`n=2,000`): `DINOv2-L` **`0.8937`** (`79.4%` rec) · `OpenCLIP-L` **`0.9083`** (`77.8%` rec) · **Ensemble `0.9586`** (`89.9%` rec, `10.3%` FPR, `101/1000` missed fakes, `Δ = -0.0289` vs test `0.9875`) · Distilled `EfficientNet-B0` student **`0.7950`** (`56.8%` rec — rejected; v1 `0.8269` retained on CPU).
  - **Serving:** `modal_app.py` serves the `0.9586` ensemble on a scale-to-zero Modal `L4` GPU (optional via `MODAL_IMAGE_ENDPOINT_URL` + `MODAL_IMAGE_API_KEY`).

## 11. Limitations & Uses This Model Must NOT Be Trusted For
- **Not forensic or legal proof:** Scores reflect statistical patterns learned from finite datasets and must never be used as sole evidence in court, employment, disciplinary, law-enforcement, or journalistic verification decisions.
- **Domain shift sensitivity:** Performance can degrade substantially on unseen synthesis generators (e.g., newer diffusion/face-reenactment methods) and unseen real webcam capture conditions not represented in training.
- **Compression & low-resolution degradation:** Heavy re-encoding (high CRF), downscaling, heavy crops, or dropped frames suppress subtle pixel and temporal artifacts.
- **Face-detection dependency:** Non-frontal profiles, extreme lighting, heavy occlusion, or synthetic non-face videos trigger `no_face` or degraded crops; Haar cascades miss extreme poses and produce non-face false positives compared to YuNet.
- **Audio not analyzed:** Visual-only detection does not detect voice cloning or audio splicing.
