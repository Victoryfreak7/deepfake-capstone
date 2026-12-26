# VeritasScan: Deepfake Screening Evaluation Platform

VeritasScan is a reproducible deepfake-screening platform built to **evaluate and expose model failure under dataset shift**. It pairs a leakage-aware ML evaluation suite with a private ONNX inference service and React demo—not a claim of reliable forensic detection.

The repository evaluates a simple EfficientNet-B0 baseline alongside dual-stream VTT research variants. The baseline currently performs better; the VTT remains documented as a negative ablation result rather than the project's headline achievement.

> **Verification Status:** End-to-end training, evaluation, ONNX export/benchmarking, backend security guards, grounded explainer, frontend UI, and automated tests are implemented and verified. Benchmarks on the **DFDC `train_sample_videos` (400-video) subset** are complete for both **v1 (Haar)** (`ml/results/`) and **v2 (YuNet)** (`ml/results_v2/`). **Zero-shot cross-dataset evaluation (`FaceForensics++ → Celeb-DF v2`) and multi-part scale-up training remain pending** official dataset access and Kaggle GPU execution. No unverified legacy metrics are claimed.

## Dataset & Leakage-Free Splits (DFDC 400-Video Sample)
All saved benchmarks below use `ml/data/manifest.csv`, built by grouping DFDC `original` video relationships via union-find (`ml/src/data/make_splits.py`):
- **Train:** `281` videos (`48` real, `233` fake)
- **Val:** `59` videos (`14` real, `45` fake)
- **Test:** `60` videos (`15` real, `45` fake)
- **Unique `source_id` groups:** `244` (`0` overlap across train/val/test)
- **Why grouping matters:** A simulated naive random stratified split leaks **`152` of `400` videos across `55` source groups**.

## Measured Benchmark Summary (DFDC 400-Video Sample)

Values below come verbatim from saved JSON artifacts in `ml/results/` (v1 Haar) and `ml/results_v2/` (v2 YuNet). Decision thresholds are selected on the validation split only.

| Version / Detector | Model / Mode | Seeds | Val `no_face` | Test `no_face` | Thr | Val ROC-AUC | Test Accuracy | Test ROC-AUC | Test Recall | Test Specificity | Test F1 | Test ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 (`haar`) | EfficientNet-B0 frame avg | 1 (`42`) | 8 | 4 | 0.39 | 0.8861 | 0.9464 | 0.9507 | 1.0000 | 0.7857 | 0.9655 | 0.1068 |
| v1 (`haar`) | VTT `appearance_only` | 3 | 8 | 4 | per-seed | — | 0.8810 ± 0.0084 | 0.8880 ± 0.0096 | 0.9762 ± 0.0000 | 0.5952 ± 0.0337 | 0.9248 ± 0.0049 | 0.1098 ± 0.0063 |
| v1 (`haar`) | VTT `motion_only` | 3 | 8 | 4 | per-seed | — | 0.7500 ± 0.0000 | 0.6542 ± 0.0450 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.8571 ± 0.0000 | 0.2458 ± 0.0445 |
| v1 (`haar`) | VTT `fused` | 3 | 8 | 4 | per-seed | — | 0.8750 ± 0.0146 | 0.8594 ± 0.0375 | 0.9841 ± 0.0112 | 0.5476 ± 0.0673 | 0.9220 ± 0.0085 | 0.1237 ± 0.0125 |
| v2 (`yunet`) | EfficientNet-B0 frame avg | 1 (`42`) | 0 | 0 | 0.21 | 0.9333 | 0.9167 | 0.9556 | 1.0000 | 0.6667 | 0.9474 | 0.0866 |
| v2 (`yunet`) | VTT `appearance_only` | 1 (`42`) | 0 | 0 | 0.15 | 0.7698 | 0.9000 | 0.8770 | 0.9556 | 0.7333 | 0.9348 | 0.0889 |
| v2 (`yunet`) | VTT `fused` | 1 (`42`) | 0 | 0 | 0.48 | 0.6778 | 0.8167 | 0.8259 | 0.9333 | 0.4667 | 0.8842 | 0.1401 |

**Key benchmark findings:**
- **Face coverage (`haar` → `yunet`):** Switching to YuNet eliminated `no_face` drops (`8 val / 4 test` → `0 val / 0 test`, 100% coverage on 400/400 clips) and lifted EfficientNet-B0 baseline validation ROC-AUC from `0.8861` to `0.9333` (`+0.0472`) and full-test ROC-AUC to `0.9556` (`n=60`, vs `0.9507` on `n=56` Haar clips).
- **Ablation honesty (fusion did not win):** In v1 3-seed ablations (`vit_tiny_patch16_224`), `fused` scored `0.8594 ± 0.0375` vs `appearance_only` `0.8880 ± 0.0096` (`Δ ROC-AUC = -0.0286`), while `motion_only` collapsed to majority-class predictions (`accuracy 0.7500`, `recall 1.0000`, `specificity 0.0000`). In v2 (seed=42, `efficientnet_b0` temporal backbone), `fused` (`0.8259`) again trailed `appearance_only` (`0.8770`) with `motion_probs` flat near `~0.60`.
- **Robustness (`ml/results/robustness.json`, v1 `vtt_fused_seed999`, thr=`0.11`):** Across 11 conditions, heavy compression dropped ROC-AUC from `0.9014` (`clean`, `56/60`) to `0.7415` (`crf_40`, `56/60`, specificity `0.0000`), and `height_240` caused `26/60` (`43.33%`) Haar face-detection failures (`0.7798` AUC on the `34` remaining clips).
- **Calibration (`ml/results/calibration.json`, v1 `vtt_fused_seed999`):** Validation temperature scaling (`T=4.366096`) worsened test ECE from `0.118151` to `0.197302` (small 51-clip validation set over-smoothing). Re-selecting the threshold on scaled validation predictions (`0.11` → `0.35`) recovered specificity from `0.0000` (collapsed if keeping `0.11` after scaling) to `0.4286` (`0.5000` before scaling) and test accuracy to `0.8571` (F1 `0.9130`, `[[6, 8], [0, 42]]`).
- **Saliency inspection (`ml/results/saliency/`):** Inspecting the 3 highest-scoring false positives for `vtt_fused_seed999` revealed `2/3` (`ehccixxzoe.mp4` floral cloth, `agrmhtjdlk.mp4` blank wall) were Haar non-face false-positive crops, directly motivating the v2 YuNet upgrade.
- **Cross-dataset (`FaceForensics++ → Celeb-DF v2`):** Pending official dataset access (`ml/results/cross_dataset.json` not yet generated).

## ONNX Export & CPU Benchmark
- **v1 VTT (`ml/results/onnx_benchmark.json`, `Linux x86_64`):**
  - FP32 `36.4331 MB` (PyTorch-vs-ONNX parity `max_abs_diff = 1.9073486328125e-06`, `atol = 0.0001`, passed)
  - INT8 `10.2583 MB`
  - CPU `15s_clip_batch` (`batch_clips=4`, 50 runs): FP32 p50 `1706.11 ms` / p95 `1762.98 ms`; INT8 p50 `1713.77 ms` / p95 `1768.03 ms` (`5s_clip_batch`, `batch_clips=2`: FP32 p95 `844.27 ms` / INT8 p95 `882.24 ms`).
  - Separate Mac standalone ONNX Runtime check on the 56 face-detected test clips: FP32 ROC-AUC `0.8810`, INT8 ROC-AUC `0.8827`.
- **v2 YuNet baseline (`ml/results_v2/onnx_benchmark.json`, `Darwin arm64`):**
  - FP32 `15.2935 MB` (PyTorch-vs-ONNX parity `max_abs_diff = 6.759166717529297e-05` — prob `7.748603820800781e-07`, logit `6.759166717529297e-05`, `atol = 0.0001`, passed)
  - INT8 `4.1908 MB`
  - CPU `15s_clip_batch` (`batch_clips=4`, 50 runs): FP32 p50 `1152.35 ms` / p95 `1204.47 ms`; INT8 p50 `2142.86 ms` / p95 `2516.38 ms` (`5s_clip_batch`, `batch_clips=2`: FP32 p95 `827.03 ms` / INT8 p95 `1088.08 ms`). On Apple Silicon ARM64 CPU, dynamic INT8 ran slower than FP32 despite the ~3.6× size reduction; `auc_comparison` is `null` (not yet evaluated on `--val-npz`).

## Real-World Out-of-Distribution Diagnostic
Testing a self-recorded MacBook `.mov` webcam clip (`16/16` faces detected cleanly by both Haar and YuNet) exposed severe domain shift from training on only **`48` real DFDC sample videos**:
- v1 `vtt_fused_seed999` (Haar): `0.9924`
- v1 baseline EfficientNet-B0 (Haar): `0.8566`
- v2 baseline EfficientNet-B0 (YuNet): `0.4665` (inside the `0.35–0.65` uncertain band at default `0.5` threshold, still above the DFDC val-selected `0.21` threshold)
- v2 VTT `appearance_only` (YuNet): `0.9913`
- v2 VTT `fused` (YuNet): `0.7534` (motion stream flat near `~0.60`)

This is a single-clip domain-shift sanity check, **not** a benchmark metric. Scaling up real-video diversity (500–1,000+ diverse real videos) is documented in [docs/kaggle_scaleup.md](docs/kaggle_scaleup.md).

## Architecture
See [docs/architecture.md](docs/architecture.md) for the full system diagram covering browser upload via presigned POST, Redis/RQ queue isolation, non-root ONNX worker, PostgreSQL metadata, and grounded explanation validation.

### Deployed-model release contract
The current application release is **`vtt-v1-dfdc-haar-fp32`**, the v1 Haar/VTT configuration evaluated in `ml/results/vtt_fused_seed999.json`; it is **not** the separately benchmarked v2 YuNet baseline. The API publishes its complete, path-safe inference contract at `GET /v1/model-release`: model artifact SHA-256, detector, frame sampling, preprocessing, aggregation, threshold, uncertainty policy, and linked benchmark artifact. Production startup and the worker reject a missing or hash-mismatched model artifact.

Changing model artifacts requires a new release ID, matching SHA-256, and updated benchmark/model-card evidence. This prevents the deployed detector from silently drifting away from the configuration documented here.

## Repository Structure
- `configs/` — `default.yaml` (base Haar config), `dfdc_local.yaml` (low-RAM MPS local config), `ffpp_celebdf_template.yaml` (YuNet cross-dataset template), and `scaleup_kaggle.yaml` (multi-part Kaggle scale-up config).
- `ml/` — Leakage-free manifest builder (`make_splits.py`), synchronized 16-frame preprocessing (Haar & YuNet) and residual motion, EfficientNet-B0 baseline, Dual-Stream VTT (`appearance_only`, `motion_only`, `fused`), 3-seed ablations, FF++ → Celeb-DF v2 evaluation, `ffmpeg` robustness, validation temperature scaling & threshold re-selection, ONNX export/INT8 quantization, `ml/results/` (v1 Haar), `ml/results_v2/` (v2 YuNet), and JSON-driven `ml/MODEL_CARD.md`.
- `backend/` — FastAPI API, JWT auth, strict job ownership checks, hostile media validation (magic bytes + `ffprobe` timeout), non-root RQ worker, 24h expiry cleanup, grounded LLM explainer with template fallback, and public read-only `GET /v1/benchmarks` (no auth required; strips `validation_outputs`/`test_outputs` and absolute paths; returns `null` for missing JSON artifacts).
- `frontend/` — Vite + React + TypeScript + Tailwind SPA (`VeritasScan`, matte dark charcoal aesthetic with sidebar navigation) offering **Analyze** (auth, explicit consent, upload progress, polling, careful verdict wording, clickable suspicious-segment video timeline, permanent deletion), **Benchmarks** (live `GET /v1/benchmarks` view accessible before and after sign-in), and **About / Limits**.
- `docs/` — Architecture, OWASP Top 10 threat model ([docs/security.md](docs/security.md)), reproducibility ([docs/reproducibility.md](docs/reproducibility.md)), Kaggle scale-up runbook ([docs/kaggle_scaleup.md](docs/kaggle_scaleup.md)), setup ([docs/setup.md](docs/setup.md)), AWS deployment ([docs/deployment_aws.md](docs/deployment_aws.md)), and demo/CV bullets ([docs/demo_and_cv.md](docs/demo_and_cv.md)).

## Quickstart
See [docs/setup.md](docs/setup.md) for local virtual environment testing and `docker compose up --build`.

## Limitations
- Outputs are statistical screening scores, **never forensic or legal proof**.
- **Severe small-data domain shift:** Trained on only `48` real DFDC sample videos; real webcam clips from unseen cameras/lighting can score `uncertain` or false-positive `likely_manipulated`.
- Visual-only analysis (no audio deepfake detection); sensitive to heavy compression, low resolution, and unseen synthesis generators; returns `no_face` when facial detection fails.
