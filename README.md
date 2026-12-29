<div align="center">

# VeritasScan

**A reproducible deepfake-screening evaluation platform built to expose model failure under dataset shift.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://veritasscan-beryl.vercel.app)
[![CI](https://img.shields.io/github/actions/workflow/status/Victoryfreak7/deepfake-capstone/ci.yml?branch=main&style=for-the-badge&label=CI)](https://github.com/Victoryfreak7/deepfake-capstone/actions)
[![Model](https://img.shields.io/badge/Release-baseline--v3--ffpp--celebdf-0ea5e9?style=for-the-badge)](ml/results_protocol_v1/release_manifest.json)
[![License](https://img.shields.io/badge/Datasets-Non--Commercial_Research-f59e0b?style=for-the-badge)](#limitations)

[**Explore Live Benchmarks →**](https://veritasscan-beryl.vercel.app) · [**Protocol v1 Report**](ml/results_protocol_v1/protocol_v1_report.md) · [**Model Card**](ml/MODEL_CARD.md) · [**Architecture**](docs/architecture.md) · [**Quickstart**](docs/setup.md)

</div>

---

| In-Domain FF++ Val ROC-AUC | Untouched Celeb-DF v2 ROC-AUC | Cross-Dataset Shift (Δ) | Leakage Prevented (Random Split) | ONNX FP32 15s Clip p50 |
| :---: | :---: | :---: | :---: | :---: |
| **`0.9896`** | **`0.7539`** | **`-0.2357`** | **`95.4%`** (`5,263 / 5,518`) | **`643 ms`** (CPU) |

> **Live Showcase Mode:** The hosted [Vercel demo](https://veritasscan-beryl.vercel.app) serves the interactive **Benchmarks** and **About / Limits** dashboard directly from the sanitized static snapshot ([`frontend/public/benchmarks.json`](frontend/public/benchmarks.json)). Running live video uploads (`Analyze` tab) requires connecting the FastAPI + ONNX worker backend via `VITE_API_BASE_URL` (see [Quickstart](docs/setup.md)).

VeritasScan pairs a leakage-aware ML evaluation suite with a private ONNX inference service and React dashboard — **not** a claim of reliable forensic detection. It evaluates a simple EfficientNet-B0 baseline alongside dual-stream VTT research variants. The baseline performs better; the VTT remains documented as a negative ablation result rather than the project's headline achievement.

> **Verification Status:** End-to-end training, evaluation, ONNX export/benchmarking, backend security guards, grounded explainer, C2PA provenance reader, VeritasScan UI, Vercel static deployment, and automated tests are verified. The **frozen Protocol v1 cross-dataset study (`FaceForensics++ c23` → untouched `Celeb-DF v2`) is COMPLETE** (`ml/results_protocol_v1/`), and the winning primary baseline is promoted to **`baseline-v3-ffpp-celebdf`**. Earlier DFDC `train_sample_videos` (400-video) runs (`ml/results/` v1 Haar, `ml/results_v2/` v2 YuNet) are retained as **observed development evidence**. No unverified legacy metrics are claimed.

## Headline Result: Protocol v1 Cross-Dataset Study (`FF++ c23` → Untouched `Celeb-DF v2`)

Frozen before training ([docs/evaluation_protocol_v1.md](docs/evaluation_protocol_v1.md), base commit `a4c5997`). Trained **strictly on FaceForensics++ official `train.json`** (`3,600` videos: `720` real, `2,880` fake; `c23`, `--datasets faceforensics`, `YuNet`, `label_smoothing=0.05`, `strong_webcam_aug=true`, `balance_train_sampler=true`). Naive random splitting on the combined manifest would have leaked **`5,263 / 5,518` videos (`95.4%`) across `530` source groups**; official FF++ grouping enforces **`0` cross-split overlap**.

### FF++ Model Selection (Single-Clip Evaluation, `val=700`, `test=700`, `0` `no_face`)
| Model | FF++ Val AUC | FF++ Val F1 | FF++ Val Spec | FF++ Val ECE | FF++ Test AUC | FF++ Test F1 | FF++ Test Spec | FF++ Test ECE | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`YuNet + EfficientNet-B0` (Primary)** | **`0.9900`** | **`0.9812`** | **`0.9357`** | **`0.0491`** | **`0.9844`** | **`0.9706`** | `0.8714` | **`0.0425`** | **Promoted (`baseline-v3-ffpp-celebdf`)** |
| `DualStreamVTT` (`mode=fused`, ablation) | `0.9554` | `0.9205` | `0.9286` | `0.1774` | `0.9332` | `0.9044` | `0.9071` | `0.1808` | Ablation appendix only (not shipped) |

### Full System-Level Evaluation (`ml/results_protocol_v1/protocol_v1_report.md`)
Locked on FF++ validation (`top_k_mean`, `top_k_fraction=0.25`, `stride=8`, `release_id=baseline-v3-ffpp-celebdf`, ONNX SHA-256 `41224b83e6ceb7cbb34852f9c8e1e9ba52a7dc9a626635b074750b6d0d9816a5`), then evaluated **exactly once** on untouched **Celeb-DF v2** (`ml/results_protocol_v1/celebdf_eval.lock.json`):

| Metric | FF++ Validation (`700`) | Celeb-DF v2 Untouched Once (`518`) | Delta (Ext − Val) |
|---|---:|---:|---:|
| Total / Scored Videos | `700 / 700` | `518 / 518` | — |
| Coverage / `no_face` Rate | `1.0000 / 0.0000` | `1.0000 / 0.0000` | — |
| **ROC-AUC (95% bootstrap CI, `n=2000`)** | **`0.9896 [0.9826, 0.9953]`** | **`0.7539 [0.7124, 0.7949]`** | **`-0.2357`** |
| **PR-AUC (95% bootstrap CI, `n=2000`)** | **`0.9975 [0.9957, 0.9989]`** | **`0.8585 [0.8313, 0.8843]`** | `-0.1389` |
| F1 @ val-F1 thr (`0.64`) | `0.9794` | `0.7861` | `-0.1933` |
| Confusion Matrix @ val-F1 thr (`0.64`) | `[[130, 10], [13, 547]]` | `[[98, 80], [68, 272]]` | — |
| FPR @ val ≥95% fake-recall thr (`0.829718`) | `0.0214` (`3/140`) | `0.2640` (`47/178`) | `+0.2426` |
| Recall @ val ≥95% fake-recall thr (`0.829718`) | `0.9500` (`532/560`) | `0.6059` (`206/340`) | `-0.3441` |

- **Per-manipulation ROC-AUC (vs all real clips in split):** `FaceSwap` **`0.9983`**, `Deepfakes` **`0.9954`**, `Face2Face` **`0.9921`**, `NeuralTextures` **`0.9724`** → unseen **`Celeb-synthesis` `0.7539`** (`80.0%` recall @ `thr=0.64`, `60.6%` @ `thr=0.829718`).
- **Execution parity note:** Full overlapping-clip scoring executed on Kaggle `T4` using `baseline_efficientnet_b0.pt` FP32 CUDA parity-verified against `artifacts/baseline_v3_ffpp.onnx` (`max_abs_diff = 3.457e-06` on FF++ val, `1.013e-05` on Celeb-DF v2).
- **Why the `-0.2357` drop is the headline finding:** In-domain FF++ metrics look near-ceiling (`0.9896` AUC), yet an unseen synthesis dataset drops ROC-AUC to `0.7539` and raises FPR at the FF++ ≥95%-recall operating point from `2.14%` to `26.40%` — proving why single-dataset metrics overstate real-world reliability.
- **License note:** FaceForensics++ and Celeb-DF v2 are licensed strictly for **non-commercial academic research**.

## Observed Development Evidence (DFDC 400-Video Sample)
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
- **Cross-dataset (`FaceForensics++ → Celeb-DF v2`):** Completed under frozen Protocol v1 above (`ml/results_protocol_v1/protocol_v1_aggregate.json`).

## ONNX Export & CPU Benchmark
- **v3 Promoted FF++ Baseline (`ml/results_protocol_v1/onnx_benchmark.json`, `Linux x86_64`):**
  - FP32 `15.2935 MB` (`prob_parity_max_abs_diff = 3.0338764190673828e-05`, `logit_parity_max_abs_diff = 0.0001846030354499817`, `atol = 0.00025`, passed)
  - INT8 `4.1908 MB`
  - CPU `15s_clip_batch` (`batch_clips=4`, 50 runs): **FP32 p50 `643.00 ms` / p95 `687.09 ms`** (~2.6× faster than v1 VTT); INT8 p50 `7869.05 ms` / p95 `8105.95 ms` (~12× slower on x86_64 CPU without VNNI — **FP32 ships**, not INT8). `5s_clip_batch` (`batch_clips=2`): FP32 p50 `303.82 ms` / p95 `317.14 ms`; INT8 p95 `4055.67 ms`.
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
Testing a self-recorded MacBook `.mov` webcam clip (`16/16` faces detected cleanly on v1/v2; `32/32` overlapping clips on v3 YuNet):
- v1 `vtt_fused_seed999` (Haar, `48` real DFDC train videos): `0.9924`
- v1 baseline EfficientNet-B0 (Haar, `48` real DFDC): `0.8566`
- v2 baseline EfficientNet-B0 (YuNet, `48` real DFDC): `0.4665` (above DFDC val thr `0.21`)
- v2 VTT `appearance_only` (YuNet, `48` real DFDC): `0.9913`
- v2 VTT `fused` (YuNet, `48` real DFDC): `0.7534`
- **v3 baseline EfficientNet-B0 (YuNet, `720` real FF++ `c23`):** `top_k_mean(0.25) = 0.6262` (`mean = 0.3114`, per-clip `0.0210–0.9243`) — **below both frozen FF++ val thresholds (`0.64` and `0.829718`)**, landing in the `uncertain` band `[0.35, 0.65]` instead of `likely_manipulated`.
- **v3 VTT `fused` (YuNet, `720` real FF++ `c23`, ablation):** `top_k_mean(0.25) = 0.4380` (`mean = 0.1157`, appearance `0.4382`, motion `0.1840`, per-clip `0.0065–0.8814`; note FF++ val thr was `0.10`).

This is a single-clip domain-shift sanity check, **not** a benchmark metric. For broader real-world validation, run `scripts/eval_authentic_cohort.py` across 50–100 consented authentic clips.

## Architecture
See [docs/architecture.md](docs/architecture.md) for the full system diagram covering browser upload via presigned POST, Redis/RQ queue isolation, non-root ONNX worker, PostgreSQL metadata, and grounded explanation validation.

### Deployed-model release contract
The promoted application release is **`baseline-v3-ffpp-celebdf`** (`YuNet + EfficientNet-B0` frame-average FP32 ONNX, `baseline_v3_ffpp.onnx`, SHA-256 `41224b83e6ceb7cbb34852f9c8e1e9ba52a7dc9a626635b074750b6d0d9816a5`, YuNet SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`, threshold `0.64`, `top_k_mean(0.25)`), matching `ml/results_protocol_v1/protocol_v1_aggregate.json`. `ONNXDeepfakeEngine` supports both single-stream baseline ONNX (`["appearance"]`) and dual-stream VTT ONNX (`["appearance", "residual"]`) in mini-batches of `8` clips. The API publishes the effective, path-safe inference contract at `GET /v1/model-release`; production startup and the worker fail closed on missing or hash-mismatched artifacts.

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
- **Non-commercial research license:** Promoted FF++ `c23` weights and Celeb-DF v2 evaluations are for academic/research use only; commercial deployment requires replacing weights with commercially licensed or consented data.
- **Cross-dataset degradation:** ROC-AUC dropped `-0.2357` (`0.9896` FF++ val → `0.7539` untouched Celeb-DF v2) and FPR at the FF++ ≥95% fake-recall threshold jumped `2.14%` → `26.40%`.
- Visual-only analysis (no audio deepfake detection); sensitive to heavy compression, low resolution, and unseen synthesis generators; returns `no_face` when facial detection fails.
