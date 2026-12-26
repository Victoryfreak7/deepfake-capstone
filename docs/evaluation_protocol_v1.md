# Evaluation Protocol v1 (Frozen Before Training)

> **Status:** **Frozen draft — awaiting authorized FaceForensics++ and Celeb-DF v2 dataset access.**  
> **Base Git Commit:** `da12c4f`  
> **Frozen Config Template:** `configs/protocol_v1_ffpp_celebdf.yaml`  
> **Do NOT inspect Celeb-DF scores while choosing architectures, augmentations, epochs, calibration, or thresholds.**

---

## 1. Dataset Roles & Evidence Classification

| Role | Dataset | Usage Rules |
|---|---|---|
| **Observed development evidence (NOT final headline test)** | DFDC `train_sample_videos` (`400` videos: `281` train / `59` val / `60` test) | Already observed during v1/v2 iteration (`ml/results/`, `ml/results_v2/`). Never report DFDC sample numbers as untouched final generalization. |
| **Primary train + validation** | FaceForensics++ (official `train.json` / `val.json` splits; version/compression recorded at download, e.g. `c23`) | Train **only** on official `train.json`. Choose epochs, augmentation, calibration, and thresholds **only** on official `val.json`. |
| **Untouched final external test** | Celeb-DF v2 (`List_of_testing_videos.txt`) | Evaluated **exactly once** after `model_release_id`, config SHA-256, checkpoint SHA-256, ONNX SHA-256, YuNet SHA-256, and thresholds are frozen. |
| **Secondary real-world sanity check** | `50–100` consented authentic real-world clips (diverse webcam/phone, lighting, compression, motion, glasses, backgrounds) | Reports false-positive, `uncertain`, and `no_face`/abstention rates **only**. Does **not** replace a labeled benchmark. |

### Dataset Versions & Licenses *(fill verbatim upon authorized download)*
- **FaceForensics++:** version / compression (`c23` or `c40`) = `PENDING`; license terms verified = `PENDING` (official academic request form; no redistribution of raw clips).
- **Celeb-DF v2:** test list SHA-256 = `PENDING`; sample count = `PENDING` (official `List_of_testing_videos.txt`); license terms verified = `PENDING` (no redistribution of raw clips).
- **Consented Authentic Cohort:** clip count = `PENDING` (`50–100` target); written participant/owner consent retained privately outside Git.

---

## 2. Label Mapping, Grouping & Preprocessing Lock

- **Canonical labels:** `0 = real`, `1 = fake`.
- **Celeb-DF v2 label verification:** Raw list convention (`1 = real`, `0 = synthesis` → canonical `0 = real`, `1 = fake`) is verified automatically by `detect_celebdf_label_convention()` in `ml/src/data/make_splits.py` before scoring.
- **Source/identity grouping:**
  - FaceForensics++ pairs `[id1, id2]` and derived fakes `<id1>_<id2>` / `<id2>_<id1>` stay in the same official split (`validate_manifest_no_leakage()` asserts zero cross-split overlap).
  - Celeb-DF v2 official test list is never split or trained on.
- **Preprocessing (identical across train, FF++ val, Celeb-DF test, and authentic cohort):**
  - Face detector: **YuNet** (`artifacts/models/face_detection_yunet_2023mar.onnx`, `score_threshold=0.6`, `min_face_size=40`, `face_margin=0.15`, `min_detected_frames=1`).
  - Clip sampling: `16` synchronized frames, `224×224`, `clip_stride=8`, ImageNet normalization; residual motion `|F_t - F_{t-1}|` for the secondary VTT ablation.
  - Video-level aggregation (inference): `top_k_mean` (`top_k_fraction=0.25`).
  - Training-only augmentation: `strong_webcam_aug: true` (`train_mode=False`, validation, and external test remain strictly unaugmented).
- **Random seed:** `42` (`training.seed: 42`, `splits.seed: 42`, bootstrap `seed: 42`).

---

## 3. Model Plan (Predeclared — No Open-Ended Architecture Hunting)

1. **Primary model:** **`YuNet + EfficientNet-B0` frame-average baseline** (`ml/src/training/train_baseline.py`, `label_smoothing: 0.05`, `balance_train_sampler: true`, `amp: true`).
2. **Single predeclared secondary ablation:** **`DualStreamVTT`** (`mode: fused`, `appearance_backbone: efficientnet_b0`, `pretrained_appearance: true`) using the exact same FF++ splits, preprocessing, and budget.
3. **Model-selection metric (FF++ validation only):**
   - Epoch / checkpoint selection: **FF++ validation ROC-AUC**.
   - Decision thresholds locked on **FF++ validation only**:
     - `threshold_f1`: F1-maximizing threshold on scored validation videos.
     - `threshold_recall_95`: highest threshold achieving **`>= 95%` fake recall** on scored validation videos (minimizing FPR at fixed recall).
   - Optional temperature scaling: fitted on FF++ val logits only; adopted **only** if it improves FF++ val calibration without degrading thresholded specificity after threshold re-selection.

---

## 4. System-Level Evaluation Metrics (FF++ Val & Untouched Celeb-DF)

Reported side-by-side in one table (`ml/results_protocol_v1/protocol_v1_report.md`):

- **ROC-AUC** and **PR-AUC** (`average_precision_score`).
- **Stratified bootstrap 95% confidence intervals** (`2,000` resamples, `seed=42`, preserving real/fake counts).
- **Confusion matrix** `[[TN, FP], [FN, TP]]` at both `threshold_f1` and `threshold_recall_95` (validation-selected only).
- **False-positive rate (FPR)** at the validation-selected `>= 95%` fake recall threshold.
- **Coverage & abstention:** `total_videos`, `scored_videos`, `no_face_count`, `decode_error_count`, `coverage_rate`, `no_face_rate`. Metrics are explicitly labeled **conditional on scored videos** — `no_face` clips are never silently dropped.
- **Per-manipulation-type metrics:** breakdown by manipulation category (e.g., `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`, `Celeb-synthesis`) scored against all real videos in the split.

---

## 5. Single-Shot External Evaluation & Release Lock

1. After FF++ training & validation selection, run `ml.src.evaluation.protocol_eval --stage freeze-val` to write:
   - `ml/results_protocol_v1/release_manifest.json` locking `release_id`, `git_commit`, `config_sha256`, `checkpoint_sha256`, `onnx_sha256`, `yunet_sha256`, `threshold_f1`, `threshold_recall_95`, and `target_recall`.
2. Run `ml.src.evaluation.protocol_eval --stage external-once` **exactly once**:
   - Verifies every SHA-256 hash matches `release_manifest.json`.
   - Creates `ml/results_protocol_v1/celebdf_eval.lock.json` and refuses any subsequent run unless `--allow-rerun-override` is passed explicitly.
   - Saves per-video predictions **privately** outside Git (`artifacts/private_eval/celebdf_predictions.jsonl`).
   - Saves a **sanitized aggregate JSON** (`ml/results_protocol_v1/protocol_v1_aggregate.json`, zero absolute paths or per-video records) and one Markdown comparison table (`ml/results_protocol_v1/protocol_v1_report.md`).
3. **The FF++ val → Celeb-DF drop is a primary result, not a failure to hide.**

---

## 6. Promotion Rule

- Deploy the primary baseline as **`baseline-v3-ffpp-celebdf`** if it matches or beats VTT on FF++ validation, OR if the two models' 95% bootstrap CIs overlap.
- Promote `DualStreamVTT` **only** if it clearly beats the baseline on FF++ validation with non-overlapping 95% bootstrap CIs (otherwise retain VTT in the ablation appendix and do not ship it).
- Do **not** update the live runtime release contract (`vtt-v1-dfdc-haar-fp32` in `docker-compose.yml` / `.env.example`) until final Protocol v1 artifacts are produced and verified.
