# Kaggle Scale-Up Runbook (YuNet + Larger Diverse Datasets)

This runbook documents how to move beyond the 400-video DFDC sample (`48` real training videos) on a Kaggle GPU using **YuNet** face detection and `configs/scaleup_kaggle.yaml`.

> **Status:** Cross-dataset `FaceForensics++ → Celeb-DF v2` evaluation and multi-part scale-up training remain **pending** official dataset access and GPU execution. Do not commit raw videos, `.pt` checkpoints, `.onnx` weights, or private dataset paths to Git.

## 1. Why Scale-Up Is Required (Measured Gaps on DFDC 400-Video Sample)
The saved v1 (`ml/results/`) and v2 (`ml/results_v2/`) runs isolate three concrete bottlenecks:
1. **Tiny real-class training set (`48` real videos):** On a self-recorded MacBook `.mov` webcam clip (`16/16` faces detected cleanly by both Haar and YuNet), models trained on `train=281` (`48` real, `233` fake) scored `0.9924` (v1 fused), `0.8566` (v1 baseline Haar), `0.4665` (v2 baseline YuNet — uncertain at `0.5`, above DFDC val thr `0.21`), `0.9913` (v2 `appearance_only`), and `0.7534` (v2 `fused`).
2. **Motion stream under-training:** With 281 training videos, v1 3-seed `motion_only` collapsed to majority-class predictions (`ROC-AUC 0.6542 ± 0.0450`, `accuracy 0.7500`, `specificity 0.0000`), and v2 `fused` showed `motion_probs` flat near `~0.60`, causing `fused` to trail `appearance_only` in both v1 (`0.8594` vs `0.8880`) and v2 (`0.8259` vs `0.8770`).
3. **Small validation set calibration:** On 51–59 validation videos, temperature scaling on v1 `vtt_fused_seed999` produced `T=4.366096`, worsening test ECE from `0.118151` to `0.197302`.

YuNet already solved the Haar face-detection bottleneck (`8 val / 4 test` `no_face` and `26/60` `height_240` failures in v1 → `0 val / 0 test` `no_face` across all `400/400` videos in v2, with EfficientNet-B0 val ROC-AUC rising `0.8861` → `0.9333`).

## 2. Target Datasets & Official Access
Target **500–1,000+ diverse real videos** (multiple cameras, lighting conditions, ethnicities, and compression levels) rather than more copies of the same actors:
- **DFDC multi-part / full:** Download official parts with `metadata.json`; keep `original` grouping enabled in `make_splits.py` so real videos and their derived fakes never split across train/val/test.
- **FaceForensics++ (official splits):** Populate `paths.ffpp_root` and `paths.ffpp_splits_dir` (containing `train.json`, `val.json`, `test.json`) in `configs/ffpp_celebdf_template.yaml` or `configs/scaleup_kaggle.yaml`.
- **Celeb-DF v2 (zero-shot test only):** Populate `paths.celebdf_root` and `paths.celebdf_test_list` (`List_of_testing_videos.txt`). `make_splits.py` verifies the raw inverse label convention (`1` real / `0` synthesis → canonical `0` real / `1` fake) before writing rows.

## 3. Scale-Up Configuration (`configs/scaleup_kaggle.yaml`)
Key settings in `configs/scaleup_kaggle.yaml` (all dataset paths start as `null` until populated on Kaggle):
- **Output / cache separation:** `paths.manifest_path: ml/data/manifest_scaleup.csv`, `paths.results_dir: ml/results_scaleup`, `paths.checkpoints_dir: ml/results_scaleup/checkpoints`, `preprocessing.cache_dir: ml/data/clip_cache_scaleup`.
- **Face detection:** `face_detector: yunet`, `yunet_model_path: artifacts/models/face_detection_yunet_2023mar.onnx`, `face_score_threshold: 0.6`.
- **Augmentation (train-only):** `strong_webcam_aug: true` (`train_mode=False` / val / test remain untouched).
- **Model:** `mode: fused`, `appearance_backbone: efficientnet_b0`, `pretrained_appearance: true`, `dropout: 0.15`, `aux_loss_weight: 0.3`.
- **Training:** `epochs: 20`, `batch_size: 8`, `learning_rate: 0.0002`, `weight_decay: 0.0001`, `early_stopping_patience: 5`, `use_class_weights: true`, `balance_train_sampler: true`, `label_smoothing: 0.05`, `amp: true`, `ablation_seeds: [42, 123, 999]`, `num_workers: 2`, `log_every_steps: 25`.

## 4. Turnkey 1-Command Kaggle Runner (`scripts/run_scaleup_kaggle.py`)
After cloning/pulling this repo on Kaggle and attaching one or more DFDC part folders (`dfdc_train_part_*`), FaceForensics++ (official `train.json`/`val.json`/`test.json`), and/or Celeb-DF v2 (`List_of_testing_videos.txt`) via **Add Input**, run:

```bash
!cd /kaggle/working/deepfake-capstone && python -u scripts/run_scaleup_kaggle.py --dry-run
!cd /kaggle/working/deepfake-capstone && python -u scripts/run_scaleup_kaggle.py
```

The runner auto-discovers every attached dataset under `/kaggle/input`, merges multiple DFDC parts via `dfdc_roots` in one shared Union-Find source/identity graph so no `original` video crosses splits, downloads `face_detection_yunet_2023mar.onnx` if missing, trains baseline + `appearance_only` + `fused` (add `--run-ablations` for all 3 seeds), runs `cross_dataset.py` automatically when both FF++ and Celeb-DF v2 are present, runs robustness + calibration + ONNX exports + model card, and archives `/kaggle/working/capstone_scaleup_outputs.tar.gz`.

## 5. Manual Kaggle GPU Execution Steps
1. **Verify YuNet model file** is placed at `artifacts/models/face_detection_yunet_2023mar.onnx` (not committed to Git).
2. **Build leakage-free manifest CSV** and inspect the simulated random-split leakage report:
   ```bash
   python -m ml.src.data.make_splits --config configs/scaleup_kaggle.yaml
   ```
   Confirm `0` cross-split `source_id` / `original_id` overlaps and inspect real vs fake counts per split.
3. **Train EfficientNet-B0 frame-averaging baseline:**
   ```bash
   python -m ml.src.training.train_baseline --config configs/scaleup_kaggle.yaml
   ```
4. **Run 3-seed VTT ablations (`appearance_only`, `motion_only`, `fused`):**
   ```bash
   python -m ml.src.training.run_ablations --config configs/scaleup_kaggle.yaml
   ```
5. **Run zero-shot cross-dataset eval (once FF++ & Celeb-DF v2 access is ready):**
   ```bash
   python -m ml.src.evaluation.cross_dataset --config configs/ffpp_celebdf_template.yaml
   ```
6. **Run `ffmpeg` robustness suite (using the val-selected checkpoint and threshold):**
   ```bash
   python -m ml.src.evaluation.eval_robustness \
     --config configs/scaleup_kaggle.yaml \
     --checkpoint <best_val_checkpoint.pt> \
     --threshold <val_threshold>
   ```
7. **Fit validation temperature scaling + re-select scaled validation threshold, then rebuild model card:**
   ```bash
   python -m ml.src.evaluation.calibration --run-json <best_val_run.json>
   python -m ml.src.evaluation.build_model_card
   ```
8. **Export ONNX + INT8 + parity & CPU benchmark:**
   - For VTT checkpoints: `python -m ml.src.inference.export_onnx --config configs/scaleup_kaggle.yaml --checkpoint <best_val_vtt.pt>`
   - For EfficientNet-B0 YuNet baseline checkpoints:
     ```bash
     python scripts/export_baseline_onnx.py \
       --config configs/scaleup_kaggle.yaml \
       --checkpoint ml/results_scaleup/checkpoints/baseline_efficientnet_b0.pt \
       --fp32-out artifacts/baseline_yunet.onnx \
       --int8-out artifacts/baseline_yunet.int8.onnx \
       --benchmark-out ml/results_scaleup/onnx_benchmark.json
     ```
     (Optional `--val-npz <path>` also computes PyTorch/FP32/INT8 ROC-AUC comparison; `--runs` defaults to `50`.)

## 5. Promotion Checklist Before Serving a New Model
- [ ] Zero `source_id` / `original_id` leakage verified by `make_splits.py`.
- [ ] Real training count substantially exceeds DFDC sample (`48`), with broad camera/lighting diversity.
- [ ] Face-detection `no_face` rate checked on both clean and `height_240` clips.
- [ ] Threshold and temperature fit strictly on validation; confirm post-scaling test ECE improves (do not blindly ship temperature scaling if ECE worsens).
- [ ] Compare `fused` honestly against `appearance_only` and EfficientNet-B0 baseline across 3 seeds — only promote `fused` if it beats or justifies added complexity.
- [ ] Spot-check consented real webcam `.mov`/`.mp4` clips from unseen cameras before lowering thresholds.
- [ ] Verify PyTorch-vs-ONNX parity passes `atol = 0.0001` and strip absolute `/kaggle/input/...` paths from any JSON summaries shared externally.

## 6. What to Commit vs Keep Out of Git
- **Commit:** Small JSON summaries, Markdown reports, plots (`roc_curve.png`, `reliability_diagram.png`, `confusion_matrix.png`, `robustness_plot.png`), regenerated `ml/MODEL_CARD.md`, and YAML configs without secrets or personal paths.
- **Never commit:** Raw datasets/videos (`.mp4`, `.mov`, `.webm`), cached tensors (`.npz`), model weights (`.pt`, `.onnx`), or `.env` files.
