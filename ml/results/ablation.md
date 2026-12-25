# Dual-Stream VTT Ablation Results

All modes share the same leakage-free manifest splits, 16-frame preprocessing, and training budget.

| Model / Mode | Seeds | Accuracy | ROC-AUC | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 Baseline | 1 (42) | 0.9464 | 0.9507 | 0.9333 | 1.0000 | 0.7857 | 0.9655 |
| VTT (`appearance_only`) | 3 | 0.8810 ± 0.0084 | 0.8880 ± 0.0096 | 0.8787 ± 0.0089 | 0.9762 ± 0.0000 | 0.5952 ± 0.0337 | 0.9248 ± 0.0049 |
| VTT (`motion_only`) | 3 | 0.7500 ± 0.0000 | 0.6542 ± 0.0450 | 0.7500 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.8571 ± 0.0000 |
| VTT (`fused`) | 3 | 0.8750 ± 0.0146 | 0.8594 ± 0.0375 | 0.8675 ± 0.0168 | 0.9841 ± 0.0112 | 0.5476 ± 0.0673 | 0.9220 ± 0.0085 |

**Finding:** `fused` did **not** beat `appearance_only` on mean test ROC-AUC (delta = -0.0286).
