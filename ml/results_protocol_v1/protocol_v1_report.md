# Protocol v1 Evaluation Report: FF++ Validation vs Untouched Celeb-DF v2

- **Release ID:** `baseline-v3-ffpp-celebdf`
- **Git Commit:** `a4c5997db9a2f55f0226e7793fde9c736c867e92`
- **ONNX SHA-256:** `41224b83e6ceb7cbb34852f9c8e1e9ba52a7dc9a626635b074750b6d0d9816a5`
- **Threshold (val F1):** `0.64` | **Threshold (val ≥95% fake recall):** `0.829718`
- **Scope:** Classification metrics are **conditional on scored videos**; coverage and `no_face` counts are reported explicitly.

| Metric | FF++ Validation | Celeb-DF v2 (Untouched Once) | Delta (Ext - Val) |
|---|---:|---:|---:|
| Total / Scored Videos | 700 / 700 | 518 / 518 | — |
| Coverage / `no_face` Rate | 1.0000 / 0.0000 | 1.0000 / 0.0000 | — |
| ROC-AUC (95% CI) | 0.9896 [0.9826, 0.9953] | 0.7539 [0.7124, 0.7949] | -0.2357 |
| PR-AUC (95% CI) | 0.9975 [0.9957, 0.9989] | 0.8585 [0.8313, 0.8843] | -0.1389 |
| F1 @ val-F1 thr | 0.9794 | 0.7861 | -0.1933 |
| Confusion Matrix @ val-F1 thr | `[[130, 10], [13, 547]]` | `[[98, 80], [68, 272]]` | — |
| FPR @ val ≥95% recall thr | 0.0214 | 0.2640 | +0.2426 |
| Recall @ val ≥95% recall thr | 0.9500 | 0.6059 | -0.3441 |
| Confusion Matrix @ val ≥95% recall thr | `[[137, 3], [28, 532]]` | `[[131, 47], [134, 206]]` | — |

## Per-Manipulation Breakdown (Conditional on Scored Videos)

| Split | Manipulation | Scored / Total Fake | `no_face` | ROC-AUC | PR-AUC | Recall @ val-F1 thr |
|---|---|---:|---:|---:|---:|---:|
| FF++ val | `Deepfakes` | 140 / 140 | 0 | 0.9954 | 0.9948 | 1.0000 |
| FF++ val | `Face2Face` | 140 / 140 | 0 | 0.9921 | 0.9937 | 0.9786 |
| FF++ val | `FaceSwap` | 140 / 140 | 0 | 0.9983 | 0.9982 | 1.0000 |
| FF++ val | `NeuralTextures` | 140 / 140 | 0 | 0.9724 | 0.9775 | 0.9286 |
| Celeb-DF v2 | `Celeb-synthesis` | 340 / 340 | 0 | 0.7539 | 0.8585 | 0.8000 |

The FF++ validation → Celeb-DF v2 shift is a primary result reflecting cross-dataset generalization limits.
