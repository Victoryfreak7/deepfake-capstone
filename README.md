<div align="center">

# VeritasScan

**I measured why deepfake detectors fail.**

A deepfake-screening service and evaluation study that measures how a strong in-domain score changes on unseen data. Scores are screening signals, never forensic proof.

[**Results dashboard**](https://veritasscan-beryl.vercel.app) · [Protocol report](ml/results_protocol_v1/protocol_v1_report.md) · [Model card](ml/MODEL_CARD.md)

</div>

## Problem and approach

Detectors can look nearly perfect on the dataset they were trained for and still make unreliable calls on different generators and recording conditions. VeritasScan trains on FaceForensics++ (FF++) and evaluates once on the held-out Celeb-DF v2 set. Source-aware splits prevent identity leakage.

```mermaid
flowchart LR
  FF[FF++ train / validation] --> M[YuNet + EfficientNet-B0]
  M -->|choose threshold on validation| L[Locked release]
  L --> C[One-time Celeb-DF v2 evaluation]
  L --> A[Async upload screening API]
```

## Results

| Evaluation | ROC-AUC | What it shows |
|---|---:|---|
| FF++ validation, EfficientNet-B0 | **0.9896** | Strong in-domain score |
| FF++ test, dual-stream VTT ablation | 0.9332 | More complex fusion did worse than the baseline (0.9844 test AUC) |
| Untouched Celeb-DF v2, EfficientNet-B0 | **0.7539** | A 0.2357 AUC drop on unseen data |

**Failure is measurable:** at the FF++ threshold selected for at least 95% fake recall, false-positive rate rose from 2.14% on FF++ validation to **26.40% on Celeb-DF v2**. A separate night-time lighting diagnostic also failed: **45% false-positive rate**. Night-time footage can be incorrectly flagged as manipulated.

## Screenshots and demo

- **Screenshots:** [Open the results dashboard](https://veritasscan-beryl.vercel.app) (the hosted page is a read-only dashboard; live uploads are not connected).
- **60-second demo video:** not published yet. The [60-second recording script](docs/demo_and_cv.md#60-second-demo-script) is ready to record.

## Limitations

- The dashboard does not provide live upload inference. Local uploads require the API and ONNX worker.
- The night-time diagnostic is limited evidence and should not be generalized beyond the tested clips.
- Celeb-DF v2 is now a sealed evaluation set. Any model changes must be evaluated on a **new external test set**; tuning against Celeb-DF v2 would contaminate this result.
- Visual-only screening can fail under dataset shift, night lighting, compression, low resolution, and unseen generators. Scores are not legal or forensic evidence.
- FF++ and Celeb-DF v2 are restricted to non-commercial academic/research use.

More detail: [architecture](docs/architecture.md) · [setup](docs/setup.md) · [frozen evaluation protocol](docs/evaluation_protocol_v1.md) · [full protocol report](ml/results_protocol_v1/protocol_v1_report.md)
