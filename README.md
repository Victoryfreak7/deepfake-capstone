<div align="center">

# VeritasScan

**I measured why deepfake detectors fail.**

A deepfake-screening service and evaluation study that measures how an in-domain score changes on unseen data. Scores are screening signals, never forensic proof.

[**Results dashboard**](https://veritasscan-beryl.vercel.app) · [Protocol report](ml/results_protocol_v1/protocol_v1_report.md) · [Model card](ml/MODEL_CARD.md)

</div>

## Problem and approach

Detectors can look nearly perfect on the dataset they were trained for and still make unreliable calls on different generators and recording conditions. VeritasScan trains on FaceForensics++ (FF++) and evaluates once on the held-out Celeb-DF v2 set. Source-aware splits prevent identity leakage.

```mermaid
flowchart LR
  FF["FF++ train / validation"] --> M["YuNet + EfficientNet-B0"]
  M -->|"choose threshold on validation"| L["Locked release"]
  L --> C["One-time Celeb-DF v2 evaluation"]
  L --> A["Async upload screening API"]
```

## Results

| Evaluation | ROC-AUC | What it shows |
|---|---:|---|
| FF++ test, EfficientNet-B0 baseline | **0.9844** | Single-clip in-domain test (shipped model) |
| FF++ test, dual-stream VTT ablation | 0.9332 | Single-clip test; fusion trailed baseline |
| Untouched Celeb-DF v2, EfficientNet-B0 | **0.7539** | Overlapping-clip (`top_k_mean`) cross-dataset drop |

**Failure is measurable:** with the same overlapping-clip scoring on both splits, ROC-AUC fell from **0.9896** on FF++ validation to **0.7539** on Celeb-DF v2 (−0.2357). On Celeb-DF v2, the shipped threshold (`0.64`) flagged **80 of 178 real videos (44.9%, ~45%)** as manipulated (vs 10 of 140, 7.1%, on FF++ validation). At the stricter threshold chosen for 95% fake recall on FF++ validation (`0.83`), the false-positive rate rose from 2.14% on FF++ validation to **26.40%** on Celeb-DF v2.

Separately, one self-recorded night-time webcam clip, which was real, scored `0.968` and was flagged as manipulated. This is a single example, not a rate.

## Dashboard and demo

- **Results dashboard:** [Open on Vercel](https://veritasscan-beryl.vercel.app) (read-only; live uploads are not connected).
- **60-second demo video:** not published yet ([script ready](docs/demo_and_cv.md#60-second-demo-script)).

## Limitations

- The dashboard does not provide live upload inference. Local uploads require the API and ONNX worker.
- Celeb-DF v2 is now a sealed evaluation set. Any model changes must be evaluated on a **new external test set**; tuning against Celeb-DF v2 would contaminate this result.
- Visual-only screening can fail under dataset shift, night lighting, compression, low resolution, and unseen generators. Scores are not legal or forensic evidence.
- FF++ and Celeb-DF v2 are restricted to non-commercial academic/research use.

More detail: [architecture](docs/architecture.md) · [setup](docs/setup.md) · [frozen evaluation protocol](docs/evaluation_protocol_v1.md) · [full protocol report](ml/results_protocol_v1/protocol_v1_report.md)
