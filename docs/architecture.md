# System Architecture

This architecture reflects the implemented system across `ml/`, `backend/`, and `frontend/`.

```mermaid
flowchart LR
    U["User Browser (React + Vite)"] -->|Auth + Consent + Presigned Request| API["FastAPI API"]
    U -->|Direct Multipart Upload| S3["Private S3 / MinIO Bucket"]
    API -->|User & Job Metadata| DB["PostgreSQL"]
    API -->|Enqueue Job ID| Q["Redis + RQ Queue"]
    Q -->|Consume Job| W["Non-Root Python Worker"]
    W -->|Download to Temp Dir| S3
    W -->|Validate Magic Bytes & ffprobe| V["Media Guard (<=60s, <=1080p, <=60fps)"]
    V -->|Extract 16-Frame Face Clips| P["Face Detector + Residual Motion"]
    P -->|Appearance + Residual Tensors| ONNX["ONNX Runtime Dual-Stream VTT"]
    ONNX -->|Probability, Stream Scores, Segments| DB
    API -->|Grounded JSON Only| EXP["Explainer Service (Schema Validated + Template Fallback)"]
    EXP -->|Plain-Language Summary| U
```

## Key Design Decisions

1. **Asynchronous Queue Isolation:** Heavy video decoding and ONNX Runtime inference run in an isolated non-root Python worker via Redis/RQ, never inside HTTP request handlers.
2. **Hostile Upload Controls:** Raw uploads go directly to a private object store with size limits (`content-length-range`), are checked by file signature and `ffprobe` timeout before frame decoding, live in temporary directories deleted in `finally`, and expire after 24 hours.
3. **Source-Aware ML Pipeline:** Dataset splits group by `source_id` / DFDC `original` / official FaceForensics++ lists to prevent identity/source leakage, with an EfficientNet-B0 baseline, 3-seed ablations (`appearance_only`, `motion_only`, `fused`), cross-dataset evaluation, and validation-only calibration/thresholding.
4. **Honest & Grounded Outputs:** Verdicts use careful statistical phrasing (`likely_manipulated`, `uncertain`, `likely_authentic`, `no_face`) and optional LLM explanations are validated in code against returned timestamps and numbers with deterministic template fallback.
