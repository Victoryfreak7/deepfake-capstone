# Deepfake Detector Capstone

Reproducible dual-stream Vision-Temporal Transformer (VTT) deepfake screening pipeline, ONNX inference engine, private queued FastAPI/PostgreSQL/Redis/MinIO service, and React TypeScript demo.

> **Verification Status:** All pipeline code, leakage checks, model architectures, ONNX export/parity, upload security guards, grounded explainer, frontend UI, Docker setup, and automated tests are implemented and verified locally with synthetic/dummy-ONNX test runs. **Full dataset training and benchmark metrics remain pending** until executed on your Kaggle/Colab GPU environment with DFDC, FaceForensics++, and Celeb-DF v2 access. No prior unverified numbers (e.g., `85.4%` / `96%`) are claimed.

## Architecture
See [docs/architecture.md](docs/architecture.md) for the full system diagram covering browser upload via presigned POST, Redis/RQ queue isolation, non-root ONNX worker, PostgreSQL metadata, and grounded explanation validation.

## Repository Structure
- `configs/default.yaml` — Central config for dataset paths, preprocessing, model modes, training, inference, and robustness.
- `ml/` — Leakage-free manifest builder (`make_splits.py`), synchronized 16-frame preprocessing & residual motion, EfficientNet-B0 baseline, Dual-Stream VTT (`appearance_only`, `motion_only`, `fused`), 3-seed ablations, FF++ -> Celeb-DF v2 evaluation, `ffmpeg` robustness, validation temperature scaling, ONNX export/INT8 quantization, and JSON-driven `MODEL_CARD.md` generator.
- `backend/` — FastAPI API, JWT auth, strict job ownership checks, hostile media validation (magic bytes + `ffprobe` timeout), non-root RQ worker, 24h expiry cleanup, and schema/timestamp-validated LLM explainer with template fallback.
- `frontend/` — Vite + React + TypeScript + Tailwind SPA with auth, explicit consent, upload progress, polling, careful verdict wording, clickable suspicious-segment video timeline, and permanent deletion.
- `docs/` — Architecture, OWASP Top 10 threat model ([docs/security.md](docs/security.md)), reproducibility ([docs/reproducibility.md](docs/reproducibility.md)), setup ([docs/setup.md](docs/setup.md)), AWS deployment ([docs/deployment_aws.md](docs/deployment_aws.md)), and demo/CV templates ([docs/demo_and_cv.md](docs/demo_and_cv.md)).

## Quickstart
See [docs/setup.md](docs/setup.md) for local virtual environment testing and `docker compose up --build`.

## Limitations
- Outputs are statistical screening scores, **never forensic or legal proof**.
- Visual-only analysis (no audio deepfake detection); sensitive to heavy compression, low resolution, and domain shift; returns `no_face` when facial detection fails.
