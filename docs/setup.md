# Local Setup & Verification Guide

## Prerequisites
- Python 3.12 (`uv` recommended)
- Node.js 22+
- `ffmpeg` and `ffprobe` on `PATH`
- Docker & Docker Compose (for running full stack locally)

## 1. Local Python & Tests
```bash
cp .env.example .env
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r ml/requirements.txt -r backend/requirements.txt
.venv/bin/ruff check ml/src ml/tests backend/app backend/tests
.venv/bin/pytest -q
```

To include the optional real-face end-to-end test using your own consented video clip:
```bash
DEEPFAKE_TEST_FACE_CLIP=/path/to/your_consented_face_clip.mp4 .venv/bin/pytest backend/tests/test_e2e_worker_dummy_onnx.py -q
```

## 2. Frontend Dev Server
```bash
cd frontend
npm install
npm run typecheck
npm run build
npm run dev
```

## 3. Full Stack via Docker Compose
1. Place trained `vtt_detector.onnx` inside `./artifacts/vtt_detector.onnx` (or export a dummy/trained ONNX file via `ml/src/inference/export_onnx.py` for local smoke testing).
2. Set secure credentials in `.env`.
3. Start PostgreSQL, Redis, MinIO, FastAPI API, non-root RQ worker, and React frontend:
```bash
docker compose up --build
```
- Frontend: `http://localhost:3000`
- API docs: `http://localhost:8000/docs`
- MinIO console: `http://localhost:9001`
- Scheduled 24h cleanup (cron):
  ```bash
  docker compose exec api python -m backend.app.worker.cleanup_cli
  ```
