# Demo Script and CV Bullets

## 60-second demo script

- **0:00–0:10 — Problem:** “I measured why deepfake detectors fail. A model can score near 0.99 in-domain and fall sharply on unseen data.”
- **0:10–0:25 — Dashboard:** Open the [results dashboard](https://veritasscan-beryl.vercel.app), show the FF++ and Celeb-DF v2 results, and clarify that this hosted page is a read-only dashboard.
- **0:25–0:40 — System:** Walk through the upload architecture and explain that the local service validates uploads, queues inference asynchronously, and deletes stored media.
- **0:40–0:52 — Failure:** “On Celeb-DF, 45% of real videos were flagged at the shipped threshold. My own real night-time clip was also flagged.” Show the 0.9896 to 0.7539 ROC-AUC drop and the 26.40% false-positive rate at the stricter FF++ operating point.
- **0:52–1:00 — Limit:** “Celeb-DF v2 stays untouched for future tuning. The next model iteration needs a new external test set.”

## CV bullets

- Built an async deepfake-screening service (FastAPI, Redis/RQ, PostgreSQL, React, ONNX Runtime, Docker) with validated uploads and automatic deletion.
- Evaluated cross-dataset generalisation (FaceForensics++ → Celeb-DF v2): ROC-AUC fell from 0.99 in-domain to 0.75 on unseen data.
- Shipped an EfficientNet-B0 baseline after it outperformed a dual-stream transformer (0.98 vs 0.93 test AUC).

## Evaluation guardrail

Celeb-DF v2 was evaluated once under the frozen Protocol v1 and must remain untouched. Further model development should use a new external test set; no model tuning was performed as part of this documentation update.
