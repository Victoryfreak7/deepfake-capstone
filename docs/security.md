# Security, Threat Model & OWASP Top 10 Review

## 1. Threat Model Summary
- **Assets protected:** User credentials & JWT sessions, private uploaded user videos in S3/MinIO, inference job records & results, server-side LLM API key (if configured), worker host CPU/RAM/filesystem.
- **Trust boundaries:**
  1. Untrusted browser -> FastAPI (`JWT auth`, rate limiting, CORS allowlist, input schemas).
  2. Untrusted file bytes -> Private S3/MinIO via size-limited presigned POST (`content-length-range`).
  3. Untrusted video container -> Non-root RQ worker (`magic bytes`, `ffprobe` timeout, codec/resolution/FPS/duration caps, temporary dir cleaned in `finally`).
  4. Untrusted LLM output -> Grounded schema/timestamp/number validator with deterministic template fallback.

## 2. OWASP Top 10 (2021) Mapping

| ID | Category | Status | Code Evidence | Notes / Remaining Risks |
|---|---|---|---|---|
| **A01** | Broken Access Control | Mitigated | `get_owned_job()` in `backend/app/api/deps.py` enforces `job.owner_id == current_user.id` on `GET`, `POST /start`, `GET /video-url`, `POST /explain`, and `DELETE`. | Returns `404` on foreign IDs to avoid IDOR enumeration. |
| **A02** | Cryptographic Failures | Mitigated (prod config required) | `bcrypt` password hashing (`rounds=12`) and HS256 JWTs (`backend/app/core/security.py`); production startup refuses default `JWT_SECRET_KEY`. | Deploy behind HTTPS reverse proxy (TLS); set strong random `JWT_SECRET_KEY`. |
| **A03** | Injection | Mitigated | SQLAlchemy parameterized ORM queries (`backend/app/db/models.py`), `subprocess.run([...])` list args (no `shell=True`) in `validation.py` and `eval_robustness.py`. | Keep React JSX auto-escaping; never inject raw HTML. |
| **A04** | Insecure Design | Mitigated | Explicit `consent=true` gate (`POST /v1/jobs`), queue isolation (`backend/app/worker/tasks.py`), 24h `expires_at` + `cleanup_cli.py`, strict upload bounds (`<=60s`, `<=1080p`, `<=60fps`). | Presigned S3 URLs expire in 300s; schedule `cleanup_cli.py` via cron/systemd. |
| **A05** | Security Misconfiguration | Mitigated | Strict `CORS_ORIGINS`, non-root Docker users (`appuser`, `worker`, `nginx`), `no-new-privileges`, `mem_limit: 2g`, private S3 bucket policy. | Ensure `.env` stays untracked and S3 Block Public Access is ON in AWS. |
| **A06** | Vulnerable & Outdated Components | Automated check documented | Exact pinned `requirements.txt` and `package.json`; CI workflow runs lint/tests/build. | Run `pip-audit`, `npm audit`, and `trivy image` regularly before deploys. |
| **A07** | Identification & Auth Failures | Mitigated | Rate-limited `/v1/auth/register` (`10/min`) and `/v1/auth/login` (`20/min`), short-lived 30-min JWTs. | **Remaining Risk 1:** JWT is stored in `sessionStorage` in the SPA rather than an `HttpOnly` cookie, leaving it readable if an XSS flaw were ever introduced. |
| **A08** | Software & Data Integrity Failures | Mitigated | Magic-byte container verification before `ffprobe` (`inspect_magic_signature`), ONNX parity verification (`atol=1e-4`), pinned GitHub Actions. | Verify trained weights checksums before mounting into worker. |
| **A09** | Security Logging & Monitoring Failures | Partially mitigated | Structured worker/explainer logging (`latency_ms`, `estimated_cost_usd`, validation failures). | **Remaining Risk 2:** Centralized CloudWatch log alerts & failed-login anomaly alerts require AWS deployment setup. |
| **A10** | SSRF | Mitigated | Backend does not fetch user-supplied URLs; S3 endpoints and `EXPLAINER_BASE_URL` are server-configured env vars only. | Validate any future webhook integrations against allowlists. |

## 3. Dependency, Container & OWASP ZAP Checks

Run dependency and image checks locally or in CI:
```bash
# Python dependency vulnerability scan
pip install pip-audit
pip-audit -r ml/requirements.txt -r backend/requirements.txt

# Frontend dependency audit
cd frontend && npm audit

# Container image scan (requires Trivy)
trivy image deepfake-api:ci
trivy image deepfake-worker:ci
```

Run an **OWASP ZAP Baseline Scan** **only against your own local or staging deployment** (never against third-party hosts):
```bash
docker run --rm -t ghcr.io/zaproxy/zaproxy:stable \
  zap-baseline.py -t http://host.docker.internal:3000 -r zap_report.html
```
