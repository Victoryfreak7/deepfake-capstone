#!/usr/bin/env python3
"""
Export the sanitized GET /v1/benchmarks payload to frontend/public/benchmarks.json
for static deployments (e.g. Vercel without a live FastAPI backend configured).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.api.v1.benchmarks import get_benchmarks  # noqa: E402


def main() -> None:
    payload = get_benchmarks(repo_root=REPO_ROOT).model_dump()
    out_path = REPO_ROOT / "frontend" / "public" / "benchmarks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote sanitized static benchmarks to {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
