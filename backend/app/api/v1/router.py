from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1 import auth, benchmarks, dev_storage, health, jobs

v1_router = APIRouter(prefix="/v1")
v1_router.include_router(health.router)
v1_router.include_router(auth.router)
v1_router.include_router(benchmarks.router)
v1_router.include_router(jobs.router)
v1_router.include_router(dev_storage.router)
