from __future__ import annotations

from redis import Redis
from rq import Queue

from backend.app.core.config import Settings


def get_redis_connection(settings: Settings) -> Redis:
    return Redis.from_url(settings.redis_url)


def get_task_queue(settings: Settings) -> Queue:
    conn = get_redis_connection(settings)
    return Queue(name=settings.rq_queue_name, connection=conn)
