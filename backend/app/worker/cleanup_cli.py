from __future__ import annotations

import logging

from backend.app.core.config import get_settings
from backend.app.core.storage import get_storage_backend
from backend.app.db.session import SessionLocal
from backend.app.services.cleanup import cleanup_expired_jobs

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    storage = get_storage_backend(settings)
    db = SessionLocal()
    try:
        deleted = cleanup_expired_jobs(db, storage)
        logger.info("Cleaned up %d expired jobs.", deleted)
    finally:
        db.close()


if __name__ == "__main__":
    main()
