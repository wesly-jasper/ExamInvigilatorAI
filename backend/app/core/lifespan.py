import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.logger import app_logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    app_logger.info("Starting ExamInvigilatorAI...")
    from app.services.violation_service import violation_service

    try:
        # Evidence retention runs off the event loop.
        await asyncio.to_thread(violation_service.cleanup_old_evidence)
    except Exception as exc:
        app_logger.warning(f"Startup evidence cleanup failed: {exc}")

    yield

    app_logger.info("Shutting down ExamInvigilatorAI...")
