from fastapi import FastAPI

from app.middleware.cors import setup_cors
from app.middleware.logging import LoggingMiddleware
from app.middleware.upload_limit import UploadLimitMiddleware


def setup_middlewares(app: FastAPI) -> None:
    # Added first = innermost, so CORS headers still wrap its 413 responses.
    app.add_middleware(UploadLimitMiddleware)
    setup_cors(app)

    app.add_middleware(LoggingMiddleware)
