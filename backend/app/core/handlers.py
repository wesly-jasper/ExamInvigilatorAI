from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config.settings import settings
from app.core.exceptions import AppException
from app.core.logger import app_logger


def _error_body(message: str) -> dict:
    # "detail" matches FastAPI's HTTPException body, which clients already read.
    return {"success": False, "detail": message, "message": message, "error": None}


def _cors_headers(request: Request) -> dict:
    """Unhandled errors are answered outside CORSMiddleware, so add its headers here."""
    origin = request.headers.get("origin")
    origins = settings.cors_origins
    if not origin or not ("*" in origins or origin in origins):
        return {}
    return {"Access-Control-Allow-Origin": origin, "Access-Control-Allow-Credentials": "true", "Vary": "Origin"}


def register_exception_handlers(app: FastAPI):

    @app.exception_handler(AppException)
    async def app_exception_handler(
        request: Request,
        exc: AppException,
    ):
        app_logger.error(exc.message)

        return JSONResponse(status_code=exc.status_code, content=_error_body(exc.message))

    @app.exception_handler(Exception)
    async def global_exception_handler(
        request: Request,
        exc: Exception,
    ):
        app_logger.exception(exc)

        return JSONResponse(
            status_code=500,
            content=_error_body("Internal Server Error"),
            headers=_cors_headers(request),
        )
