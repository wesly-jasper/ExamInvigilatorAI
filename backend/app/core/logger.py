import sys

from loguru import logger

from app.config.settings import resolve_project_path, settings

# Resolve against the project root, never the current working directory.
LOG_DIR = resolve_project_path(settings.LOG_DIR)
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger.remove()

logger.add(
    sys.stdout,
    level="DEBUG" if settings.DEBUG else "INFO",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
)

logger.add(
    LOG_DIR / "app.log",
    rotation="10 MB",
    retention="7 days",
    level="INFO",
)

app_logger = logger
