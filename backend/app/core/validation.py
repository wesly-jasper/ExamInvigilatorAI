"""Strict identifier validation shared by API routes and services."""
import re
from pathlib import Path

from fastapi import HTTPException

# Single path segment: no dots, separators, drive letters (":") or ADS.
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def is_safe_id(value) -> bool:
    return isinstance(value, str) and SAFE_ID_RE.fullmatch(value) is not None


def require_safe_id(value, name: str = "id") -> str:
    """Return value if it is a safe identifier, else raise HTTP 400."""
    if not is_safe_id(value):
        raise HTTPException(status_code=400, detail=f"Invalid {name}")
    return value


def is_within(path: Path, base: Path) -> bool:
    """True if path resolves inside base (symlinks/.. resolved)."""
    try:
        return Path(path).resolve().is_relative_to(Path(base).resolve())
    except (OSError, ValueError, RuntimeError):
        return False
