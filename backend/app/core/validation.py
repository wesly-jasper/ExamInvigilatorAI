"""Strict identifier validation shared by API routes and services."""
import re
from pathlib import Path

from fastapi import HTTPException

# Single path segment: no dots, separators, drive letters (":") or ADS.
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Windows device names cannot be used as file or directory names.
WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
)
_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")


def is_safe_id(value) -> bool:
    return (
        isinstance(value, str)
        and SAFE_ID_RE.fullmatch(value) is not None
        and value.upper() not in WINDOWS_RESERVED_NAMES
    )


def to_safe_id(name: str) -> str:
    """Map an arbitrary name (e.g. a file stem with spaces) to a safe identifier."""
    candidate = _UNSAFE_CHARS_RE.sub("_", str(name)).strip("_")[:64] or "video"
    if candidate.upper() in WINDOWS_RESERVED_NAMES:
        candidate = f"v_{candidate}"
    return candidate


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
