"""Small shared helper functions for scripts and notebooks."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def file_size_bytes(path: str | Path) -> int:
    """Return a file size in bytes, or zero when the file is absent."""
    candidate = Path(path)
    return candidate.stat().st_size if candidate.exists() else 0
