"""Model versioning metadata generator for MovieFlix ML."""

from __future__ import annotations

import platform
import subprocess
from datetime import datetime, timezone
from typing import Any


def get_git_commit_hash() -> str:
    """Return short git commit hash if available, otherwise 'unknown'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def generate_version_metadata(
    model_name: str,
    hyperparameters: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    dataset_version: str = "v11",
) -> dict[str, Any]:
    """Build standardized model version metadata dictionary."""
    return {
        "model_name": model_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit_hash(),
        "dataset_version": dataset_version,
        "python_version": platform.python_version(),
        "system_platform": platform.platform(),
        "hyperparameters": hyperparameters or {},
        "metrics": metrics or {},
    }
