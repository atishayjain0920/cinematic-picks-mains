"""Serialization compatibility layer delegating to utils.storage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.storage import load_json_metadata, save_json_metadata, save_model_artifact, load_model_artifact


def save_artifact(obj: object, path: str | Path) -> Path:
    """Persist an object with joblib and return the written path."""
    return save_model_artifact(obj, path)


def load_artifact(path: str | Path) -> object:
    """Load a joblib artifact from disk."""
    return load_model_artifact(path)


def save_json(payload: dict[str, Any], path: str | Path) -> Path:
    """Write a JSON payload with stable formatting and return the path."""
    return save_json_metadata(payload, path)


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON payload from disk."""
    return load_json_metadata(path)
