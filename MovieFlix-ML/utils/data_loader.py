"""Data loading interfaces for MovieFlix ML datasets."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from utils.storage import load_dataframe_parquet


def load_csv(path: str | Path, **read_csv_kwargs: object) -> pd.DataFrame:
    """Load a CSV file with a consistent repository-level entry point."""
    return pd.read_csv(Path(path), **read_csv_kwargs)


def load_parquet(path: str | Path) -> pd.DataFrame:
    """Load a Parquet DataFrame from disk."""
    return load_dataframe_parquet(path)


def load_pickle(path: str | Path) -> pd.DataFrame:
    """Load a pickled pandas DataFrame from disk."""
    return pd.read_pickle(Path(path))


def require_file(path: str | Path) -> Path:
    """Return a path if it exists, otherwise raise a clear error."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Required file does not exist: {resolved}")
    return resolved
