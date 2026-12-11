"""Production storage layer supporting Parquet, SciPy sparse, JSON, and Pickle."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz

from utils.logger import LOGGER


def save_dataframe_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Save a DataFrame to Apache Parquet format with fallback to pickle if engine missing."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(output_path, index=False)
        LOGGER.info(f"Saved Parquet DataFrame to {output_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    except (ImportError, ValueError) as err:
        LOGGER.warning(f"Parquet engine unavailable ({err}); falling back to pickle format.")
        pkl_path = output_path.with_suffix(".pkl")
        df.to_pickle(pkl_path)
        LOGGER.info(f"Saved Pickle DataFrame to {pkl_path}")
        return pkl_path
    return output_path


def load_dataframe_parquet(path: str | Path) -> pd.DataFrame:
    """Load a DataFrame from Apache Parquet format with fallback to pickle."""
    input_path = Path(path)
    if not input_path.exists():
        pkl_candidate = input_path.with_suffix(".pkl")
        if pkl_candidate.exists():
            return pd.read_pickle(pkl_candidate)
        raise FileNotFoundError(f"Parquet file not found: {input_path}")
    try:
        return pd.read_parquet(input_path)
    except (ImportError, ValueError):
        pkl_candidate = input_path.with_suffix(".pkl")
        if pkl_candidate.exists():
            return pd.read_pickle(pkl_candidate)
        raise


def save_sparse_matrix(matrix: csr_matrix, path: str | Path) -> Path:
    """Save a SciPy CSR sparse matrix as compressed .npz."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(output_path, matrix)
    LOGGER.info(f"Saved SciPy sparse matrix to {output_path} (shape: {matrix.shape})")
    return output_path


def load_sparse_matrix(path: str | Path) -> csr_matrix:
    """Load a SciPy CSR sparse matrix from .npz."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Sparse matrix file not found: {input_path}")
    return load_npz(input_path).tocsr()


def save_model_artifact(obj: object, path: str | Path) -> Path:
    """Save binary model artifact atomically using joblib and verify non-empty output."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
    try:
        joblib.dump(obj, tmp_path)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise OSError(f"Serialized model artifact is empty: {output_path}")
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    LOGGER.info(f"Saved model artifact to {output_path} ({output_path.stat().st_size} bytes)")
    return output_path


def load_model_artifact(path: str | Path) -> Any:
    """Load binary model artifact using joblib."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {input_path}")
    return joblib.load(input_path)


def save_json_metadata(data: dict[str, Any], path: str | Path) -> Path:
    """Save metadata payload to formatted JSON file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return output_path


def load_json_metadata(path: str | Path) -> dict[str, Any]:
    """Load metadata payload from JSON file."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"JSON metadata file not found: {input_path}")
    return json.loads(input_path.read_text(encoding="utf-8"))
