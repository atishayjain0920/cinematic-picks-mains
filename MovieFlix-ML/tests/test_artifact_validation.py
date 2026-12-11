"""Tests for production ML artifact validation and portability."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.validate_artifacts import (
    check_required_files_exist,
    validate_production_artifacts,
)


def test_check_required_files_exist_raises_on_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing files"):
        check_required_files_exist(tmp_path)


def test_check_required_files_exist_raises_on_empty_file(tmp_path: Path) -> None:
    from scripts.validate_artifacts import REQUIRED_ARTIFACT_REL_PATHS

    for rel in REQUIRED_ARTIFACT_REL_PATHS:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"" if rel == "models/hybrid/hybrid_model.pkl" else b"ok")

    with pytest.raises(FileNotFoundError, match="empty \\(0-byte\\) files"):
        check_required_files_exist(tmp_path)


def test_validate_production_artifacts_succeeds() -> None:
    summary = validate_production_artifacts(run_sample_recommendation=True)
    assert summary["status"] == "ok"
    assert summary["artifact_count"] == 10
    assert summary["catalog_movies"] > 0
    assert summary["collab_catalog_overlap"] > 0
    assert pytest.approx(sum(summary["hybrid_weights"].values()), rel=1e-6) == 1.0
    assert len(summary["sample_recommendations"]) == 5
