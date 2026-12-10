"""Repository contract tests for MovieFlix ML."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_directories_exist() -> None:
    required_directories = [
        "config",
        "datasets/raw",
        "datasets/processed",
        "datasets/external",
        "notebooks",
        "scripts",
        "utils",
        "api",
        "models/content",
        "models/collaborative",
        "models/hybrid",
        "models/vectorizers",
        "artifacts",
        "evaluation",
        "logs",
        "tests",
        "docs",
    ]

    missing = [path for path in required_directories if not (ROOT / path).is_dir()]
    assert missing == []


def test_required_files_exist() -> None:
    required_files = [
        "requirements.txt",
        "environment.yml",
        "README.md",
        ".gitignore",
        "LICENSE",
        "config/config.yaml",
        "config/training.yaml",
        "config/model.yaml",
        "config/evaluation.yaml",
        "config/api.yaml",
        "api/app.py",
        "scripts/prepare_data.py",
        "scripts/train_content.py",
        "scripts/train_collaborative.py",
        "scripts/train_hybrid.py",
        "scripts/evaluate.py",
        "scripts/export_models.py",
        "scripts/benchmark.py",
        "utils/config.py",
        "utils/logger.py",
        "utils/validation.py",
        "utils/storage.py",
        "utils/versioning.py",
        "utils/experiment_tracking.py",
        "utils/embeddings.py",
        "utils/retrieval.py",
        "utils/feature_store.py",
        "utils/model_registry.py",
        "utils/cold_start.py",
        "utils/cache.py",
        "utils/monitoring.py",
        "utils/feedback.py",
        "utils/serving.py",
        "utils/benchmarking.py",
        "utils/preprocessing.py",
        "utils/feature_engineering.py",
        "utils/vectorization.py",
        "utils/recommendation.py",
        "utils/evaluation.py",
        "utils/serialization.py",
        "utils/helpers.py",
        "docs/architecture.md",
    ]

    missing = [path for path in required_files if not (ROOT / path).is_file()]
    assert missing == []
