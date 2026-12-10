"""Centralized YAML configuration loader for MovieFlix ML.

Configuration Precedence Hierarchy:
    1. ProjectConfig Default Values (hardcoded sensible defaults)
    2. Global config/config.yaml (project metadata, base directory paths)
    3. Specialized YAML files (training.yaml, model.yaml, evaluation.yaml, api.yaml)
    4. Typed Validation (ProjectConfig.__post_init__ validation)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


ALLOWED_CONTENT_ALGORITHMS = {"brute", "kd_tree", "ball_tree", "auto"}


@dataclass(frozen=True)
class ProjectConfig:
    """Dataclass holding all resolved project configuration and paths."""

    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    config_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1] / "config")
    
    # Metadata & core settings
    project_name: str = "movieflix-ml"
    version: str = "1.0.0"

    # Path mappings
    raw_data_dir_rel: str = "datasets/raw"
    processed_data_dir_rel: str = "datasets/processed"
    external_data_dir_rel: str = "datasets/external"
    models_dir_rel: str = "models"
    artifacts_dir_rel: str = "artifacts"
    evaluation_dir_rel: str = "evaluation"
    logs_dir_rel: str = "logs"
    registry_dir_rel: str = "models/registry"
    feature_store_dir_rel: str = "datasets/feature_store"

    # Ingestion & training
    ratings_chunk_size: int = 1_000_000
    tmdb_chunk_size: int = 100_000
    tags_chunk_size: int = 250_000
    max_ratings_interactions: int | None = None
    random_state: int = 42
    max_tags_per_movie: int = 25
    memory_downcast: bool = True
    validate_on_load: bool = True

    # Hyperparameters
    content_max_features: int = 120_000
    content_min_df: int = 2
    content_max_df: float = 0.95
    content_ngram_range: tuple[int, int] = (1, 2)
    content_n_neighbors: int = 31
    content_metric: str = "cosine"
    content_algorithm: str = "brute"
    
    svd_n_components: int = 32
    svd_random_state: int = 42

    # Hybrid weights
    content_weight: float = 0.50
    collaborative_weight: float = 0.25
    popularity_weight: float = 0.15
    freshness_weight: float = 0.10

    # Popularity weights
    popular_vote_weight: float = 0.5
    popular_rating_count_weight: float = 0.5

    # Evaluation
    eval_sample_size: int = 100
    eval_k: int = 10
    eval_candidate_multiplier: int = 8
    eval_metrics: list[str] = field(
        default_factory=lambda: [
            "precision_at_k",
            "recall_at_k",
            "map_at_k",
            "mrr_at_k",
            "ndcg_at_k",
            "coverage",
            "novelty",
            "diversity",
        ]
    )

    # API & Serving
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_cors_origins: list[str] = field(default_factory=lambda: ["*"])
    cache_enabled: bool = True
    cache_max_size: int = 1000
    cache_ttl_seconds: int = 3600
    api_default_top_n: int = 10
    api_default_strategy: str = "hybrid"

    def __post_init__(self) -> None:
        """Validate all loaded configuration values."""
        if not self.project_name or not isinstance(self.project_name, str):
            raise ValueError(f"project_name must be a non-empty string, got {self.project_name!r}")
        
        if not self.version or not isinstance(self.version, str):
            raise ValueError(f"version must be a non-empty string, got {self.version!r}")

        # Chunk sizes and counts validation
        if self.ratings_chunk_size <= 0:
            raise ValueError(f"ratings_chunk_size must be positive, got {self.ratings_chunk_size}")
        if self.tmdb_chunk_size <= 0:
            raise ValueError(f"tmdb_chunk_size must be positive, got {self.tmdb_chunk_size}")
        if self.tags_chunk_size <= 0:
            raise ValueError(f"tags_chunk_size must be positive, got {self.tags_chunk_size}")
        if self.max_tags_per_movie <= 0:
            raise ValueError(f"max_tags_per_movie must be positive, got {self.max_tags_per_movie}")
        if self.max_ratings_interactions is not None and self.max_ratings_interactions <= 0:
            raise ValueError(f"max_ratings_interactions must be positive if set, got {self.max_ratings_interactions}")

        # Model hyperparameters validation
        if self.content_max_features <= 0:
            raise ValueError(f"content_max_features must be positive, got {self.content_max_features}")
        if self.content_min_df < 1:
            raise ValueError(f"content_min_df must be at least 1, got {self.content_min_df}")
        if not (0 < self.content_max_df <= 1.0):
            raise ValueError(f"content_max_df must be in range (0, 1.0], got {self.content_max_df}")
        if not (isinstance(self.content_ngram_range, tuple) and len(self.content_ngram_range) == 2 and self.content_ngram_range[0] <= self.content_ngram_range[1]):
            raise ValueError(f"content_ngram_range must be a tuple of (min_n, max_n) with min_n <= max_n, got {self.content_ngram_range!r}")
        if self.content_n_neighbors <= 0:
            raise ValueError(f"content_n_neighbors must be positive, got {self.content_n_neighbors}")
        if self.content_algorithm not in ALLOWED_CONTENT_ALGORITHMS:
            raise ValueError(f"content_algorithm {self.content_algorithm!r} is invalid; supported: {sorted(ALLOWED_CONTENT_ALGORITHMS)}")

        if self.svd_n_components <= 0:
            raise ValueError(f"svd_n_components must be positive, got {self.svd_n_components}")

        # Hybrid weights validation
        weights = [self.content_weight, self.collaborative_weight, self.popularity_weight, self.freshness_weight]
        for w_name, w_val in [
            ("content_weight", self.content_weight),
            ("collaborative_weight", self.collaborative_weight),
            ("popularity_weight", self.popularity_weight),
            ("freshness_weight", self.freshness_weight),
        ]:
            if not isinstance(w_val, (int, float)) or w_val < 0.0:
                raise ValueError(f"{w_name} must be a non-negative number, got {w_val!r}")

        total_weight = sum(weights)
        if abs(total_weight - 1.0) > 1e-4:
            raise ValueError(f"Hybrid weights must sum to 1.0 (got {total_weight:.4f} from {weights})")

        # Evaluation parameters validation
        if self.eval_sample_size <= 0:
            raise ValueError(f"eval_sample_size must be positive, got {self.eval_sample_size}")
        if self.eval_k <= 0:
            raise ValueError(f"eval_k must be positive, got {self.eval_k}")
        if self.eval_candidate_multiplier <= 0:
            raise ValueError(f"eval_candidate_multiplier must be positive, got {self.eval_candidate_multiplier}")

        # API parameters validation
        if not (1 <= self.api_port <= 65535):
            raise ValueError(f"api_port must be between 1 and 65535, got {self.api_port}")
        if self.api_default_top_n <= 0:
            raise ValueError(f"api_default_top_n must be positive, got {self.api_default_top_n}")
        if self.cache_max_size <= 0:
            raise ValueError(f"cache_max_size must be positive, got {self.cache_max_size}")
        if self.cache_ttl_seconds < 0:
            raise ValueError(f"cache_ttl_seconds must be non-negative, got {self.cache_ttl_seconds}")

    @property
    def cors_origins(self) -> list[str]:
        """Backwards compatibility alias for api_cors_origins."""
        return self.api_cors_origins

    @property
    def datasets_dir(self) -> Path:
        return self.root_dir / "datasets"

    @property
    def raw_data_dir(self) -> Path:
        return self.root_dir / self.raw_data_dir_rel

    @property
    def processed_data_dir(self) -> Path:
        return self.root_dir / self.processed_data_dir_rel

    @property
    def external_data_dir(self) -> Path:
        return self.root_dir / self.external_data_dir_rel

    @property
    def models_dir(self) -> Path:
        return self.root_dir / self.models_dir_rel

    @property
    def artifacts_dir(self) -> Path:
        return self.root_dir / self.artifacts_dir_rel

    @property
    def evaluation_dir(self) -> Path:
        return self.root_dir / self.evaluation_dir_rel

    @property
    def logs_dir(self) -> Path:
        return self.root_dir / self.logs_dir_rel

    @property
    def registry_dir(self) -> Path:
        return self.root_dir / self.registry_dir_rel

    @property
    def feature_store_dir(self) -> Path:
        return self.root_dir / self.feature_store_dir_rel


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load YAML file safely if exists, else return empty dictionary.
    
    Raises:
        ValueError: If file exists but contains invalid YAML syntax or non-dict root structure.
    """
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as file:
            content = yaml.safe_load(file)
            if content is None:
                return {}
            if not isinstance(content, dict):
                raise ValueError(f"Invalid YAML structure in {path}: root must be a dictionary, got {type(content).__name__}")
            return content
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in {path}: {exc}") from exc


def load_config(root_dir: Path | None = None) -> ProjectConfig:
    """Load configuration from config/*.yaml files or fallback to defaults.
    
    Deterministic Precedence Hierarchy:
        1. ProjectConfig defaults
        2. config/config.yaml
        3. Specialized YAML files (training.yaml, model.yaml, evaluation.yaml, api.yaml)
        4. Validation via ProjectConfig.__post_init__
    """
    base = root_dir or Path(__file__).resolve().parents[1]
    cfg_dir = base / "config"

    cfg_yaml = _load_yaml(cfg_dir / "config.yaml")
    train_yaml = _load_yaml(cfg_dir / "training.yaml")
    model_yaml = _load_yaml(cfg_dir / "model.yaml")
    eval_yaml = _load_yaml(cfg_dir / "evaluation.yaml")
    api_yaml = _load_yaml(cfg_dir / "api.yaml")

    paths = cfg_yaml.get("paths", {})
    if not isinstance(paths, dict):
        raise ValueError(f"Invalid 'paths' key in {cfg_dir / 'config.yaml'}: expected dict, got {type(paths).__name__}")

    content_cfg = model_yaml.get("content", {})
    if not isinstance(content_cfg, dict):
        raise ValueError(f"Invalid 'content' key in {cfg_dir / 'model.yaml'}: expected dict")

    svd_cfg = model_yaml.get("collaborative", {})
    if not isinstance(svd_cfg, dict):
        raise ValueError(f"Invalid 'collaborative' key in {cfg_dir / 'model.yaml'}: expected dict")

    hybrid_cfg = model_yaml.get("hybrid_weights", {})
    if not isinstance(hybrid_cfg, dict):
        raise ValueError(f"Invalid 'hybrid_weights' key in {cfg_dir / 'model.yaml'}: expected dict")

    popular_cfg = model_yaml.get("popular", {})
    if not isinstance(popular_cfg, dict):
        raise ValueError(f"Invalid 'popular' key in {cfg_dir / 'model.yaml'}: expected dict")

    ngram = content_cfg.get("ngram_range", [1, 2])
    if isinstance(ngram, list) and len(ngram) == 2:
        ngram_range_tuple = (int(ngram[0]), int(ngram[1]))
    elif isinstance(ngram, tuple) and len(ngram) == 2:
        ngram_range_tuple = (int(ngram[0]), int(ngram[1]))
    else:
        ngram_range_tuple = (1, 2)

    return ProjectConfig(
        root_dir=base,
        config_dir=cfg_dir,
        project_name=cfg_yaml.get("project_name", "movieflix-ml"),
        version=cfg_yaml.get("version", "1.0.0"),
        raw_data_dir_rel=paths.get("raw_data_dir", "datasets/raw"),
        processed_data_dir_rel=paths.get("processed_data_dir", "datasets/processed"),
        external_data_dir_rel=paths.get("external_data_dir", "datasets/external"),
        models_dir_rel=paths.get("models_dir", "models"),
        artifacts_dir_rel=paths.get("artifacts_dir", "artifacts"),
        evaluation_dir_rel=paths.get("evaluation_dir", "evaluation"),
        logs_dir_rel=paths.get("logs_dir", "logs"),
        registry_dir_rel=paths.get("registry_dir", "models/registry"),
        feature_store_dir_rel=paths.get("feature_store_dir", "datasets/feature_store"),
        
        ratings_chunk_size=train_yaml.get("ratings_chunk_size", 1_000_000),
        tmdb_chunk_size=train_yaml.get("tmdb_chunk_size", 100_000),
        tags_chunk_size=train_yaml.get("tags_chunk_size", 250_000),
        max_ratings_interactions=train_yaml.get("max_ratings_interactions", None),
        random_state=train_yaml.get("random_state", 42),
        max_tags_per_movie=train_yaml.get("max_tags_per_movie", 25),
        memory_downcast=train_yaml.get("memory_downcast", True),
        validate_on_load=train_yaml.get("validate_on_load", True),

        content_max_features=content_cfg.get("max_features", 120_000),
        content_min_df=content_cfg.get("min_df", 2),
        content_max_df=content_cfg.get("max_df", 0.95),
        content_ngram_range=ngram_range_tuple,
        content_n_neighbors=content_cfg.get("n_neighbors", 31),
        content_metric=content_cfg.get("metric", "cosine"),
        content_algorithm=content_cfg.get("algorithm", "brute"),
        
        svd_n_components=svd_cfg.get("n_components", 32),
        svd_random_state=svd_cfg.get("random_state", 42),

        content_weight=float(hybrid_cfg.get("content_weight", 0.50)),
        collaborative_weight=float(hybrid_cfg.get("collaborative_weight", 0.25)),
        popularity_weight=float(hybrid_cfg.get("popularity_weight", 0.15)),
        freshness_weight=float(hybrid_cfg.get("freshness_weight", 0.10)),

        popular_vote_weight=float(popular_cfg.get("vote_weight", 0.5)),
        popular_rating_count_weight=float(popular_cfg.get("rating_count_weight", 0.5)),

        eval_sample_size=eval_yaml.get("sample_size", 100),
        eval_k=eval_yaml.get("k", 10),
        eval_candidate_multiplier=eval_yaml.get("candidate_multiplier", 8),
        eval_metrics=eval_yaml.get("metrics", [
            "precision_at_k",
            "recall_at_k",
            "map_at_k",
            "mrr_at_k",
            "ndcg_at_k",
            "coverage",
            "novelty",
            "diversity",
        ]),

        api_host=api_yaml.get("host", "0.0.0.0"),
        api_port=int(api_yaml.get("port", 8000)),
        api_cors_origins=api_yaml.get("cors_origins", ["*"]),
        cache_enabled=api_yaml.get("cache_enabled", True),
        cache_max_size=int(api_yaml.get("cache_max_size", 1000)),
        cache_ttl_seconds=int(api_yaml.get("cache_ttl_seconds", 3600)),
        api_default_top_n=int(api_yaml.get("default_top_n", 10)),
        api_default_strategy=api_yaml.get("default_strategy", "hybrid"),
    )


CONFIG = load_config()
