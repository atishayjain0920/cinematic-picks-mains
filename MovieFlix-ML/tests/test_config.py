"""Tests for foundational configuration objects and validation logic."""

from pathlib import Path
import pytest
import yaml

from utils.config import CONFIG, ProjectConfig, load_config


def test_config_points_to_repository_root() -> None:
    assert (CONFIG.root_dir / "README.md").is_file()


def test_core_config_directories_are_named_consistently() -> None:
    assert CONFIG.raw_data_dir.name == "raw"
    assert CONFIG.processed_data_dir.name == "processed"
    assert CONFIG.models_dir.name == "models"
    assert CONFIG.artifacts_dir.name == "artifacts"


def test_config_yaml_loads_project_name_and_version() -> None:
    assert CONFIG.project_name == "movieflix-ml"
    assert CONFIG.version == "1.0.0"


def test_training_yaml_loads_fields() -> None:
    assert CONFIG.ratings_chunk_size == 1_000_000
    assert CONFIG.tmdb_chunk_size == 100_000
    assert CONFIG.tags_chunk_size == 250_000
    assert CONFIG.random_state == 42
    assert CONFIG.max_tags_per_movie == 25
    assert CONFIG.memory_downcast is True
    assert CONFIG.validate_on_load is True


def test_model_yaml_loads_fields() -> None:
    assert CONFIG.content_max_features == 120_000
    assert CONFIG.content_min_df == 2
    assert CONFIG.content_max_df == 0.95
    assert CONFIG.content_ngram_range == (1, 2)
    assert CONFIG.content_n_neighbors == 31
    assert CONFIG.content_metric == "cosine"
    assert CONFIG.content_algorithm == "brute"
    assert CONFIG.svd_n_components == 32
    assert CONFIG.svd_random_state == 42
    assert CONFIG.content_weight == 0.35
    assert CONFIG.collaborative_weight == 0.45
    assert CONFIG.popularity_weight == 0.10
    assert CONFIG.freshness_weight == 0.10
    assert CONFIG.popular_vote_weight == 0.5
    assert CONFIG.popular_rating_count_weight == 0.5


def test_evaluation_yaml_loads_fields() -> None:
    assert CONFIG.eval_sample_size == 100
    assert CONFIG.eval_k == 10
    assert CONFIG.eval_candidate_multiplier == 8
    assert "precision_at_k" in CONFIG.eval_metrics
    assert "ndcg_at_k" in CONFIG.eval_metrics


def test_api_yaml_loads_fields() -> None:
    assert CONFIG.api_host == "0.0.0.0"
    assert CONFIG.api_port == 8000
    assert CONFIG.api_cors_origins == ["*"]
    assert CONFIG.cors_origins == ["*"]
    assert CONFIG.cache_enabled is True
    assert CONFIG.cache_max_size == 1000
    assert CONFIG.cache_ttl_seconds == 3600
    assert CONFIG.api_default_top_n == 10
    assert CONFIG.api_default_strategy == "hybrid"


def test_missing_optional_config_files_fall_back_to_defaults(tmp_path: Path) -> None:
    # Create empty directory without YAML files
    empty_cfg_dir = tmp_path / "config"
    empty_cfg_dir.mkdir()
    
    cfg = load_config(root_dir=tmp_path)
    assert cfg.project_name == "movieflix-ml"
    assert cfg.version == "1.0.0"
    assert cfg.ratings_chunk_size == 1_000_000
    assert cfg.content_max_features == 120_000
    assert cfg.content_weight == 0.50
    assert cfg.api_port == 8000


def test_invalid_yaml_syntax_raises_error(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    bad_yaml = cfg_dir / "config.yaml"
    bad_yaml.write_text("project_name: [unclosed_list", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid YAML syntax"):
        load_config(root_dir=tmp_path)


def test_invalid_yaml_structure_raises_error(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    bad_yaml = cfg_dir / "config.yaml"
    bad_yaml.write_text("- list_item_1\n- list_item_2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid YAML structure"):
        load_config(root_dir=tmp_path)


def test_invalid_hybrid_weights_sum_raises_error() -> None:
    with pytest.raises(ValueError, match="Hybrid weights must sum to 1.0"):
        ProjectConfig(
            content_weight=0.5,
            collaborative_weight=0.5,
            popularity_weight=0.5,
            freshness_weight=0.5,
        )


def test_negative_weight_raises_error() -> None:
    with pytest.raises(ValueError, match="must be a non-negative number"):
        ProjectConfig(
            content_weight=-0.1,
            collaborative_weight=0.6,
            popularity_weight=0.3,
            freshness_weight=0.2,
        )


def test_invalid_content_algorithm_raises_error() -> None:
    with pytest.raises(ValueError, match="content_algorithm 'unsupported_algo' is invalid"):
        ProjectConfig(content_algorithm="unsupported_algo")


def test_invalid_api_port_raises_error() -> None:
    with pytest.raises(ValueError, match="api_port must be between 1 and 65535"):
        ProjectConfig(api_port=99999)
