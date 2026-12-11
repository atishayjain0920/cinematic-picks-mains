"""Tests for 512 MiB RAM optimization: lazy FeatureStore, memmap factors, bounded caches, and concurrency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utils.cache import RecommendationCache
from utils.collaborative import load_collaborative_bundle
from utils.feature_store import FeatureStore
from utils.logger import get_memory_usage_mb
from utils.recommendation import SERVING_MOVIE_COLUMNS, RecommendationEngine


def test_lazy_feature_store_lookup_and_bounded_cache(tmp_path: Path) -> None:
    store = FeatureStore(base_dir=tmp_path, max_cache_size=3)
    df = pd.DataFrame(
        [
            {"movie_id": i, "title": f"Movie {i}", "overview": f"Plot {i}", "vote_average": 7.0 + i * 0.1}
            for i in range(1, 11)
        ]
    )
    count = store.hydrate_from_dataframe(df)
    assert count == 10
    assert store.cache_size() == 0  # No eager dict hydration in RAM

    for mid in range(1, 7):
        item = store.get_online_movie_features(mid)
        assert item is not None
        assert item["title"] == f"Movie {mid}"
    assert store.cache_size() == 3  # Strictly bounded LRU


def test_collaborative_memmap_factors_and_inference_parity() -> None:
    full_bundle = load_collaborative_bundle()
    sample_user = int(full_bundle.user_ids[0])
    sample_movie = int(full_bundle.movie_ids[0])
    expected_score = full_bundle.predict_user_movie_score(sample_user, sample_movie)
    expected_sim = full_bundle.movie_similarity_vector(sample_movie)

    inf_bundle = load_collaborative_bundle(for_inference=True)
    assert isinstance(inf_bundle.user_factors, np.memmap)
    assert isinstance(inf_bundle.movie_factors, np.memmap)
    assert inf_bundle.svd_model is None
    assert inf_bundle.has_user(sample_user)
    assert inf_bundle.predict_user_movie_score(sample_user, sample_movie) == pytest.approx(expected_score, rel=1e-6)

    actual_sim = inf_bundle.movie_similarity_vector(sample_movie)
    assert actual_sim is not None and expected_sim is not None
    assert np.allclose(actual_sim, expected_sim, atol=1e-5)


def test_content_matrix_not_duplicated_and_movies_trimmed() -> None:
    engine = RecommendationEngine()
    movies, vectorizer, matrix, nn = engine._get_content()
    assert vectorizer is None
    assert matrix is nn._fit_X
    assert set(movies.columns).issubset(set(SERVING_MOVIE_COLUMNS))
    assert "content_text" not in movies.columns
    assert "overview" not in movies.columns


def test_recommendation_cache_strictly_bounded() -> None:
    cache = RecommendationCache(max_size=4, ttl_seconds=60)
    for i in range(10):
        cache.set("Inception", 5, "hybrid", [{"movie_id": i}], user_id=i)
    assert cache.stats()["size"] == 4


def test_concurrent_model_initialization_single_load() -> None:
    engine = RecommendationEngine()
    with ThreadPoolExecutor(max_workers=8) as pool:
        content_ids = list(pool.map(lambda _: id(engine._get_content()), range(8)))
        collab_ids = list(pool.map(lambda _: id(engine._get_collab()), range(8)))
    assert len(set(content_ids)) == 1
    assert len(set(collab_ids)) == 1


def test_all_strategies_and_personalized_hybrid_under_memory_budget() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from api.app import app

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        for strategy in ("popular", "trending", "cold_start", "sparse_user", "content", "collaborative", "hybrid"):
            payload: dict[str, object] = {"strategy": strategy, "top_n": 5}
            if strategy in ("content", "collaborative", "hybrid"):
                payload["movie_name"] = "Inception"
            if strategy == "sparse_user":
                payload["liked_movie_ids"] = [27205, 157336]
            resp = client.post("/recommend", json=payload)
            assert resp.status_code == 200, f"Strategy {strategy} failed: {resp.text}"
            assert len(resp.json()["recommendations"]) > 0

        r_u1 = client.post("/recommend", json={"movie_name": "Inception", "user_id": 1, "top_n": 5, "strategy": "hybrid"})
        r_u4 = client.post("/recommend", json={"movie_name": "Inception", "user_id": 4, "top_n": 5, "strategy": "hybrid"})
        assert r_u1.status_code == 200 and r_u4.status_code == 200

    rss_mb = get_memory_usage_mb()
    assert rss_mb < 450.0, f"RSS exceeded 450 MiB target: {rss_mb:.2f} MiB"
