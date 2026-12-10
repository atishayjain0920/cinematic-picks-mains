"""Phase 1 regression and verification tests for MovieFlix ML."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
from sklearn.neighbors import NearestNeighbors

from utils.cache import RecommendationCache
from utils.cold_start import ColdStartEngine
from utils.collaborative import CollaborativeModelBundle, train_collaborative_model
from utils.hybrid import HybridModel, freshness_scores, recommend_hybrid
from utils.recommendation import (
    recommend_content,
    recommend_for_user,
    recommend_trending,
    resolve_movie_row_index,
)
from utils.vectorization import fit_text_vectorizer


def _build_sample_catalog() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "movie_id": [101, 102, 103, 104, 105],
            "title": ["Dune", "Dune", "Interstellar", "The Godfather", "Alien"],
            "genres": [
                "adventure science fiction",
                "science fiction drama",
                "adventure drama science fiction",
                "drama crime",
                "horror science fiction",
            ],
            "vote_average": [7.5, 8.2, 8.6, 8.7, 8.1],
            "vote_count": [1500, 12000, 30000, 19000, 14000],
            "rating_count": [300, 5000, 12000, 20000, 9000],
            "popularity": [25.0, 150.0, 180.0, 120.0, 95.0],
            "release_year": [1984, 2021, 2014, 1972, 1979],
            "content_text": [
                "desert planet spice lynch adventure science fiction",
                "desert planet arrakis villeneuve science fiction drama",
                "space black hole nolan adventure drama science fiction",
                "mafia family corleone drama crime",
                "xenomorph spaceship horror science fiction",
            ],
        }
    )


def _build_sample_ratings() -> pd.DataFrame:
    # User 1 strongly prefers The Godfather (104) & Alien (105)
    # User 2 strongly prefers Interstellar (103) & Dune 2021 (102)
    return pd.DataFrame(
        {
            "userid": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3],
            "movielens_id": [10, 20, 30, 40, 10, 20, 30, 40, 10, 30, 40],
            "movie_id": [102, 103, 104, 105, 102, 103, 104, 105, 102, 104, 105],
            "rating": [2.0, 2.0, 5.0, 5.0, 5.0, 5.0, 1.5, 2.0, 3.5, 4.0, 4.5],
        }
    )


def test_user_personalization_differs_across_users() -> None:
    """Different users with distinct histories should get different personalized recommendations."""
    movies = _build_sample_catalog()
    ratings = _build_sample_ratings()
    _, matrix = fit_text_vectorizer(movies["content_text"].tolist(), min_df=1)
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=len(movies)).fit(matrix)
    bundle = train_collaborative_model(ratings, n_components=2)
    hybrid_model = HybridModel(0.25, 0.55, 0.10, 0.10)

    res_u1 = recommend_hybrid("Dune", movies, matrix, nn, bundle, hybrid_model, movie_id=102, user_id=1, top_n=4)
    res_u2 = recommend_hybrid("Dune", movies, matrix, nn, bundle, hybrid_model, movie_id=102, user_id=2, top_n=4)

    assert res_u1["movie_id"].tolist() != res_u2["movie_id"].tolist()


def test_recommend_for_user_real_bundle_no_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """recommend_for_user() should execute cleanly on real saved artifacts without NameError."""
    from utils.collaborative import load_collaborative_bundle

    bundle = load_collaborative_bundle()
    known_user = bundle.user_ids[0]
    res = recommend_for_user(known_user, top_n=5)

    assert len(res) == 5
    assert list(res.columns) == ["title", "movie_id", "score"]


def test_hybrid_candidate_pool_includes_non_content_neighbors() -> None:
    """Hybrid should surface collaborative/popular candidates outside top-k content neighbors."""
    movies = _build_sample_catalog()
    ratings = _build_sample_ratings()
    _, matrix = fit_text_vectorizer(movies["content_text"].tolist(), min_df=1)
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=2).fit(matrix)
    bundle = train_collaborative_model(ratings, n_components=2)
    hybrid_model = HybridModel(0.10, 0.70, 0.20, 0.0)

    # With candidate_multiplier=1 and top_n=1, content pool only has 2 rows (Dune 2021 + Dune 1984),
    # yet multi-strategy candidate generation still includes Interstellar / The Godfather / Alien.
    res = recommend_hybrid(
        "Dune",
        movies,
        matrix,
        nn,
        bundle,
        hybrid_model,
        movie_id=102,
        user_id=1,
        top_n=3,
        candidate_multiplier=1,
    )
    assert len(res) == 3
    assert set(res["movie_id"]).intersection({103, 104, 105})


def test_score_normalization_bounds() -> None:
    """All component and hybrid scores should remain bounded in [0, 1]."""
    movies = _build_sample_catalog()
    ratings = _build_sample_ratings()
    _, matrix = fit_text_vectorizer(movies["content_text"].tolist(), min_df=1)
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=len(movies)).fit(matrix)
    bundle = train_collaborative_model(ratings, n_components=2)
    hybrid_model = HybridModel()

    res = recommend_hybrid("Dune", movies, matrix, nn, bundle, hybrid_model, movie_id=102, user_id=1, top_n=4)
    for col in ("hybrid_score", "content_score", "collaborative_score", "popularity_score", "freshness_score"):
        assert res[col].between(0.0, 1.0).all()


def test_trending_and_freshness_handle_missing_invalid_and_future_years() -> None:
    """Missing/invalid/future release years must not distort freshness or dominate trending."""
    movies = pd.DataFrame(
        {
            "movie_id": [1, 2, 3, 4],
            "title": ["Missing Year", "Old Classic", "Recent Hit", "Future Movie"],
            "release_year": [0, 1990, 2023, 2099],
            "popularity": [10.0, 50.0, 300.0, 1.0],
        }
    )

    fresh = freshness_scores(movies)
    assert fresh.iloc[0] == 0.0
    assert 0.0 <= fresh.iloc[1] < fresh.iloc[2] <= 1.0
    assert fresh.iloc[3] == 1.0

    trending = recommend_trending(movies, top_n=4)
    assert trending.iloc[0]["title"] == "Recent Hit"
    assert trending["trending_score"].between(0.0, 1.0).all()


def test_cold_start_multiword_genre_matching() -> None:
    """Cold-start should match multi-word genres such as 'Science Fiction'."""
    movies = _build_sample_catalog()
    cs = ColdStartEngine()

    sci_fi = cs.recommend_for_new_user(movies, preferred_genres=["Science Fiction"], top_n=3)
    crime = cs.recommend_for_new_user(movies, preferred_genres=["Crime"], top_n=3)

    assert sci_fi.iloc[0]["title"] != "The Godfather"
    assert "The Godfather" in crime["title"].tolist()


def test_duplicate_titles_resolve_by_movie_id_and_prominence() -> None:
    """Duplicate titles should resolve by explicit movie_id or prominence when omitted."""
    movies = _build_sample_catalog()

    idx_1984 = resolve_movie_row_index(movies, movie_name="Dune", movie_id=101)
    idx_2021 = resolve_movie_row_index(movies, movie_name="Dune", movie_id=102)
    idx_default = resolve_movie_row_index(movies, movie_name="Dune")

    assert int(movies.iloc[idx_1984]["movie_id"]) == 101
    assert int(movies.iloc[idx_2021]["movie_id"]) == 102
    assert int(movies.iloc[idx_default]["movie_id"]) == 102  # Higher vote_count/popularity


def test_non_range_dataframe_index_maps_correctly_to_matrix() -> None:
    """Non-0..N-1 DataFrame indices must still map to exact positional matrix rows."""
    movies = _build_sample_catalog()
    movies.index = pd.Index([500, 600, 700, 800, 900])
    _, matrix = fit_text_vectorizer(movies["content_text"].tolist(), min_df=1)
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=5).fit(matrix)

    res = recommend_content("Dune", movies, matrix, nn, movie_id=102, top_n=2)
    assert len(res) == 2
    assert 102 not in res["movie_id"].tolist()


def test_collaborative_mean_centering_and_legacy_bundle_compatibility() -> None:
    """Mean-centered SVD avoids treating unrated items as zero, and legacy bundles without user_means still work."""
    ratings = _build_sample_ratings()
    bundle = train_collaborative_model(ratings, n_components=2)
    assert bundle.user_means is not None
    # Unrated prediction should stay near user mean rather than collapsing toward 0.5
    pred = bundle.predict_user_movie_score(3, 103)
    assert 2.5 <= pred <= 5.0

    # Simulate legacy pickled bundle without user_means / index maps
    legacy = CollaborativeModelBundle(
        svd_model=bundle.svd_model,
        user_factors=bundle.user_factors,
        movie_factors=bundle.movie_factors,
        user_ids=bundle.user_ids,
        movielens_ids=bundle.movielens_ids,
        movie_ids=bundle.movie_ids,
        global_mean=bundle.global_mean,
    )
    delattr(legacy, "user_means")
    assert legacy.has_user(1)
    assert 0.5 <= legacy.predict_user_movie_score(1, 104) <= 5.0


def test_cache_key_separates_filters_and_is_thread_safe() -> None:
    """Different filters/parameters must not collide, and concurrent cache access must be safe."""
    cache = RecommendationCache(max_size=100, ttl_seconds=60)
    cache.set("Inception", 5, "cold_start", [{"title": "ActionMovie"}], extra={"preferred_genres": ["Action"]})
    cache.set("Inception", 5, "cold_start", [{"title": "HorrorMovie"}], extra={"preferred_genres": ["Horror"]})

    assert cache.get("Inception", 5, "cold_start", extra={"preferred_genres": ["Action"]}) == [{"title": "ActionMovie"}]
    assert cache.get("Inception", 5, "cold_start", extra={"preferred_genres": ["Horror"]}) == [{"title": "HorrorMovie"}]
    assert cache.get("Inception", 5, "cold_start", movie_id=123, extra={"preferred_genres": ["Action"]}) is None

    def worker(idx: int) -> None:
        cache.set(f"Movie{idx % 20}", 5, "hybrid", [{"id": idx}], user_id=idx % 5)
        _ = cache.get(f"Movie{idx % 20}", 5, "hybrid", user_id=idx % 5)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(200)))

    stats = cache.stats()
    assert stats["size"] <= 100
    assert stats["hits"] + stats["misses"] == 203


def test_api_validation_and_real_endpoints() -> None:
    """FastAPI endpoints should validate invalid inputs and serve distinct personalized/filtered results."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from api.app import app

    client = TestClient(app)

    # Cold-start genre filter isolation (no cache collision)
    r_horror = client.post("/recommend", json={"strategy": "cold_start", "top_n": 3, "preferred_genres": ["Horror"]})
    r_scifi = client.post("/recommend", json={"strategy": "cold_start", "top_n": 3, "preferred_genres": ["Science Fiction"]})
    assert r_horror.status_code == 200
    assert r_scifi.status_code == 200
    assert r_scifi.json()["cached"] is False
    assert r_horror.json()["recommendations"] != r_scifi.json()["recommendations"]

    # Invalid strategy -> 400
    r_bad_strat = client.post("/recommend", json={"strategy": "nonexistent_strategy"})
    assert r_bad_strat.status_code == 400

    # Invalid movie_id -> 400
    r_bad_mid = client.post("/recommend", json={"movie_id": 999999999, "strategy": "hybrid"})
    assert r_bad_mid.status_code == 400

    # Invalid negative user_id -> 422
    r_bad_uid = client.post("/recommend", json={"user_id": -5, "strategy": "hybrid"})
    assert r_bad_uid.status_code == 422

    # Invalid feedback event_type -> 400
    r_bad_fb = client.post("/feedback", json={"user_id": 1, "movie_id": 27205, "event_type": "invalid_event"})
    assert r_bad_fb.status_code == 400
