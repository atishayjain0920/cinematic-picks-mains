"""Phase 2 tests for chronological splitting, evaluation metrics, tuning, cold-start, and feedback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import NearestNeighbors

from utils.cold_start import ColdStartEngine
from utils.collaborative import train_collaborative_model
from utils.evaluation import (
    coverage,
    diversity,
    evaluate_rating_predictions,
    evaluate_strategy_ranking,
    mae,
    mean_and_ci95,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    rmse,
    split_ratings_chronological,
    tune_hybrid_weights,
)
from utils.feedback import FeedbackPipeline
from utils.hybrid import HybridModel, recommend_hybrid
from utils.recommendation import (
    RecommendationEngine,
    recommend_content,
    recommend_popular,
    recommend_trending,
)
from utils.vectorization import fit_text_vectorizer


def _sample_movies() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "movie_id": [10, 20, 30, 40, 50, 60, 70, 80],
            "title": [
                "Movie A",
                "Movie B",
                "Movie C",
                "Movie D",
                "Movie E",
                "Movie F",
                "Movie G",
                "Movie H",
            ],
            "genres": [
                "action science fiction",
                "action thriller",
                "science fiction drama",
                "drama romance",
                "comedy family",
                "horror thriller",
                "animation adventure",
                "crime drama",
            ],
            "vote_average": [8.5, 7.8, 8.2, 7.5, 7.1, 6.9, 8.0, 8.7],
            "vote_count": [15000, 9000, 12000, 5000, 4000, 3000, 11000, 20000],
            "rating_count": [8000, 4500, 6000, 2500, 2000, 1500, 5500, 12000],
            "popularity": [140.0, 95.0, 110.0, 60.0, 45.0, 35.0, 125.0, 160.0],
            "release_year": [2020, 2018, 2021, 2015, 2012, 2019, 2022, 1994],
            "content_text": [
                "hero space laser action science fiction",
                "spy chase action thriller",
                "planet future science fiction drama",
                "love letter drama romance",
                "funny dog comedy family",
                "ghost house horror thriller",
                "magic quest animation adventure",
                "detective heist crime drama",
            ],
        }
    )


def _sample_ratings() -> pd.DataFrame:
    rows = []
    ts = 1_700_000_000
    for uid in (1, 2, 3, 4, 5):
        for offset, (mid, r) in enumerate(
            [(10, 5.0), (20, 4.5), (30, 4.0), (40, 2.5), (50, 3.5), (60, 4.5), (70, 4.0), (80, 5.0)]
        ):
            rating = r if uid % 2 == 1 else max(0.5, 5.5 - r)
            rows.append(
                {
                    "userid": uid,
                    "movielens_id": mid,
                    "movie_id": mid,
                    "rating": rating,
                    "timestamp": ts + uid * 100 + offset * 10,
                }
            )
    # Sparse user with only 2 interactions (< min_user_interactions=5)
    rows.append({"userid": 99, "movielens_id": 10, "movie_id": 10, "rating": 4.0, "timestamp": ts + 1})
    rows.append({"userid": 99, "movielens_id": 20, "movie_id": 20, "rating": 3.5, "timestamp": ts + 2})
    return pd.DataFrame(rows)


def test_chronological_split_and_no_data_leakage() -> None:
    """Chronological split must keep train timestamps <= val <= test and zero pair overlap."""
    ratings = _sample_ratings()
    train_df, val_df, test_df = split_ratings_chronological(ratings, val_ratio=0.15, test_ratio=0.15, min_user_interactions=5)

    assert not train_df.empty and not val_df.empty and not test_df.empty
    # Sparse user 99 (< 5 interactions) stays strictly in train
    assert 99 in set(train_df["userid"])
    assert 99 not in set(val_df["userid"])
    assert 99 not in set(test_df["userid"])

    train_pairs = set(zip(train_df["userid"], train_df["movie_id"], strict=False))
    val_pairs = set(zip(val_df["userid"], val_df["movie_id"], strict=False))
    test_pairs = set(zip(test_df["userid"], test_df["movie_id"], strict=False))
    assert train_pairs.isdisjoint(val_pairs)
    assert train_pairs.isdisjoint(test_pairs)
    assert val_pairs.isdisjoint(test_pairs)

    for uid in (1, 2, 3, 4, 5):
        max_train_ts = train_df[train_df["userid"] == uid]["timestamp"].max()
        min_val_ts = val_df[val_df["userid"] == uid]["timestamp"].min()
        min_test_ts = test_df[test_df["userid"] == uid]["timestamp"].min()
        assert max_train_ts <= min_val_ts <= min_test_ts


def test_mean_centered_svd_and_unknown_users_movies() -> None:
    """Mean-centered SVD handles unrated items and unknown user/movie fallbacks cleanly."""
    ratings = _sample_ratings()
    train_df, _, test_df = split_ratings_chronological(ratings)
    bundle = train_collaborative_model(train_df, n_components=2)

    assert bundle.user_means is not None
    # Unknown user and unknown movie fall back to global_mean
    assert bundle.predict_user_movie_score(999999, 10) == pytest.approx(bundle.global_mean)
    assert bundle.predict_user_movie_score(1, 999999) == pytest.approx(bundle.global_mean)

    preds, known_mask = bundle.predict_batch([1, 999999], [10, 999999])
    assert bool(known_mask[0]) is True
    assert bool(known_mask[1]) is False
    assert preds[1] == pytest.approx(bundle.global_mean)

    metrics = evaluate_rating_predictions(bundle, test_df)
    assert metrics["rmse"] >= metrics["mae"] >= 0.0
    assert 0.0 <= metrics["known_pair_ratio"] <= 1.0


def test_rmse_mae_and_ranking_metrics() -> None:
    """Verify exact numerical calculations for RMSE, MAE, Precision, Recall, NDCG, MRR, Coverage, Diversity."""
    assert rmse([3.0, 5.0], [4.0, 3.0]) == pytest.approx(np.sqrt((1.0 + 4.0) / 2.0))
    assert mae([3.0, 5.0], [4.0, 3.0]) == pytest.approx(1.5)

    recommended = [10, 20, 30, 40]
    relevant = {20, 40}
    assert precision_at_k(recommended, relevant, 4) == pytest.approx(0.5)
    assert recall_at_k(recommended, relevant, 4) == pytest.approx(1.0)
    assert reciprocal_rank_at_k(recommended, relevant, 4) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(recommended, relevant, 4) < 1.0
    assert coverage([[10, 20], [20, 30]], 10) == pytest.approx(0.3)

    genres = {10: {"action"}, 20: {"drama"}, 30: {"action", "drama"}}
    assert diversity([10, 20], genres) == pytest.approx(1.0)


def test_exclude_seen_movies_across_all_strategies() -> None:
    """Previously watched/rated movies must be excluded across every strategy."""
    movies = _sample_movies()
    ratings = _sample_ratings()
    _, matrix = fit_text_vectorizer(movies["content_text"].tolist(), min_df=1)
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=len(movies)).fit(matrix)
    bundle = train_collaborative_model(ratings, n_components=2)
    hybrid_model = HybridModel()
    seen = {20, 30, 80}

    assert set(recommend_content("Movie A", movies, matrix, nn, movie_id=10, top_n=4, exclude_movie_ids=seen)["movie_id"]).isdisjoint(seen)
    assert set(recommend_popular(movies, top_n=4, exclude_movie_ids=seen)["movie_id"]).isdisjoint(seen)
    assert set(recommend_trending(movies, top_n=4, exclude_movie_ids=seen)["movie_id"]).isdisjoint(seen)
    assert set(recommend_hybrid("Movie A", movies, matrix, nn, bundle, hybrid_model, movie_id=10, user_id=1, top_n=4, exclude_movie_ids=seen)["movie_id"]).isdisjoint(seen)

    cs = ColdStartEngine()
    assert set(cs.recommend_for_new_user(movies, preferred_genres=["Action"], top_n=4, exclude_movie_ids=seen)["movie_id"]).isdisjoint(seen)

    engine = RecommendationEngine()
    engine._content_cache = (movies, None, matrix, nn)  # type: ignore[assignment]
    engine._movie_id_to_row = {int(mid): idx for idx, mid in enumerate(movies["movie_id"])}
    engine._collab_cache = bundle
    engine._hybrid_cache = hybrid_model
    res_collab = engine.recommend("Movie A", movie_id=10, user_id=1, top_n=4, strategy="collaborative", exclude_movie_ids=seen)
    assert set(res_collab["movie_id"]).isdisjoint(seen)


def test_strategy_comparison_hybrid_tuning_and_reproducibility() -> None:
    """Strategy comparison, validation-only hybrid tuning, and reproducibility should work cleanly."""
    movies = _sample_movies()
    ratings = _sample_ratings()
    train_df, val_df, test_df = split_ratings_chronological(ratings, val_ratio=0.15, test_ratio=0.15, min_user_interactions=5)
    _, matrix = fit_text_vectorizer(movies["content_text"].tolist(), min_df=1)
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=len(movies)).fit(matrix)
    bundle = train_collaborative_model(train_df, n_components=2)

    best_model, trials = tune_hybrid_weights(movies, matrix, nn, bundle, train_df, val_df, k=3, sample_size=5, random_state=42)
    assert len(trials) >= 2
    assert sum(best_model.normalized_weights().values()) == pytest.approx(1.0)

    r1 = evaluate_strategy_ranking("hybrid", movies, matrix, nn, bundle, best_model, train_df, test_df, ks=(3, 5), sample_size=5, random_state=42)
    r2 = evaluate_strategy_ranking("hybrid", movies, matrix, nn, bundle, best_model, train_df, test_df, ks=(3, 5), sample_size=5, random_state=42)
    assert r1["by_k"] == r2["by_k"]

    for strat in ("content", "collaborative", "popular", "trending", "cold_start"):
        res = evaluate_strategy_ranking(strat, movies, matrix, nn, bundle, best_model, train_df, test_df, ks=(3,), sample_size=5, random_state=42)
        assert res["sample_size"] > 0
        assert 3 in res["by_k"]


def test_cold_start_sparse_user_and_feedback_preprocessing(tmp_path: Path) -> None:
    """Cold-start sparse user and feedback validation/deduplication/preprocessing should work."""
    movies = _sample_movies()
    cs = ColdStartEngine()
    sparse_recs = cs.recommend_for_sparse_user(movies, liked_movie_ids=[10], top_n=3)
    assert len(sparse_recs) == 3
    assert 10 not in sparse_recs["movie_id"].tolist()

    fb = FeedbackPipeline(output_dir=tmp_path)
    assert fb.log_event(1, 10, "click") is True
    assert fb.log_event(1, 10, "click") is False  # Duplicate skipped
    assert fb.log_event(1, 20, "rating", {"rating": 4.5}) is True

    with pytest.raises(ValueError):
        fb.log_event(1, 10, "rating", {"rating": 9.9})

    df = fb.preprocess_feedback(valid_movie_ids={10, 20})
    assert len(df) == 2
    assert set(df["movie_id"]) == {10, 20}


def test_uncentered_baseline_option_stratified_ci_and_hybrid_v2_load() -> None:
    """Verify center_by_user=False baseline, 95% CIs, stratified breakdown, and hybrid-v2 loading."""
    from utils.collaborative import load_collaborative_bundle
    from utils.hybrid import load_hybrid_model
    from utils.model_registry import ModelRegistry

    ratings = _sample_ratings()
    train_df, _, test_df = split_ratings_chronological(ratings)
    uncentered = train_collaborative_model(train_df, n_components=2, center_by_user=False)
    assert uncentered.user_means is None

    mean_val, ci_val = mean_and_ci95([0.1, 0.2, 0.3, 0.4])
    assert mean_val == pytest.approx(0.25)
    assert ci_val > 0.0

    movies = _sample_movies()
    _, matrix = fit_text_vectorizer(movies["content_text"].tolist(), min_df=1)
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=len(movies)).fit(matrix)
    res = evaluate_strategy_ranking(
        "hybrid", movies, matrix, nn, uncentered, HybridModel(), train_df, test_df,
        ks=(3,), sample_size=5, stratified=True,
    )
    assert "precision_ci95" in res["by_k"][3]
    assert "sparse" in res["by_stratum"]

    # Verify promoted hybrid-v2 artifacts load cleanly
    prod_bundle = load_collaborative_bundle()
    prod_hybrid = load_hybrid_model()
    prod_reg = ModelRegistry().get_production_version()
    assert getattr(prod_bundle, "user_means", None) is not None
    assert sum(prod_hybrid.normalized_weights().values()) == pytest.approx(1.0)
    assert prod_reg is not None and prod_reg["version_id"] == "hybrid-v2"
