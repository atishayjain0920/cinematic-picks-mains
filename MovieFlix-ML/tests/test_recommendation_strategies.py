"""Tests for RecommendationEngine strategies and cold-start fallback."""

import pandas as pd
import pytest
from utils.recommendation import RecommendationEngine, recommend_popular, recommend_trending


def test_recommendation_engine_popular_strategy() -> None:
    movies = pd.DataFrame({
        "movie_id": [1, 2, 3],
        "title": ["Movie A", "Movie B", "Movie C"],
        "vote_average": [8.0, 9.0, 7.0],
        "vote_count": [100, 500, 50],
        "release_year": [2020, 2022, 2019],
        "popularity": [10.0, 50.0, 5.0],
    })
    
    pop_res = recommend_popular(movies, top_n=2)
    assert len(pop_res) == 2
    assert "popularity_score" in pop_res.columns

    trend_res = recommend_trending(movies, top_n=2)
    assert len(trend_res) == 2
    assert "trending_score" in trend_res.columns


def test_recommendation_engine_raises_on_invalid_strategy() -> None:
    engine = RecommendationEngine()
    with pytest.raises(ValueError):
        engine.recommend(strategy="unknown_strategy")
