"""Tests for hybrid scoring utilities."""

import pandas as pd

from utils.hybrid import HybridModel, freshness_scores, popularity_scores


def test_hybrid_weights_are_normalized() -> None:
    """Hybrid model weights should be normalized for stable scoring."""
    weights = HybridModel(2.0, 1.0, 1.0, 0.0).normalized_weights()

    assert weights == {"content": 0.5, "collaborative": 0.25, "popularity": 0.25, "freshness": 0.0}


def test_popularity_and_freshness_scores_are_normalized() -> None:
    """Popularity and freshness helper scores should stay in [0, 1]."""
    movies = pd.DataFrame(
        {
            "vote_average": [5.0, 8.0],
            "vote_count": [10, 100],
            "rating_count": [1, 50],
            "popularity": [2.0, 20.0],
            "release_year": [1990, 2020],
        }
    )

    assert popularity_scores(movies).between(0, 1).all()
    assert freshness_scores(movies).tolist() == [0.0, 1.0]
