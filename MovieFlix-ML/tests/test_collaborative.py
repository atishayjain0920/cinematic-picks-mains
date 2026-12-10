"""Tests for collaborative filtering utilities."""

import pandas as pd

from utils.collaborative import build_user_item_matrix, train_collaborative_model


def test_build_user_item_matrix_returns_sparse_shape() -> None:
    """Ratings should be converted into a sparse user-item matrix."""
    ratings = pd.DataFrame(
        {
            "userid": [1, 1, 2, 2],
            "movielens_id": [10, 20, 10, 30],
            "movie_id": [100, 200, 100, 300],
            "rating": [5.0, 4.0, 4.5, 3.0],
        }
    )

    matrix, user_ids, movielens_ids, movie_ids, global_mean = build_user_item_matrix(ratings)

    assert matrix.shape == (2, 3)
    assert user_ids == [1, 2]
    assert movielens_ids == [10, 20, 30]
    assert movie_ids == [100, 200, 300]
    assert global_mean == 4.125


def test_train_collaborative_model_creates_factor_bundle() -> None:
    """SVD training should produce aligned user and movie factors."""
    ratings = pd.DataFrame(
        {
            "userid": [1, 1, 2, 2, 3, 3],
            "movielens_id": [10, 20, 10, 30, 20, 30],
            "movie_id": [100, 200, 100, 300, 200, 300],
            "rating": [5.0, 4.0, 4.5, 3.0, 4.0, 5.0],
        }
    )

    bundle = train_collaborative_model(ratings, n_components=2)

    assert bundle.user_factors.shape[0] == 3
    assert bundle.movie_factors.shape[0] == 3
    assert 100 in bundle.movie_similarity_scores(100)
