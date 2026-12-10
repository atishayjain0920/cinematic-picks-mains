"""Tests for content recommendation behavior."""

import pandas as pd

from utils.recommendation import recommend_content, train_content_recommender


def test_recommend_returns_expected_dataframe_columns() -> None:
    """Recommendations should expose the backend-facing response columns."""
    movies = pd.DataFrame(
        {
            "movie_id": [1, 2, 3],
            "title": ["Inception", "Interstellar", "Toy Story"],
            "content_text": [
                "dream heist nolan science fiction",
                "space nolan science fiction",
                "animation toys family comedy",
            ],
        }
    )
    _, matrix, model = train_content_recommender(movies, n_neighbors=3, min_df=1)

    result = recommend_content("Inception", movies, matrix, model, top_n=2)

    assert list(result.columns) == ["title", "movie_id", "similarity_score"]
    assert len(result) == 2
    assert result.iloc[0]["title"] == "Interstellar"
    assert 0.0 <= result.iloc[0]["similarity_score"] <= 1.0


def test_recommend_supports_case_insensitive_partial_title() -> None:
    """Title lookup should work with partial case-insensitive user input."""
    movies = pd.DataFrame(
        {
            "movie_id": [1, 2],
            "title": ["The Matrix", "John Wick"],
            "content_text": ["simulation action cyberpunk", "action assassin"]
        }
    )
    _, matrix, model = train_content_recommender(movies, n_neighbors=2, min_df=1)

    result = recommend_content("matrix", movies, matrix, model, top_n=1)

    assert result.iloc[0]["title"] == "John Wick"
