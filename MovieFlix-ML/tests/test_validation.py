"""Tests for data validation and quality checks."""

import pandas as pd
import pytest
from utils.validation import DataValidationError, validate_movie_dataframe, validate_ratings_dataframe


def test_validate_movie_dataframe_success() -> None:
    df = pd.DataFrame({"movie_id": [1, 2], "title": ["Inception", "Interstellar"], "vote_average": [8.8, 8.6]})
    report = validate_movie_dataframe(df)
    assert report["total_movies"] == 2
    assert report["duplicate_ids"] == 0


def test_validate_movie_dataframe_raises_on_empty() -> None:
    with pytest.raises(DataValidationError):
        validate_movie_dataframe(pd.DataFrame())


def test_validate_movie_dataframe_raises_on_duplicate_id() -> None:
    df = pd.DataFrame({"movie_id": [1, 1], "title": ["Inception", "Inception"]})
    with pytest.raises(DataValidationError):
        validate_movie_dataframe(df, strict=True)


def test_validate_ratings_dataframe_success() -> None:
    df = pd.DataFrame({"userid": [101, 102], "movielens_id": [1, 2], "rating": [4.0, 5.0]})
    report = validate_ratings_dataframe(df)
    assert report["total_ratings"] == 2
    assert report["mean_rating"] == 4.5
