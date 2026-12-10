"""Data validation and quality enforcement layer for MovieFlix ML."""

from __future__ import annotations

import pandas as pd

from utils.logger import LOGGER


class DataValidationError(ValueError):
    """Raised when critical data quality validation fails."""


def validate_movie_dataframe(df: pd.DataFrame, strict: bool = True) -> dict[str, int | float]:
    """Validate processed movie DataFrame schema, completeness, and values."""
    if df.empty:
        raise DataValidationError("Movie DataFrame is completely empty.")

    required_columns = ["movie_id", "title"]
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required columns in movie dataset: {missing_cols}")

    null_ids = df["movie_id"].isna().sum()
    if null_ids > 0 and strict:
        raise DataValidationError(f"Found {null_ids} null movie_ids.")

    duplicate_ids = df["movie_id"].duplicated().sum()
    if duplicate_ids > 0 and strict:
        raise DataValidationError(f"Found {duplicate_ids} duplicate movie_ids.")

    blank_titles = (df["title"].fillna("").astype(str).str.strip() == "").sum()
    if blank_titles > 0:
        LOGGER.warning(f"Found {blank_titles} movies with blank titles.")

    if "vote_average" in df.columns:
        invalid_votes = ((df["vote_average"] < 0.0) | (df["vote_average"] > 10.0)).sum()
        if invalid_votes > 0:
            LOGGER.warning(f"Found {invalid_votes} movies with vote_average outside [0, 10].")

    report: dict[str, int | float] = {
        "total_movies": len(df),
        "duplicate_ids": int(duplicate_ids),
        "null_ids": int(null_ids),
        "blank_titles": int(blank_titles),
    }
    LOGGER.info(f"Data validation passed: {report}")
    return report


def validate_ratings_dataframe(df: pd.DataFrame, strict: bool = True) -> dict[str, int | float]:
    """Validate raw or processed user-item ratings DataFrame."""
    if df.empty:
        raise DataValidationError("Ratings DataFrame is empty.")

    required_cols = ["userid", "movielens_id", "rating"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required columns in ratings dataset: {missing_cols}")

    invalid_ratings = ((df["rating"] < 0.5) | (df["rating"] > 5.0)).sum()
    if invalid_ratings > 0 and strict:
        raise DataValidationError(f"Found {invalid_ratings} ratings outside allowed range [0.5, 5.0].")

    null_users = df["userid"].isna().sum()
    null_movies = df["movielens_id"].isna().sum()
    if (null_users > 0 or null_movies > 0) and strict:
        raise DataValidationError(f"Found null user IDs ({null_users}) or movie IDs ({null_movies}).")

    report = {
        "total_ratings": len(df),
        "unique_users": int(df["userid"].nunique()),
        "unique_movies": int(df["movielens_id"].nunique()),
        "mean_rating": float(df["rating"].mean()),
    }
    LOGGER.info(f"Ratings validation passed: {report}")
    return report
