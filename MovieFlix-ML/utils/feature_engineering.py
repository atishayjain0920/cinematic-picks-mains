"""Feature engineering utilities for recommendation pipelines."""

from __future__ import annotations

import pandas as pd
from utils.preprocessing import join_tokens, normalize_text

CONTENT_COLUMNS = [
    "title",
    "overview",
    "tagline",
    "genres",
    "keyword_names",
    "cast_names",
    "director_names",
    "tag_text",
    "original_language",
]


def build_content_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create the text feature column used by the content recommender."""
    movies = frame.copy()
    for column in CONTENT_COLUMNS:
        if column not in movies.columns:
            movies[column] = ""
        movies[column] = movies[column].fillna("").map(normalize_text)

    movies["content_text"] = movies.apply(
        lambda row: join_tokens(str(row[column]) for column in CONTENT_COLUMNS), axis=1
    )
    movies = movies[movies["content_text"].str.len() > 0].copy()
    return movies.reset_index(drop=True)


def build_collaborative_features(ratings: pd.DataFrame) -> pd.DataFrame:
    """Build aggregated user interaction feature statistics for collaborative filtering."""
    if ratings.empty:
        return pd.DataFrame(columns=["userid", "user_rating_count", "user_rating_mean"])
    
    stats = ratings.groupby("userid")["rating"].agg(
        user_rating_count="count",
        user_rating_mean="mean"
    ).reset_index()
    stats["user_rating_count"] = stats["user_rating_count"].astype("int32")
    stats["user_rating_mean"] = stats["user_rating_mean"].astype("float32")
    return stats
