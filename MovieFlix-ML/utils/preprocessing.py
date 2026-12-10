"""Data cleaning, memory downcasting, and merge utilities for MovieFlix datasets."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from utils.config import CONFIG
from utils.data_loader import load_csv
from utils.logger import LOGGER
from utils.storage import save_dataframe_parquet
from utils.validation import validate_movie_dataframe, validate_ratings_dataframe

TMDB_COLUMNS = [
    "id",
    "title",
    "vote_average",
    "vote_count",
    "release_date",
    "runtime",
    "adult",
    "imdb_id",
    "original_language",
    "original_title",
    "overview",
    "popularity",
    "poster_path",
    "tagline",
    "genres",
    "production_companies",
    "production_countries",
    "spoken_languages",
]


def normalize_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized lowercase snake_case column names."""
    renamed = {
        column: re.sub(r"[^0-9a-zA-Z]+", "_", str(column).strip().lower()).strip("_")
        for column in frame.columns
    }
    return frame.rename(columns=renamed)


def normalize_text(value: object) -> str:
    """Normalize a scalar value into compact lowercase text for model features."""
    if value is None or pd.isna(value):
        return ""
    text = str(value).replace("|", " ")
    text = re.sub(r"[_/,-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def parse_name_list(value: object, *, limit: int | None = None) -> list[str]:
    """Parse TMDB list-like metadata and return normalized name values."""
    if value is None:
        return []
    if isinstance(value, list):
        records = value
    else:
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return []
        try:
            records = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return [part for part in (normalize_text(item) for item in text.split(",")) if part]

    names: list[str] = []
    for item in records:
        if isinstance(item, dict):
            name = normalize_text(item.get("name"))
        else:
            name = normalize_text(item)
        if name:
            names.append(name)
        if limit is not None and len(names) >= limit:
            break
    return names


def parse_directors(value: object, *, limit: int = 3) -> list[str]:
    """Parse TMDB crew metadata and return normalized director names."""
    if value is None:
        return []
    try:
        records = ast.literal_eval(str(value))
    except (SyntaxError, ValueError):
        return []

    directors: list[str] = []
    for item in records:
        if isinstance(item, dict) and item.get("job") == "Director":
            name = normalize_text(item.get("name"))
            if name:
                directors.append(name)
        if len(directors) >= limit:
            break
    return directors


def join_tokens(values: Iterable[str]) -> str:
    """Join non-empty text tokens for sparse vectorization."""
    return " ".join(value for value in values if value)


def resolve_dataset_path(filename: str, datasets_dir: Path | None = None) -> Path:
    """Return the best available path for a dataset file."""
    base_dir = datasets_dir or CONFIG.datasets_dir
    candidates = [base_dir / "raw" / filename, base_dir / filename]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {filename} in datasets/raw or datasets.")


def load_raw_datasets(datasets_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load raw datasets with chunking, validation, and memory downcasting."""
    base_dir = datasets_dir or CONFIG.datasets_dir
    credits = normalize_column_names(load_csv(resolve_dataset_path("credits.csv", base_dir), usecols=["id", "cast", "crew"]))
    keywords = normalize_column_names(load_csv(resolve_dataset_path("keywords.csv", base_dir), usecols=["id", "keywords"]))
    links = normalize_column_names(load_csv(resolve_dataset_path("links.csv", base_dir), usecols=["movieId", "tmdbId"]))
    movies = normalize_column_names(load_csv(resolve_dataset_path("movies.csv", base_dir), usecols=["movieId", "title", "genres"]))
    
    target_ids = set(pd.to_numeric(credits["id"], errors="coerce").dropna().astype("int64"))
    target_ids |= set(pd.to_numeric(keywords["id"], errors="coerce").dropna().astype("int64"))
    target_ids |= set(pd.to_numeric(links["tmdbid"], errors="coerce").dropna().astype("int64"))
    
    tmdb = read_filtered_tmdb(resolve_dataset_path("TMDB_movie_dataset_v11.csv", base_dir), target_ids)
    ratings = summarize_ratings(resolve_dataset_path("ratings.csv", base_dir))
    tags = summarize_tags(resolve_dataset_path("tags.csv", base_dir))
    
    return {
        "TMDB_movie_dataset_v11": tmdb,
        "credits": credits,
        "keywords": keywords,
        "movies": movies,
        "ratings": ratings,
        "links": links,
        "tags": tags,
    }


def read_filtered_tmdb(path: Path, target_ids: set[int], *, chunksize: int | None = None) -> pd.DataFrame:
    """Read TMDB dataset using memory-optimized chunking."""
    chunk_sz = chunksize or CONFIG.tmdb_chunk_size
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=TMDB_COLUMNS, chunksize=chunk_sz, low_memory=False):
        chunk = normalize_column_names(chunk)
        chunk["id"] = pd.to_numeric(chunk["id"], errors="coerce").astype("Int64")
        filtered = chunk[chunk["id"].isin(target_ids)].copy()
        if not filtered.empty:
            chunks.append(filtered)
    if not chunks:
        raise ValueError("No TMDB rows matched credits, keywords, or links identifiers.")
    return pd.concat(chunks, ignore_index=True)


def summarize_ratings(path: Path, *, chunksize: int | None = None) -> pd.DataFrame:
    """Stream MovieLens ratings into per-movie count and mean summaries."""
    chunk_sz = chunksize or CONFIG.ratings_chunk_size
    counts: defaultdict[int, int] = defaultdict(int)
    sums: defaultdict[int, float] = defaultdict(float)
    for chunk in pd.read_csv(path, usecols=["movieId", "rating"], chunksize=chunk_sz):
        grouped = chunk.groupby("movieId")["rating"].agg(["count", "sum"])
        for movie_id, row in grouped.iterrows():
            key = int(movie_id)
            counts[key] += int(row["count"])
            sums[key] += float(row["sum"])
    rows = [
        {"movielens_id": movie_id, "rating_count": count, "rating_mean": float(sums[movie_id] / count)}
        for movie_id, count in counts.items()
        if count > 0
    ]
    df = pd.DataFrame(rows)
    df["movielens_id"] = df["movielens_id"].astype("int32")
    df["rating_count"] = df["rating_count"].astype("int32")
    df["rating_mean"] = df["rating_mean"].astype("float32")
    return df


def summarize_tags(path: Path, *, chunksize: int | None = None, max_tags_per_movie: int | None = None) -> pd.DataFrame:
    """Stream MovieLens tags into per-movie tag summaries."""
    chunk_sz = chunksize or CONFIG.tags_chunk_size
    max_tags = max_tags_per_movie or CONFIG.max_tags_per_movie
    tags: defaultdict[int, list[str]] = defaultdict(list)
    seen: defaultdict[int, set[str]] = defaultdict(set)
    for chunk in pd.read_csv(path, usecols=["movieId", "tag"], chunksize=chunk_sz):
        chunk["tag"] = chunk["tag"].map(normalize_text)
        for row in chunk.dropna(subset=["tag"]).itertuples(index=False):
            movie_id = int(row.movieId)
            tag = str(row.tag)
            if tag and tag not in seen[movie_id] and len(tags[movie_id]) < max_tags:
                tags[movie_id].append(tag)
                seen[movie_id].add(tag)
    df = pd.DataFrame(
        {"movielens_id": movie_id, "tag_text": join_tokens(values)}
        for movie_id, values in tags.items()
    )
    if not df.empty:
        df["movielens_id"] = df["movielens_id"].astype("int32")
    return df


def prepare_movie_metadata(movies: pd.DataFrame) -> pd.DataFrame:
    """Clean and downcast TMDB movie metadata table."""
    frame = normalize_column_names(movies).copy()
    frame["movie_id"] = pd.to_numeric(frame["id"], errors="coerce").astype("Int64")
    frame = frame.dropna(subset=["movie_id", "title"]).copy()
    frame["movie_id"] = frame["movie_id"].astype("int32")
    frame["title"] = frame["title"].astype(str).str.strip()
    for column in ["overview", "tagline", "genres", "original_language"]:
        frame[column] = frame[column].fillna("").map(normalize_text) if column in frame else ""
    frame["release_year"] = pd.to_datetime(frame.get("release_date"), errors="coerce").dt.year.fillna(0).astype("int16")
    frame["vote_average"] = pd.to_numeric(frame.get("vote_average"), errors="coerce").fillna(0.0).astype("float32")
    frame["vote_count"] = pd.to_numeric(frame.get("vote_count"), errors="coerce").fillna(0.0).astype("int32")
    frame["popularity"] = pd.to_numeric(frame.get("popularity"), errors="coerce").fillna(0.0).astype("float32")
    return frame.drop_duplicates(subset=["movie_id"]).reset_index(drop=True)


def merge_movie_datasets(raw_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge TMDB metadata, credits, keywords, links, ratings, and tags."""
    movies = prepare_movie_metadata(raw_frames["TMDB_movie_dataset_v11"])

    credits = raw_frames["credits"].copy()
    credits["movie_id"] = pd.to_numeric(credits["id"], errors="coerce").astype("Int64")
    credits["cast_names"] = credits["cast"].map(lambda value: join_tokens(parse_name_list(value, limit=5)))
    credits["director_names"] = credits["crew"].map(lambda value: join_tokens(parse_directors(value)))
    credits = credits[["movie_id", "cast_names", "director_names"]].dropna(subset=["movie_id"]).drop_duplicates(subset=["movie_id"])
    credits["movie_id"] = credits["movie_id"].astype("int32")

    keywords = raw_frames["keywords"].copy()
    keywords["movie_id"] = pd.to_numeric(keywords["id"], errors="coerce").astype("Int64")
    keywords["keyword_names"] = keywords["keywords"].map(lambda value: join_tokens(parse_name_list(value)))
    keywords = keywords[["movie_id", "keyword_names"]].dropna(subset=["movie_id"]).drop_duplicates(subset=["movie_id"])
    keywords["movie_id"] = keywords["movie_id"].astype("int32")

    links = raw_frames["links"].copy()
    links["movie_id"] = pd.to_numeric(links["tmdbid"], errors="coerce").astype("Int64")
    links["movielens_id"] = pd.to_numeric(links["movieid"], errors="coerce").astype("Int64")
    links = links[["movie_id", "movielens_id"]].dropna(subset=["movie_id"]).drop_duplicates(subset=["movie_id"])
    links["movie_id"] = links["movie_id"].astype("int32")

    rating_summary = raw_frames["ratings"].copy()
    tag_summary = raw_frames["tags"].copy()

    merged = movies.merge(credits, on="movie_id", how="left")
    merged = merged.merge(keywords, on="movie_id", how="left")
    merged = merged.merge(links, on="movie_id", how="left")
    merged = merged.merge(rating_summary, on="movielens_id", how="left")
    merged = merged.merge(tag_summary, on="movielens_id", how="left")

    text_columns = ["cast_names", "director_names", "keyword_names", "tag_text"]
    merged[text_columns] = merged[text_columns].fillna("")
    merged["rating_count"] = merged["rating_count"].fillna(0).astype("int32")
    merged["rating_mean"] = merged["rating_mean"].fillna(0.0).astype("float32")
    return merged.drop_duplicates(subset=["movie_id"]).reset_index(drop=True)


def prepare_processed_movies(datasets_dir: Path | None = None) -> pd.DataFrame:
    """Load, clean, merge, validate, and build feature-engineered movie dataset."""
    from utils.feature_engineering import build_content_features

    raw_frames = load_raw_datasets(datasets_dir)
    merged = merge_movie_datasets(raw_frames)
    processed = build_content_features(merged)
    validate_movie_dataframe(processed)
    return processed


def save_processed_dataset(frame: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Persist the processed movie dataset as a Parquet file."""
    path = output_path or CONFIG.processed_data_dir / "processed_movies.parquet"
    return save_dataframe_parquet(frame, path)
