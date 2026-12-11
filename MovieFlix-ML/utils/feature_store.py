"""Offline and Online Feature Store interface for MovieFlix ML."""

from __future__ import annotations

import contextlib
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd

from utils.config import CONFIG
from utils.logger import LOGGER
from utils.storage import load_dataframe_parquet, save_dataframe_parquet

FEATURE_COLUMNS: tuple[str, ...] = (
    "movie_id",
    "title",
    "poster_path",
    "overview",
    "vote_average",
    "release_date",
    "release_year",
    "genres",
    "popularity",
)


def _clean_sql_value(value: Any) -> Any:
    """Convert pandas/numpy scalars or NA values to native Python types for SQLite."""
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


class FeatureStore:
    """Centralized Feature Store for offline dataset features and lazy bounded online lookups."""

    def __init__(self, base_dir: Path | None = None, max_cache_size: int = 512) -> None:
        self.base_dir = base_dir or CONFIG.feature_store_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.max_cache_size = max(1, int(max_cache_size))
        self._online_movie_cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._lock = threading.RLock()
        self._db_path = self.base_dir / "online_features.sqlite"
        self._indexed_count = 0
        self._init_db()

    def _connect(self) -> contextlib.closing[sqlite3.Connection]:
        return contextlib.closing(sqlite3.connect(self._db_path, check_same_thread=False))

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS movie_features (
                    movie_id INTEGER PRIMARY KEY,
                    title TEXT,
                    poster_path TEXT,
                    overview TEXT,
                    vote_average REAL,
                    release_date TEXT,
                    release_year INTEGER,
                    genres TEXT,
                    popularity REAL
                )
                """
            )
            row = conn.execute("SELECT COUNT(*) FROM movie_features").fetchone()
            self._indexed_count = int(row[0]) if row else 0

    def is_populated(self, expected_count: int | None = None) -> bool:
        """Return True if SQLite store already has records (optionally matching expected_count)."""
        if self._indexed_count <= 0:
            return False
        if expected_count is not None:
            return self._indexed_count == expected_count
        return True

    def push_movie_features(self, df: pd.DataFrame, version: str = "v1") -> Path:
        """Register and store offline movie feature table and index online lookup."""
        path = self.base_dir / f"movie_features_{version}.parquet"
        save_dataframe_parquet(df, path)
        self.hydrate_from_dataframe(df)
        LOGGER.info(f"Pushed {len(df)} movie features to Feature Store version '{version}'.")
        return path

    def hydrate_from_dataframe(self, df: pd.DataFrame) -> int:
        """Index movie metadata into disk-backed SQLite without keeping all rows in RAM."""
        if "movie_id" not in df.columns or df.empty:
            return 0

        sub_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
        # Skip full rewrite if SQLite already contains the same catalog count and sample movie_id
        first_mid = _clean_sql_value(df["movie_id"].iloc[0])
        if first_mid is not None:
            with self._lock, self._connect() as conn:
                existing_count = conn.execute("SELECT COUNT(*) FROM movie_features").fetchone()[0]
                if existing_count == len(df):
                    found = conn.execute(
                        "SELECT 1 FROM movie_features WHERE movie_id = ? LIMIT 1",
                        (int(first_mid),),
                    ).fetchone()
                    if found is not None:
                        self._indexed_count = int(existing_count)
                        LOGGER.info(f"FeatureStore SQLite index ready ({self._indexed_count} movies).")
                        return self._indexed_count

        sub = df[sub_cols]
        col_positions = {col: idx for idx, col in enumerate(sub_cols)}

        def _row_tuple(raw_row: tuple[Any, ...]) -> tuple[Any, ...]:
            mid = _clean_sql_value(raw_row[col_positions["movie_id"]])
            return (
                int(mid) if mid is not None else None,
                _clean_sql_value(raw_row[col_positions["title"]]) if "title" in col_positions else None,
                _clean_sql_value(raw_row[col_positions["poster_path"]]) if "poster_path" in col_positions else None,
                _clean_sql_value(raw_row[col_positions["overview"]]) if "overview" in col_positions else None,
                float(_clean_sql_value(raw_row[col_positions["vote_average"]]))
                if "vote_average" in col_positions and _clean_sql_value(raw_row[col_positions["vote_average"]]) is not None
                else None,
                _clean_sql_value(raw_row[col_positions["release_date"]]) if "release_date" in col_positions else None,
                int(_clean_sql_value(raw_row[col_positions["release_year"]]))
                if "release_year" in col_positions and _clean_sql_value(raw_row[col_positions["release_year"]]) is not None
                else None,
                _clean_sql_value(raw_row[col_positions["genres"]]) if "genres" in col_positions else None,
                float(_clean_sql_value(raw_row[col_positions["popularity"]]))
                if "popularity" in col_positions and _clean_sql_value(raw_row[col_positions["popularity"]]) is not None
                else None,
            )

        with self._lock, self._connect() as conn, conn:
            conn.execute("DELETE FROM movie_features")
            batch: list[tuple[Any, ...]] = []
            for raw_row in sub.itertuples(index=False, name=None):
                item = _row_tuple(raw_row)
                if item[0] is not None:
                    batch.append(item)
                if len(batch) >= 5000:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO movie_features
                        (movie_id, title, poster_path, overview, vote_average, release_date, release_year, genres, popularity)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        batch,
                    )
                    batch.clear()
            if batch:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO movie_features
                    (movie_id, title, poster_path, overview, vote_average, release_date, release_year, genres, popularity)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )
            self._indexed_count = int(conn.execute("SELECT COUNT(*) FROM movie_features").fetchone()[0])
            self._online_movie_cache.clear()

        LOGGER.info(f"Indexed FeatureStore SQLite cache with {self._indexed_count} movies.")
        return self._indexed_count

    def get_online_movie_features(self, movie_id: int) -> dict[str, Any] | None:
        """Low-latency lazy fetch of online movie features backed by bounded LRU + SQLite."""
        mid = int(movie_id)
        with self._lock:
            cached = self._online_movie_cache.get(mid)
            if cached is not None:
                self._online_movie_cache.move_to_end(mid)
                return cached

        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT movie_id, title, poster_path, overview, vote_average, release_date, release_year, genres, popularity
                FROM movie_features
                WHERE movie_id = ?
                """,
                (mid,),
            ).fetchone()

        if row is None:
            return None

        record = dict(zip(FEATURE_COLUMNS, row, strict=True))
        with self._lock:
            self._online_movie_cache[mid] = record
            self._online_movie_cache.move_to_end(mid)
            while len(self._online_movie_cache) > self.max_cache_size:
                self._online_movie_cache.popitem(last=False)
        return record

    def cache_size(self) -> int:
        """Return current number of entries in the bounded in-memory LRU cache."""
        with self._lock:
            return len(self._online_movie_cache)

    def load_offline_movie_features(self, version: str = "v1") -> pd.DataFrame:
        """Load offline movie features Parquet table."""
        path = self.base_dir / f"movie_features_{version}.parquet"
        return load_dataframe_parquet(path)
