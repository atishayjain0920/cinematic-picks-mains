"""Offline and Online Feature Store interface for MovieFlix ML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from utils.config import CONFIG
from utils.logger import LOGGER
from utils.storage import load_dataframe_parquet, save_dataframe_parquet


class FeatureStore:
    """Centralized Feature Store for offline dataset features and online low-latency lookups."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or CONFIG.feature_store_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._online_movie_cache: dict[int, dict[str, Any]] = {}

    def push_movie_features(self, df: pd.DataFrame, version: str = "v1") -> Path:
        """Register and store offline movie feature table."""
        path = self.base_dir / f"movie_features_{version}.parquet"
        save_dataframe_parquet(df, path)
        
        # Populate online memory cache
        for row in df.itertuples(index=False):
            movie_id = getattr(row, "movie_id", None)
            if movie_id is not None:
                self._online_movie_cache[int(movie_id)] = row._asdict()
                
        LOGGER.info(f"Pushed {len(df)} movie features to Feature Store version '{version}'.")
        return path

    def hydrate_from_dataframe(self, df: pd.DataFrame) -> int:
        """Populate in-memory online movie feature cache from a processed DataFrame."""
        cols = [
            c
            for c in ("movie_id", "title", "poster_path", "overview", "vote_average", "release_date", "release_year", "genres", "popularity")
            if c in df.columns
        ]
        if "movie_id" not in cols:
            return 0
        sub = df[cols]
        for row in sub.itertuples(index=False):
            mid = getattr(row, "movie_id", None)
            if mid is not None:
                self._online_movie_cache[int(mid)] = row._asdict()
        LOGGER.info(f"Hydrated FeatureStore online cache with {len(self._online_movie_cache)} movies.")
        return len(self._online_movie_cache)

    def get_online_movie_features(self, movie_id: int) -> dict[str, Any] | None:
        """Low-latency fetch of online movie features for real-time inference."""
        return self._online_movie_cache.get(movie_id)

    def load_offline_movie_features(self, version: str = "v1") -> pd.DataFrame:
        """Load offline movie features Parquet table."""
        path = self.base_dir / f"movie_features_{version}.parquet"
        return load_dataframe_parquet(path)
