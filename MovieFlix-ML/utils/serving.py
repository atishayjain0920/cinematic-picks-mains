"""Production recommendation serving engine."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd

from utils.cache import RecommendationCache
from utils.cold_start import ColdStartEngine
from utils.config import CONFIG
from utils.feature_store import FeatureStore
from utils.logger import LOGGER
from utils.monitoring import ProductionMonitor
from utils.recommendation import RecommendationEngine


class ServingEngine:
    """Production serving engine combining caching, feature store, monitoring, and strategies."""

    def __init__(self, *, preload: bool = False) -> None:
        self.engine = RecommendationEngine(preload=preload)
        self.cache = RecommendationCache()
        self.monitor = ProductionMonitor()
        self.feature_store = FeatureStore()
        self.cold_start = ColdStartEngine()
        self._hydrated = False
        if preload:
            self.warmup()

    def warmup(self) -> None:
        """Preload model artifacts, precompute signals, and hydrate online FeatureStore."""
        movies, _, _, _ = self.engine._get_content()
        self.engine._get_collab()
        self.engine._get_hybrid()
        self.engine._get_precomputed_signals()
        if not self._hydrated:
            self.feature_store.hydrate_from_dataframe(movies)
            self._hydrated = True

    def _enrich_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attach online FeatureStore metadata (poster_path, overview, vote_average, release_date, genres)."""
        if not self._hydrated and self.engine._content_cache is not None:
            self.feature_store.hydrate_from_dataframe(self.engine._content_cache[0])
            self._hydrated = True
        enriched: list[dict[str, Any]] = []
        for rec in records:
            item = dict(rec)
            mid = item.get("movie_id")
            if mid is not None:
                meta = self.feature_store.get_online_movie_features(int(mid))
                if meta:
                    for field in ("poster_path", "overview", "vote_average", "release_date", "release_year", "genres"):
                        if field not in item and field in meta:
                            val = meta[field]
                            item[field] = None if pd.isna(val) else val
            enriched.append(item)
        return enriched

    def get_recommendations(
        self,
        movie_name: str = "Inception",
        user_id: int | None = None,
        top_n: int = 10,
        strategy: str = "hybrid",
        movie_id: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Serve recommendation request with caching and latency monitoring."""
        start_time = time.perf_counter()

        cache_kwargs = dict(kwargs)
        if "exclude_movie_ids" in cache_kwargs and isinstance(cache_kwargs["exclude_movie_ids"], set):
            cache_kwargs["exclude_movie_ids"] = sorted(cache_kwargs["exclude_movie_ids"])

        cache_enabled = CONFIG.cache_enabled
        if cache_enabled:
            cached_result = self.cache.get(
                movie_name,
                top_n,
                strategy,
                user_id=user_id,
                movie_id=movie_id,
                extra=cache_kwargs or None,
            )
            if cached_result is not None:
                latency = time.perf_counter() - start_time
                self.monitor.record_request(latency, success=True)
                return {
                    "recommendations": cached_result,
                    "strategy": strategy,
                    "cached": True,
                    "latency_ms": round(latency * 1000.0, 3),
                }

        try:
            results_df = self.engine.recommend(
                movie_name=movie_name,
                user_id=user_id,
                top_n=top_n,
                strategy=strategy,
                movie_id=movie_id,
                **kwargs,
            )
            records = self._enrich_records(results_df.to_dict(orient="records"))
            if cache_enabled:
                self.cache.set(
                    movie_name,
                    top_n,
                    strategy,
                    records,
                    user_id=user_id,
                    movie_id=movie_id,
                    extra=cache_kwargs or None,
                )

            latency = time.perf_counter() - start_time
            self.monitor.record_request(latency, success=True)

            return {
                "recommendations": records,
                "strategy": strategy,
                "cached": False,
                "latency_ms": round(latency * 1000.0, 3),
            }
        except Exception as err:
            latency = time.perf_counter() - start_time
            self.monitor.record_request(latency, success=False)
            LOGGER.error(f"Serving error for query '{movie_name}' (movie_id={movie_id}): {err}")
            raise
