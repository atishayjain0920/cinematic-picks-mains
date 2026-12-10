"""High-performance in-memory LRU cache for recommendation query responses."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any

from utils.config import CONFIG


class RecommendationCache:
    """Thread-safe LRU cache with TTL eviction."""

    def __init__(self, max_size: int | None = None, ttl_seconds: int | None = None) -> None:
        self.max_size = max_size if max_size is not None else CONFIG.cache_max_size
        self.ttl_seconds = ttl_seconds if ttl_seconds is not None else CONFIG.cache_ttl_seconds
        self._cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def _make_key(
        self,
        query: str,
        top_n: int,
        strategy: str,
        user_id: int | None = None,
        movie_id: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        normalized_extra = ""
        if extra:
            cleaned: dict[str, Any] = {}
            for k, v in sorted(extra.items()):
                if isinstance(v, list):
                    cleaned[k] = sorted(str(item).strip().lower() for item in v)
                else:
                    cleaned[k] = v
            normalized_extra = json.dumps(cleaned, sort_keys=True, default=str)
        return f"{query.lower().strip()}:{movie_id or 0}:{top_n}:{strategy.lower().strip()}:{user_id if user_id is not None else 'anon'}:{normalized_extra}"

    def get(
        self,
        query: str,
        top_n: int,
        strategy: str,
        user_id: int | None = None,
        movie_id: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Any | None:
        """Retrieve response from cache if present and valid."""
        key = self._make_key(query, top_n, strategy, user_id=user_id, movie_id=movie_id, extra=extra)
        with self._lock:
            if key in self._cache:
                created_at, value = self._cache[key]
                if time.time() - created_at <= self.ttl_seconds:
                    self._cache.move_to_end(key)
                    self._hits += 1
                    return value
                del self._cache[key]
            self._misses += 1
            return None

    def set(
        self,
        query: str,
        top_n: int,
        strategy: str,
        value: Any,
        user_id: int | None = None,
        movie_id: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Set cache entry with current timestamp."""
        if self.max_size <= 0:
            return
        key = self._make_key(query, top_n, strategy, user_id=user_id, movie_id=movie_id, extra=extra)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = (time.time(), value)
            if len(self._cache) > self.max_size:
                self._cache.popitem(last=False)

    def stats(self) -> dict[str, int | float]:
        """Return hit count, miss count, and hit ratio."""
        with self._lock:
            total = self._hits + self._misses
            hit_ratio = (self._hits / total) if total > 0 else 0.0
            return {
                "size": len(self._cache),
                "hits": self._hits,
                "misses": self._misses,
                "hit_ratio": float(hit_ratio),
            }

    def invalidate_user(self, user_id: int) -> int:
        """Remove all cached entries belonging to a specific user_id."""
        needle = f":{int(user_id)}:"
        with self._lock:
            keys_to_delete = [k for k in self._cache if needle in k]
            for k in keys_to_delete:
                del self._cache[k]
            return len(keys_to_delete)

    def clear(self) -> None:
        """Clear all entries and reset hit/miss counters."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0
