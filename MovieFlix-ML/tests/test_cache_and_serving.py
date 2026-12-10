"""Tests for RecommendationCache and ProductionMonitor."""

from utils.cache import RecommendationCache
from utils.monitoring import ProductionMonitor


def test_recommendation_cache_hit_and_miss() -> None:
    cache = RecommendationCache(max_size=10, ttl_seconds=60)
    
    assert cache.get("Inception", 10, "hybrid") is None
    
    data = [{"title": "Interstellar", "movie_id": 2}]
    cache.set("Inception", 10, "hybrid", data)
    
    retrieved = cache.get("Inception", 10, "hybrid")
    assert retrieved == data
    
    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1


def test_production_monitor_telemetry() -> None:
    monitor = ProductionMonitor()
    monitor.record_request(0.010, success=True)
    monitor.record_request(0.020, success=True)
    
    report = monitor.get_telemetry_report()
    assert report["total_requests"] == 2
    assert report["p50_latency_ms"] > 0
