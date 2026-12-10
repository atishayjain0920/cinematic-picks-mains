"""Phase 3 tests for FeatureStore hydration, sparse_user, internal key auth, and latency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from api.app import app, serving_engine


def test_serving_warmup_hydrates_feature_store_and_enriches_records() -> None:
    """Warmup should populate FeatureStore and enrich recommendations with metadata."""
    serving_engine.warmup()
    assert serving_engine._hydrated is True
    assert serving_engine.feature_store.get_online_movie_features(27205) is not None

    client = TestClient(app)
    res = client.post("/recommend", json={"movie_id": 27205, "top_n": 3, "strategy": "content"})
    assert res.status_code == 200
    recs = res.json()["recommendations"]
    assert len(recs) == 3
    assert "poster_path" in recs[0]
    assert "vote_average" in recs[0]


def test_sparse_user_and_exclude_movie_ids_via_api() -> None:
    """FastAPI /recommend should support sparse_user strategy and exclude_movie_ids."""
    client = TestClient(app)
    res = client.post(
        "/recommend",
        json={
            "strategy": "sparse_user",
            "liked_movie_ids": [27205, 157336],
            "exclude_movie_ids": [27205, 157336, 155],
            "top_n": 5,
        },
    )
    assert res.status_code == 200
    ids = {r["movie_id"] for r in res.json()["recommendations"]}
    assert ids.isdisjoint({27205, 157336, 155})


def test_internal_api_key_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    """When ML_INTERNAL_API_KEY is set, requests without matching X-Internal-Key are rejected."""
    monkeypatch.setenv("ML_INTERNAL_API_KEY", "secret-internal-key")
    client = TestClient(app)

    r_no_key = client.post("/recommend", json={"strategy": "popular", "top_n": 2})
    assert r_no_key.status_code == 403

    r_ok = client.post(
        "/recommend",
        headers={"X-Internal-Key": "secret-internal-key"},
        json={"strategy": "popular", "top_n": 2},
    )
    assert r_ok.status_code == 200


def test_concurrent_serving_requests_and_cache_hits() -> None:
    """Concurrent requests to /recommend should succeed safely and populate cache."""
    serving_engine.warmup()
    serving_engine.cache.clear()
    client = TestClient(app)

    def call_once(idx: int) -> tuple[int, bool]:
        r = client.post(
            "/recommend",
            json={"movie_id": 27205, "user_id": idx % 2, "top_n": 5, "strategy": "hybrid"},
        )
        return r.status_code, r.json()["cached"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(call_once, range(20)))

    assert all(status == 200 for status, _ in outcomes)
    assert any(cached for _, cached in outcomes)


def test_cache_invalidation_on_feedback_and_all_seven_strategies_concurrent(tmp_path: pytest.TempPathFactory) -> None:
    """Cache invalidation clears user entries, and all 7 strategies succeed concurrently."""
    serving_engine.warmup()
    serving_engine.cache.clear()
    client = TestClient(app)

    # Populate cache for user 1_000_000_042
    r1 = client.post("/recommend", json={"movie_id": 27205, "user_id": 1_000_000_042, "top_n": 3, "strategy": "hybrid"})
    assert r1.status_code == 200 and r1.json()["cached"] is False
    r2 = client.post("/recommend", json={"movie_id": 27205, "user_id": 1_000_000_042, "top_n": 3, "strategy": "hybrid"})
    assert r2.status_code == 200 and r2.json()["cached"] is True

    # Invalidate user cache via endpoint
    inv = client.post("/cache/invalidate/1000000042")
    assert inv.status_code == 200 and inv.json()["removed_entries"] >= 1

    r3 = client.post("/recommend", json={"movie_id": 27205, "user_id": 1_000_000_042, "top_n": 3, "strategy": "hybrid"})
    assert r3.status_code == 200 and r3.json()["cached"] is False

    # Concurrent calls across all 7 strategies
    payloads = [
        {"movie_id": 27205, "top_n": 5, "strategy": "content"},
        {"movie_id": 27205, "user_id": 1, "top_n": 5, "strategy": "collaborative"},
        {"movie_id": 27205, "user_id": 1, "top_n": 5, "strategy": "hybrid"},
        {"top_n": 5, "strategy": "popular"},
        {"top_n": 5, "strategy": "trending"},
        {"top_n": 5, "strategy": "cold_start", "preferred_genres": ["Science Fiction"]},
        {"top_n": 5, "strategy": "sparse_user", "liked_movie_ids": [27205, 157336]},
    ]
    with ThreadPoolExecutor(max_workers=7) as pool:
        results = list(pool.map(lambda p: client.post("/recommend", json=p), payloads * 3))
    assert all(r.status_code == 200 and len(r.json()["recommendations"]) > 0 for r in results)
