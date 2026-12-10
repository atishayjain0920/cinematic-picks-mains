"""Production FastAPI web server for MovieFlix ML recommendations."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from utils.config import CONFIG
from utils.feedback import ALLOWED_EVENT_TYPES, FeedbackPipeline
from utils.logger import LOGGER
from utils.model_registry import ModelRegistry
from utils.serving import ServingEngine

# Initialize production serving components
serving_engine = ServingEngine()
feedback_pipeline = FeedbackPipeline()
model_registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
    """Preload ML artifacts and hydrate FeatureStore once at startup."""
    try:
        serving_engine.warmup()
        LOGGER.info("ML ServingEngine warmup complete.")
    except (FileNotFoundError, RuntimeError, OSError) as err:
        LOGGER.warning(f"ServingEngine warmup deferred: {err}")
    yield


app = FastAPI(
    title="MovieFlix ML Recommendation API",
    description="Production MLOps recommendation service supporting content, collaborative, hybrid, popular, trending, cold_start, and sparse_user strategies.",
    version=CONFIG.version,
    lifespan=lifespan,
)

# Enable CORS (only allow credentials when origins are explicitly restricted)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CONFIG.api_cors_origins,
    allow_credentials="*" not in CONFIG.api_cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _verify_internal_key(x_internal_key: str | None) -> None:
    """Enforce internal service key when ML_INTERNAL_API_KEY is configured."""
    expected = os.getenv("ML_INTERNAL_API_KEY", "").strip()
    if expected and x_internal_key != expected:
        raise HTTPException(status_code=403, detail="Forbidden: invalid internal service key.")


class RecommendRequest(BaseModel):
    movie_name: str = Field(default="Inception", description="Movie title for content/hybrid query")
    movie_id: int | None = Field(default=None, ge=1, description="Optional stable TMDB movie_id (preferred over title)")
    user_id: int | None = Field(default=None, ge=0, description="Optional user ID for personalized scoring")
    top_n: int = Field(default=CONFIG.api_default_top_n, ge=1, le=100, description="Number of recommendations to return")
    strategy: str = Field(default=CONFIG.api_default_strategy, description="Recommendation strategy (content, collaborative, hybrid, popular, trending, cold_start, sparse_user)")
    preferred_genres: list[str] | None = Field(default=None, description="Optional genre list for cold-start/sparse_user query")
    liked_movie_ids: list[int] | None = Field(default=None, description="Optional liked movie IDs for sparse_user strategy")
    exclude_movie_ids: list[int] | None = Field(default=None, description="Optional movie IDs already seen by the user")


class FeedbackRequest(BaseModel):
    user_id: int = Field(ge=0, description="User ID performing interaction")
    movie_id: int = Field(ge=1, description="Movie ID interacted with")
    event_type: str = Field(description="Event type (click, rating, view, dismiss, impression)")
    payload: dict[str, Any] | None = Field(default=None, description="Event payload metadata")


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Health check endpoint returning system status, warmup state, and memory metrics."""
    from utils.logger import get_memory_usage_mb
    return {
        "status": "healthy",
        "service": "MovieFlix ML API",
        "version": CONFIG.version,
        "warmed_up": serving_engine.engine._content_cache is not None,
        "rss_memory_mb": round(get_memory_usage_mb(), 2),
    }


@app.post("/recommend")
def get_recommendations(
    req: RecommendRequest,
    x_internal_key: str | None = Header(default=None, alias="X-Internal-Key"),
) -> dict[str, Any]:
    """Recommendation endpoint serving recommendations with caching."""
    _verify_internal_key(x_internal_key)
    try:
        kwargs: dict[str, Any] = {}
        if req.preferred_genres:
            kwargs["preferred_genres"] = req.preferred_genres
        if req.liked_movie_ids:
            kwargs["liked_movie_ids"] = req.liked_movie_ids
        if req.exclude_movie_ids:
            kwargs["exclude_movie_ids"] = set(req.exclude_movie_ids)

        res = serving_engine.get_recommendations(
            movie_name=req.movie_name,
            movie_id=req.movie_id,
            user_id=req.user_id,
            top_n=req.top_n,
            strategy=req.strategy,
            **kwargs,
        )
        return res
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except FileNotFoundError as err:
        LOGGER.error(f"Missing model artifacts: {err}")
        raise HTTPException(status_code=503, detail="Recommendation artifacts unavailable.") from err
    except Exception as err:
        LOGGER.error(f"API Error: {err}")
        raise HTTPException(status_code=500, detail="Internal recommendation error.") from err


@app.post("/feedback")
def log_user_feedback(
    req: FeedbackRequest,
    x_internal_key: str | None = Header(default=None, alias="X-Internal-Key"),
) -> dict[str, Any]:
    """Ingest user feedback events into the feedback pipeline."""
    _verify_internal_key(x_internal_key)
    normalized_event = req.event_type.strip().lower()
    if normalized_event not in ALLOWED_EVENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid event_type '{req.event_type}'. Allowed: {sorted(ALLOWED_EVENT_TYPES)}",
        )
    try:
        logged = feedback_pipeline.log_event(
            user_id=req.user_id,
            movie_id=req.movie_id,
            event_type=normalized_event,
            payload=req.payload,
        )
        invalidated = serving_engine.cache.invalidate_user(req.user_id)
        return {
            "status": "success",
            "deduplicated": not logged,
            "cache_invalidated": invalidated,
            "message": "Feedback event logged successfully." if logged else "Duplicate feedback event skipped.",
        }
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except Exception as err:
        LOGGER.error(f"Feedback API Error: {err}")
        raise HTTPException(status_code=500, detail="Failed to log feedback event.") from err


@app.post("/cache/invalidate/{user_id}")
def invalidate_user_cache(
    user_id: int,
    x_internal_key: str | None = Header(default=None, alias="X-Internal-Key"),
) -> dict[str, Any]:
    """Invalidate all cached recommendation entries for a given user_id."""
    _verify_internal_key(x_internal_key)
    if user_id < 0:
        raise HTTPException(status_code=400, detail="user_id must be non-negative.")
    removed = serving_engine.cache.invalidate_user(user_id)
    return {"status": "success", "user_id": user_id, "removed_entries": removed}


@app.get("/metrics")
def get_telemetry_metrics() -> dict[str, Any]:
    """Return latency percentiles, request counts, and cache statistics."""
    telemetry = serving_engine.monitor.get_telemetry_report()
    cache_stats = serving_engine.cache.stats()
    return {
        "telemetry": telemetry,
        "cache": cache_stats,
    }


@app.get("/models")
def get_model_registry_status() -> dict[str, Any]:
    """Return current Production model version and registry details."""
    prod_version = model_registry.get_production_version()
    return {
        "production_model": prod_version,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host=CONFIG.api_host, port=CONFIG.api_port, reload=True)
