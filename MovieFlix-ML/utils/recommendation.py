"""Content recommendation training, Strategy Pattern engine, and multi-strategy inference."""

from __future__ import annotations

import gc
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from utils.cold_start import ColdStartEngine
from utils.collaborative import CollaborativeModelBundle, load_collaborative_bundle
from utils.config import CONFIG
from utils.logger import LOGGER
from utils.storage import (
    load_dataframe_parquet,
    load_model_artifact,
    load_sparse_matrix,
    save_dataframe_parquet,
    save_model_artifact,
    save_sparse_matrix,
)
from utils.vectorization import fit_text_vectorizer


@dataclass(frozen=True)
class ContentModelArtifacts:
    """Filesystem locations for trained content recommendation artifacts."""

    processed_movies_path: Path
    vectorizer_path: Path
    nearest_neighbors_path: Path
    matrix_path: Path


def default_content_artifact_paths() -> ContentModelArtifacts:
    """Return default artifact paths for content model."""
    return ContentModelArtifacts(
        processed_movies_path=CONFIG.processed_data_dir / "processed_movies.parquet",
        vectorizer_path=CONFIG.models_dir / "vectorizers" / "tfidf_vectorizer.pkl",
        nearest_neighbors_path=CONFIG.models_dir / "content" / "nearest_neighbors.pkl",
        matrix_path=CONFIG.models_dir / "content" / "movie_vectors.npz",
    )


def train_content_recommender(
    movies: pd.DataFrame,
    *,
    n_neighbors: int | None = None,
    max_features: int | None = None,
    min_df: int | None = None,
) -> tuple[TfidfVectorizer, csr_matrix, NearestNeighbors]:
    """Train a sparse TF-IDF plus cosine NearestNeighbors content recommender."""
    if "content_text" not in movies.columns:
        raise ValueError("movies must include a content_text column.")
    texts = movies["content_text"].fillna("").astype(str).tolist()
    
    n_neigh = n_neighbors or CONFIG.content_n_neighbors
    max_feat = max_features or CONFIG.content_max_features
    min_df_val = min_df or CONFIG.content_min_df

    vectorizer, matrix = fit_text_vectorizer(texts, max_features=max_feat, min_df=min_df_val)
    model = NearestNeighbors(metric=CONFIG.content_metric, algorithm=CONFIG.content_algorithm, n_neighbors=min(n_neigh, len(movies)))
    model.fit(matrix)
    return vectorizer, matrix, model


def save_content_artifacts(
    movies: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    matrix: csr_matrix,
    model: NearestNeighbors,
    paths: ContentModelArtifacts | None = None,
) -> ContentModelArtifacts:
    """Save processed movies (Parquet), vectorizer, sparse matrix (.npz), and neighbor model."""
    output_paths = paths or default_content_artifact_paths()
    save_dataframe_parquet(movies, output_paths.processed_movies_path)
    save_model_artifact(vectorizer, output_paths.vectorizer_path)
    save_model_artifact(model, output_paths.nearest_neighbors_path)
    save_sparse_matrix(matrix, output_paths.matrix_path)
    return output_paths


def load_content_artifacts(
    paths: ContentModelArtifacts | None = None,
    *,
    include_vectorizer: bool = True,
    reuse_nn_matrix: bool = False,
) -> tuple[pd.DataFrame, TfidfVectorizer | None, csr_matrix, NearestNeighbors]:
    """Load processed movies and content recommender artifacts."""
    artifact_paths = paths or default_content_artifact_paths()

    # Fallback check if parquet exists or legacy pkl
    if artifact_paths.processed_movies_path.exists():
        movies = load_dataframe_parquet(artifact_paths.processed_movies_path)
    else:
        legacy_pkl = CONFIG.processed_data_dir / "processed_movies.pkl"
        movies = pd.read_pickle(legacy_pkl)

    vectorizer = load_model_artifact(artifact_paths.vectorizer_path) if include_vectorizer else None
    model = load_model_artifact(artifact_paths.nearest_neighbors_path)
    if reuse_nn_matrix and hasattr(model, "_fit_X"):
        matrix = model._fit_X
    else:
        matrix = load_sparse_matrix(artifact_paths.matrix_path)
    return movies, vectorizer, matrix, model


def _pick_best_candidate(movies: pd.DataFrame, positions: np.ndarray) -> int:
    """Pick the most prominent movie position when duplicate titles exist."""
    if len(positions) == 1:
        return int(positions[0])
    subset = movies.iloc[positions]
    sort_cols = [col for col in ("vote_count", "popularity") if col in subset.columns]
    if not sort_cols:
        return int(positions[0])
    scores = pd.DataFrame(index=range(len(positions)))
    for col in sort_cols:
        scores[col] = pd.to_numeric(subset[col], errors="coerce").fillna(0.0).to_numpy()
    best_rel = int(scores.sort_values(sort_cols, ascending=False).index[0])
    return int(positions[best_rel])


def resolve_movie_row_index(
    movies: pd.DataFrame,
    movie_name: str | None = None,
    movie_id: int | None = None,
) -> int:
    """Resolve positional row index (0..N-1) by movie_id first, then case-insensitive title."""
    if movies.empty:
        raise ValueError("Movie catalog is empty.")

    if movie_id is not None:
        if int(movie_id) <= 0:
            raise ValueError(f"movie_id must be positive, got {movie_id}")
        movie_ids = pd.to_numeric(movies["movie_id"], errors="coerce")
        matches = np.flatnonzero(movie_ids.to_numpy() == int(movie_id))
        if len(matches) == 0:
            raise ValueError(f"Movie ID not found: {movie_id}")
        return int(matches[0])

    query = (movie_name or "").strip().lower()
    if not query:
        raise ValueError("Either movie_id or non-empty movie_name must be provided.")

    titles = movies["title"].fillna("").astype(str).str.strip().str.lower().to_numpy()
    exact_positions = np.flatnonzero(titles == query)
    if len(exact_positions) > 0:
        return _pick_best_candidate(movies, exact_positions)

    contains_mask = movies["title"].fillna("").astype(str).str.lower().str.contains(query, regex=False).to_numpy()
    contains_positions = np.flatnonzero(contains_mask)
    if len(contains_positions) > 0:
        return _pick_best_candidate(movies, contains_positions)

    raise ValueError(f"Movie not found: {movie_name}")


def find_movie_index(movies: pd.DataFrame, movie_name: str) -> int:
    """Find best matching positional movie row index by case-insensitive title."""
    return resolve_movie_row_index(movies, movie_name=movie_name)


def recommend_content(
    movie_name: str,
    movies: pd.DataFrame,
    matrix: csr_matrix,
    model: NearestNeighbors,
    *,
    movie_id: int | None = None,
    top_n: int = 10,
    exclude_movie_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Return similar movies using sparse nearest-neighbor cosine distance."""
    if top_n <= 0:
        raise ValueError("top_n must be positive.")
    row_index = resolve_movie_row_index(movies, movie_name=movie_name, movie_id=movie_id)
    excluded = exclude_movie_ids or set()
    neighbor_count = min(top_n + 1 + len(excluded), len(movies))
    distances, indices = model.kneighbors(matrix[row_index], n_neighbors=neighbor_count)

    records: list[dict[str, object]] = []
    for distance, index in zip(distances[0], indices[0], strict=False):
        if int(index) == row_index:
            continue
        movie = movies.iloc[int(index)]
        m_id = int(movie["movie_id"])
        if m_id in excluded:
            continue
        records.append(
            {
                "title": movie["title"],
                "movie_id": m_id,
                "similarity_score": float(1.0 - distance),
            }
        )
        if len(records) >= top_n:
            break
    return pd.DataFrame(records, columns=["title", "movie_id", "similarity_score"])


def recommend_popular(
    movies: pd.DataFrame,
    top_n: int = 10,
    *,
    exclude_movie_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Return top popular movies based on configured Bayesian vote and rating-count weights."""
    if top_n <= 0:
        raise ValueError("top_n must be positive.")
    if movies.empty:
        return pd.DataFrame(columns=["title", "movie_id", "popularity_score"])

    frame = movies.copy()
    if exclude_movie_ids:
        frame = frame[~frame["movie_id"].astype(int).isin(exclude_movie_ids)]
        if frame.empty:
            return pd.DataFrame(columns=["title", "movie_id", "popularity_score"])
    mean_rating = float(frame["vote_average"].mean()) if "vote_average" in frame else 5.0
    votes = pd.to_numeric(frame.get("vote_count", pd.Series(0, index=frame.index)), errors="coerce").fillna(0.0)
    ratings = pd.to_numeric(frame.get("vote_average", pd.Series(0, index=frame.index)), errors="coerce").fillna(0.0)
    rating_counts = pd.to_numeric(
        frame.get("rating_count", pd.Series(0, index=frame.index)), errors="coerce"
    ).fillna(0.0)

    prior = 100.0
    bayesian_vote = ((votes * ratings) + (prior * mean_rating)) / (votes + prior)

    vote_w = max(CONFIG.popular_vote_weight, 0.0)
    rc_w = max(CONFIG.popular_rating_count_weight, 0.0)
    total_w = (vote_w + rc_w) or 1.0
    if rc_w > 0 and rating_counts.max() > 0:
        rc_norm = np.log1p(rating_counts) / float(np.log1p(rating_counts.max()))
        frame["popularity_score"] = ((vote_w / total_w) * (bayesian_vote / 10.0) + (rc_w / total_w) * rc_norm) * 10.0
    else:
        frame["popularity_score"] = bayesian_vote

    results = frame.sort_values("popularity_score", ascending=False).head(top_n)
    return results[["title", "movie_id", "popularity_score"]].reset_index(drop=True)


def recommend_trending(
    movies: pd.DataFrame,
    top_n: int = 10,
    *,
    exclude_movie_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Return top trending movies using normalized recency and log-scaled TMDB popularity."""
    if top_n <= 0:
        raise ValueError("top_n must be positive.")
    if movies.empty:
        return pd.DataFrame(columns=["title", "movie_id", "trending_score"])

    frame = movies.copy()
    if exclude_movie_ids:
        frame = frame[~frame["movie_id"].astype(int).isin(exclude_movie_ids)]
        if frame.empty:
            return pd.DataFrame(columns=["title", "movie_id", "trending_score"])
    current_year = datetime.now(timezone.utc).year
    years = pd.to_numeric(frame.get("release_year", pd.Series(0, index=frame.index)), errors="coerce")
    valid_mask = years.notna() & (years > 0)
    clamped_years = years.where(valid_mask, np.nan).clip(upper=current_year)
    if clamped_years.notna().any():
        min_year = float(clamped_years.min())
        max_year = float(clamped_years.max())
        if max_year > min_year:
            norm_years = ((clamped_years - min_year) / (max_year - min_year)).fillna(0.0).clip(0.0, 1.0)
        else:
            norm_years = valid_mask.astype("float32")
    else:
        norm_years = pd.Series(0.0, index=frame.index, dtype="float32")

    raw_pops = pd.to_numeric(frame.get("popularity", pd.Series(0, index=frame.index)), errors="coerce").fillna(0.0).clip(lower=0.0)
    log_pops = np.log1p(raw_pops)
    pop_max = float(log_pops.max())
    pop_min = float(log_pops.min())
    if pop_max > pop_min:
        norm_pops = ((log_pops - pop_min) / (pop_max - pop_min)).clip(0.0, 1.0)
    else:
        norm_pops = pd.Series(0.0, index=frame.index, dtype="float32")

    frame["trending_score"] = (0.3 * norm_years) + (0.7 * norm_pops)
    results = frame.sort_values("trending_score", ascending=False).head(top_n)
    return results[["title", "movie_id", "trending_score"]].reset_index(drop=True)


def _min_max_normalize_dict(scores: dict[int, float]) -> dict[int, float]:
    """Normalize a {id: score} mapping into [0.0, 1.0]."""
    if not scores:
        return {}
    vals = np.fromiter(scores.values(), dtype=np.float64)
    min_val = float(vals.min())
    max_val = float(vals.max())
    denom = max_val - min_val
    if denom <= 0.0:
        return {k: 1.0 if v > 0 else 0.0 for k, v in scores.items()}
    return {k: float((v - min_val) / denom) for k, v in scores.items()}


SERVING_MOVIE_COLUMNS: tuple[str, ...] = (
    "movie_id",
    "title",
    "genres",
    "vote_average",
    "vote_count",
    "rating_count",
    "popularity",
    "release_year",
    "release_date",
)


class RecommendationEngine:
    """Extensible Strategy Pattern Recommendation Engine."""

    def __init__(self, *, preload: bool = False, feature_store: Any = None) -> None:
        self.strategies: dict[str, Callable[..., pd.DataFrame]] = {}
        self.cold_start = ColdStartEngine()
        self._load_lock = threading.RLock()
        self._feature_store = feature_store
        self._movies_cache: pd.DataFrame | None = None
        self._content_cache: tuple[pd.DataFrame, TfidfVectorizer | None, csr_matrix, NearestNeighbors] | None = None
        self._movie_id_to_row: dict[int, int] | None = None
        self._movie_ids_arr: np.ndarray | None = None
        self._titles_list: list[str] | None = None
        self._normalized_genres: list[str] | None = None
        self._collab_cache: CollaborativeModelBundle | None = None
        self._hybrid_cache: Any = None
        self._pop_scores_cache: pd.Series | None = None
        self._fresh_scores_cache: pd.Series | None = None
        self._top_pop_positions: np.ndarray | None = None
        self._popular_order: np.ndarray | None = None
        self._popular_scores_arr: np.ndarray | None = None
        self._trending_order: np.ndarray | None = None
        self._trending_scores_arr: np.ndarray | None = None
        self._cold_start_base_scores: np.ndarray | None = None
        self._register_default_strategies()
        if preload:
            self._get_content()
            self._get_collab()
            self._get_hybrid()
            self._get_precomputed_signals()

    def _get_movies(self) -> pd.DataFrame:
        """Load and trim processed movies catalog once with thread safety."""
        with self._load_lock:
            if self._movies_cache is None:
                if self._content_cache is not None:
                    movies = self._content_cache[0]
                else:
                    artifact_paths = default_content_artifact_paths()
                    if artifact_paths.processed_movies_path.exists():
                        movies = load_dataframe_parquet(artifact_paths.processed_movies_path)
                    else:
                        movies = pd.read_pickle(CONFIG.processed_data_dir / "processed_movies.pkl")

                    if self._feature_store is not None:
                        self._feature_store.hydrate_from_dataframe(movies)

                    keep_cols = [c for c in SERVING_MOVIE_COLUMNS if c in movies.columns]
                    trimmed = movies[keep_cols].copy()
                    del movies
                    gc.collect()
                    movies = trimmed

                self._movies_cache = movies
                mids = movies["movie_id"].astype(int).to_numpy()
                self._movie_ids_arr = mids
                self._titles_list = movies["title"].tolist()
                self._movie_id_to_row = {int(mid): idx for idx, mid in enumerate(mids)}
                if "genres" in movies.columns:
                    from utils.preprocessing import normalize_text
                    self._normalized_genres = [normalize_text(g) for g in movies["genres"].fillna("").tolist()]
                else:
                    self._normalized_genres = [""] * len(mids)
            return self._movies_cache

    def _get_content(self) -> tuple[pd.DataFrame, TfidfVectorizer | None, csr_matrix, NearestNeighbors]:
        with self._load_lock:
            if self._content_cache is None:
                movies = self._get_movies()
                artifact_paths = default_content_artifact_paths()
                model = load_model_artifact(artifact_paths.nearest_neighbors_path)
                if hasattr(model, "_fit_X"):
                    matrix = model._fit_X
                else:
                    matrix = load_sparse_matrix(artifact_paths.matrix_path)
                self._content_cache = (movies, None, matrix, model)
            return self._content_cache

    def _get_movie_row_map(self) -> dict[int, int]:
        if self._movie_id_to_row is None:
            self._get_movies()
        assert self._movie_id_to_row is not None
        return self._movie_id_to_row

    def _get_collab(self) -> CollaborativeModelBundle:
        with self._load_lock:
            if self._collab_cache is None:
                self._collab_cache = load_collaborative_bundle(for_inference=True)
            return self._collab_cache

    def _get_hybrid(self) -> Any:
        with self._load_lock:
            if self._hybrid_cache is None:
                from utils.hybrid import load_hybrid_model
                self._hybrid_cache = load_hybrid_model()
            return self._hybrid_cache

    def _get_precomputed_signals(self) -> tuple[pd.Series, pd.Series]:
        with self._load_lock:
            movies = self._get_movies()
            if self._pop_scores_cache is None or self._fresh_scores_cache is None:
                from utils.hybrid import freshness_scores, popularity_scores
                self._pop_scores_cache = popularity_scores(movies)
                self._fresh_scores_cache = freshness_scores(movies)
                self._top_pop_positions = np.argsort(self._pop_scores_cache.to_numpy())[::-1]

                # Precompute popular & trending & cold-start base arrays once
                pop_df = recommend_popular(movies, top_n=len(movies))
                id_to_row = self._get_movie_row_map()
                self._popular_order = np.array([id_to_row[int(mid)] for mid in pop_df["movie_id"].tolist()], dtype=np.int64)
                self._popular_scores_arr = np.zeros(len(movies), dtype=np.float64)
                self._popular_scores_arr[self._popular_order] = pop_df["popularity_score"].to_numpy(dtype=np.float64)
                self._cold_start_base_scores = self._popular_scores_arr

                trend_df = recommend_trending(movies, top_n=len(movies))
                self._trending_order = np.array([id_to_row[int(mid)] for mid in trend_df["movie_id"].tolist()], dtype=np.int64)
                self._trending_scores_arr = np.zeros(len(movies), dtype=np.float64)
                self._trending_scores_arr[self._trending_order] = trend_df["trending_score"].to_numpy(dtype=np.float64)
            return self._pop_scores_cache, self._fresh_scores_cache

    def _register_default_strategies(self) -> None:
        self.register_strategy("content", self._content_strategy)
        self.register_strategy("collaborative", self._collaborative_strategy)
        self.register_strategy("hybrid", self._hybrid_strategy)
        self.register_strategy("popular", self._popular_strategy)
        self.register_strategy("trending", self._trending_strategy)
        self.register_strategy("cold_start", self._cold_start_strategy)
        self.register_strategy("sparse_user", self._sparse_user_strategy)
        self.register_strategy("future", self._future_strategy)

    def register_strategy(self, name: str, strategy_fn: Callable[..., pd.DataFrame]) -> None:
        """Register custom recommendation strategy."""
        self.strategies[name.lower()] = strategy_fn

    def recommend(
        self,
        movie_name: str = "Inception",
        user_id: int | None = None,
        top_n: int = 10,
        strategy: str = "hybrid",
        movie_id: int | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Execute recommendation query with selected strategy."""
        if top_n <= 0:
            raise ValueError("top_n must be positive.")
        if user_id is not None and int(user_id) < 0:
            raise ValueError(f"user_id must be non-negative, got {user_id}")
        strat_key = strategy.lower().strip()
        if strat_key not in self.strategies:
            raise ValueError(f"Unknown recommendation strategy '{strategy}'. Supported: {list(self.strategies.keys())}")
        return self.strategies[strat_key](
            movie_name=movie_name,
            movie_id=movie_id,
            user_id=user_id,
            top_n=top_n,
            **kwargs,
        )

    def _content_strategy(
        self,
        movie_name: str,
        top_n: int,
        movie_id: int | None = None,
        exclude_movie_ids: set[int] | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        movies, _, matrix, model = self._get_content()
        return recommend_content(
            movie_name,
            movies,
            matrix,
            model,
            movie_id=movie_id,
            top_n=top_n,
            exclude_movie_ids=exclude_movie_ids,
        )

    def _collaborative_strategy(
        self,
        movie_name: str,
        top_n: int,
        movie_id: int | None = None,
        user_id: int | None = None,
        exclude_movie_ids: set[int] | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        movies = self._get_movies()
        movie_row_map = self._get_movie_row_map()
        bundle = self._get_collab()
        excluded = exclude_movie_ids or set()

        target_movie_id: int | None = None
        if movie_id is not None or (movie_name and movie_name.strip()):
            row_idx = resolve_movie_row_index(movies, movie_name=movie_name, movie_id=movie_id)
            target_movie_id = int(movies.iloc[row_idx]["movie_id"])

        item_sims = bundle.movie_similarity_scores(target_movie_id) if target_movie_id is not None else {}
        norm_item_sims = {mid: (score + 1.0) / 2.0 for mid, score in item_sims.items()}

        user_known = user_id is not None and bundle.has_user(int(user_id))
        norm_user_scores: dict[int, float] = {}
        if user_known and user_id is not None:
            raw_user_scores = bundle.predict_user_scores_for_movies(int(user_id))
            norm_user_scores = _min_max_normalize_dict(raw_user_scores)

        combined: dict[int, float] = {}
        if user_known and norm_item_sims:
            for m_id in set(norm_item_sims) | set(norm_user_scores):
                if m_id == target_movie_id or m_id in excluded:
                    continue
                combined[m_id] = 0.5 * norm_item_sims.get(m_id, 0.0) + 0.5 * norm_user_scores.get(m_id, 0.0)
        elif user_known:
            combined = {m_id: s for m_id, s in norm_user_scores.items() if m_id != target_movie_id and m_id not in excluded}
        else:
            combined = {m_id: s for m_id, s in norm_item_sims.items() if m_id != target_movie_id and m_id not in excluded}

        records: list[dict[str, object]] = []
        for m_id, score in sorted(combined.items(), key=lambda x: x[1], reverse=True):
            m_row = movie_row_map.get(int(m_id))
            if m_row is not None:
                records.append(
                    {
                        "title": movies.iloc[m_row]["title"],
                        "movie_id": int(m_id),
                        "collaborative_score": float(score),
                    }
                )
            if len(records) >= top_n:
                break
        return pd.DataFrame(records, columns=["title", "movie_id", "collaborative_score"])

    def _hybrid_strategy(
        self,
        movie_name: str,
        top_n: int,
        movie_id: int | None = None,
        user_id: int | None = None,
        exclude_movie_ids: set[int] | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        from utils.hybrid import recommend_hybrid
        movies, _, matrix, nearest_neighbors = self._get_content()
        collaborative_bundle = self._get_collab()
        hybrid_model = self._get_hybrid()
        pop_scores, fresh_scores = self._get_precomputed_signals()
        return recommend_hybrid(
            movie_name,
            movies,
            matrix,
            nearest_neighbors,
            collaborative_bundle,
            hybrid_model,
            movie_id=movie_id,
            user_id=user_id,
            top_n=top_n,
            pop_scores=pop_scores,
            fresh_scores=fresh_scores,
            exclude_movie_ids=exclude_movie_ids,
            movie_id_to_row=self._movie_id_to_row,
            movie_ids_arr=self._movie_ids_arr,
            titles_list=self._titles_list,
            top_pop_positions=self._top_pop_positions,
        )

    def _popular_strategy(
        self,
        top_n: int,
        exclude_movie_ids: set[int] | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        self._get_precomputed_signals()
        assert self._popular_order is not None and self._popular_scores_arr is not None
        assert self._titles_list is not None and self._movie_ids_arr is not None
        excluded = exclude_movie_ids or set()
        records: list[dict[str, object]] = []
        for idx in self._popular_order:
            mid = int(self._movie_ids_arr[idx])
            if mid in excluded:
                continue
            records.append(
                {
                    "title": self._titles_list[idx],
                    "movie_id": mid,
                    "popularity_score": float(self._popular_scores_arr[idx]),
                }
            )
            if len(records) >= top_n:
                break
        return pd.DataFrame(records, columns=["title", "movie_id", "popularity_score"])

    def _trending_strategy(
        self,
        top_n: int,
        exclude_movie_ids: set[int] | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        self._get_precomputed_signals()
        assert self._trending_order is not None and self._trending_scores_arr is not None
        assert self._titles_list is not None and self._movie_ids_arr is not None
        excluded = exclude_movie_ids or set()
        records: list[dict[str, object]] = []
        for idx in self._trending_order:
            mid = int(self._movie_ids_arr[idx])
            if mid in excluded:
                continue
            records.append(
                {
                    "title": self._titles_list[idx],
                    "movie_id": mid,
                    "trending_score": float(self._trending_scores_arr[idx]),
                }
            )
            if len(records) >= top_n:
                break
        return pd.DataFrame(records, columns=["title", "movie_id", "trending_score"])

    def _cold_start_strategy(
        self,
        top_n: int,
        preferred_genres: list[str] | None = None,
        exclude_movie_ids: set[int] | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        self._get_precomputed_signals()
        assert self._titles_list is not None and self._movie_ids_arr is not None
        assert self._cold_start_base_scores is not None and self._normalized_genres is not None
        return self.cold_start.recommend_for_new_user_fast(
            titles=self._titles_list,
            movie_ids=self._movie_ids_arr,
            base_scores=self._cold_start_base_scores,
            normalized_genres=self._normalized_genres,
            preferred_genres=preferred_genres,
            top_n=top_n,
            exclude_movie_ids=exclude_movie_ids,
        )

    def _sparse_user_strategy(
        self,
        top_n: int,
        liked_movie_ids: list[int] | None = None,
        preferred_genres: list[str] | None = None,
        exclude_movie_ids: set[int] | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        self._get_precomputed_signals()
        assert self._titles_list is not None and self._movie_ids_arr is not None
        assert self._cold_start_base_scores is not None and self._normalized_genres is not None
        row_map = self._get_movie_row_map()
        inferred_genres: list[str] = list(preferred_genres or [])
        if liked_movie_ids:
            for mid in liked_movie_ids:
                row_idx = row_map.get(int(mid))
                if row_idx is not None:
                    for token in self._normalized_genres[row_idx].split():
                        if token and token not in inferred_genres:
                            inferred_genres.append(token)
        excluded = set(exclude_movie_ids or set()) | set(liked_movie_ids or [])
        return self.cold_start.recommend_for_new_user_fast(
            titles=self._titles_list,
            movie_ids=self._movie_ids_arr,
            base_scores=self._cold_start_base_scores,
            normalized_genres=self._normalized_genres,
            preferred_genres=inferred_genres or None,
            top_n=top_n,
            exclude_movie_ids=excluded,
        )

    def _future_strategy(self, top_n: int, **kwargs: Any) -> pd.DataFrame:
        movies = self._get_movies()
        return recommend_trending(movies, top_n=top_n)


def recommend(
    movie_name: str = "Inception",
    user_id: int | None = None,
    top_n: int = 10,
    strategy: str = "hybrid",
    movie_id: int | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Repository-level unified recommendation API entry point."""
    engine = RecommendationEngine()
    return engine.recommend(
        movie_name=movie_name,
        user_id=user_id,
        top_n=top_n,
        strategy=strategy,
        movie_id=movie_id,
        **kwargs,
    )


def recommend_similar_movies(movie_name: str, top_n: int = 10, movie_id: int | None = None) -> pd.DataFrame:
    """Content-based recommendation convenience wrapper."""
    return recommend(movie_name=movie_name, movie_id=movie_id, top_n=top_n, strategy="content")


def recommend_for_user(user_id: int, top_n: int = 10) -> pd.DataFrame:
    """User-personalized recommendation wrapper using collaborative factor predictions."""
    if top_n <= 0:
        raise ValueError("top_n must be positive.")
    if int(user_id) < 0:
        raise ValueError(f"user_id must be non-negative, got {user_id}")

    bundle = load_collaborative_bundle()
    if not bundle.has_user(int(user_id)):
        LOGGER.info(f"Cold-start fallback in recommend_for_user: user_id={user_id} not in collaborative bundle.")
        return recommend(top_n=top_n, strategy="popular")

    movies, _, _, _ = load_content_artifacts()
    movie_row_map = {int(mid): idx for idx, mid in enumerate(movies["movie_id"].astype(int).tolist())}
    user_scores = bundle.predict_user_scores_for_movies(int(user_id))

    records: list[dict[str, object]] = []
    for m_id, score in sorted(user_scores.items(), key=lambda x: x[1], reverse=True):
        m_row = movie_row_map.get(int(m_id))
        if m_row is not None:
            records.append(
                {
                    "title": movies.iloc[m_row]["title"],
                    "movie_id": int(m_id),
                    "score": float(score),
                }
            )
        if len(records) >= top_n:
            break
    return pd.DataFrame(records, columns=["title", "movie_id", "score"])
