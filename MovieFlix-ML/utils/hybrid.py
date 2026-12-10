"""Weighted hybrid recommendation utilities for MovieFlix."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

from utils.collaborative import CollaborativeModelBundle, load_collaborative_bundle
from utils.config import CONFIG
from utils.recommendation import load_content_artifacts, resolve_movie_row_index
from utils.storage import save_model_artifact


@dataclass
class HybridModel:
    """Serializable weighted hybrid ranker configuration."""

    content_weight: float = 0.50
    collaborative_weight: float = 0.25
    popularity_weight: float = 0.15
    freshness_weight: float = 0.10

    def normalized_weights(self) -> dict[str, float]:
        """Return weights normalized to sum to one."""
        weights = {
            "content": self.content_weight,
            "collaborative": self.collaborative_weight,
            "popularity": self.popularity_weight,
            "freshness": self.freshness_weight,
        }
        total = sum(max(value, 0.0) for value in weights.values()) or 1.0
        return {key: max(value, 0.0) / total for key, value in weights.items()}


def popularity_scores(movies: pd.DataFrame) -> pd.Series:
    """Compute normalized popularity from votes, ratings, counts, and TMDB popularity."""
    if movies.empty:
        return pd.Series(dtype="float32", index=movies.index)

    vote_average = pd.to_numeric(movies.get("vote_average", pd.Series(0, index=movies.index)), errors="coerce").fillna(0.0) / 10.0
    vote_count = np.log1p(pd.to_numeric(movies.get("vote_count", pd.Series(0, index=movies.index)), errors="coerce").fillna(0.0).clip(lower=0.0))
    rating_count = np.log1p(pd.to_numeric(movies.get("rating_count", pd.Series(0, index=movies.index)), errors="coerce").fillna(0.0).clip(lower=0.0))
    tmdb_popularity = np.log1p(pd.to_numeric(movies.get("popularity", pd.Series(0, index=movies.index)), errors="coerce").fillna(0.0).clip(lower=0.0))

    vote_w = max(CONFIG.popular_vote_weight, 0.0)
    rc_w = max(CONFIG.popular_rating_count_weight, 0.0)
    total_w = (vote_w + rc_w) or 1.0
    vote_scale = vote_w / total_w
    rc_scale = rc_w / total_w

    raw = (vote_scale * (vote_average + vote_count)) + (rc_scale * (rating_count + tmdb_popularity))
    denominator = float(raw.max() - raw.min())
    if denominator <= 0.0:
        return pd.Series(np.zeros(len(movies), dtype=np.float32), index=movies.index)
    return ((raw - raw.min()) / denominator).clip(0.0, 1.0).astype("float32")


def freshness_scores(movies: pd.DataFrame) -> pd.Series:
    """Compute normalized release-year freshness scores, ignoring missing/invalid years and clamping future years."""
    if movies.empty:
        return pd.Series(dtype="float32", index=movies.index)

    current_year = datetime.now(timezone.utc).year
    years = pd.to_numeric(movies.get("release_year", pd.Series(0, index=movies.index)), errors="coerce")
    valid_mask = years.notna() & (years > 0)
    if not valid_mask.any():
        return pd.Series(np.zeros(len(movies), dtype=np.float32), index=movies.index)

    clamped = years.where(valid_mask, np.nan).clip(upper=current_year)
    min_year = float(clamped.min())
    max_year = float(clamped.max())
    denominator = max_year - min_year
    if denominator <= 0.0:
        return valid_mask.astype("float32")
    normalized = ((clamped - min_year) / denominator).fillna(0.0).clip(0.0, 1.0)
    return normalized.astype("float32")


def train_hybrid_model(
    *,
    content_weight: float | None = None,
    collaborative_weight: float | None = None,
    popularity_weight: float | None = None,
    freshness_weight: float | None = None,
) -> HybridModel:
    """Create a weighted hybrid model configuration using config file defaults if unsupplied."""
    c_w = content_weight if content_weight is not None else CONFIG.content_weight
    col_w = collaborative_weight if collaborative_weight is not None else CONFIG.collaborative_weight
    pop_w = popularity_weight if popularity_weight is not None else CONFIG.popularity_weight
    f_w = freshness_weight if freshness_weight is not None else CONFIG.freshness_weight
    return HybridModel(c_w, col_w, pop_w, f_w)


def _min_max_normalize(values: dict[int, float]) -> dict[int, float]:
    """Normalize a dictionary of scores into [0.0, 1.0]."""
    if not values:
        return {}
    arr = np.fromiter(values.values(), dtype=np.float64)
    min_v = float(arr.min())
    max_v = float(arr.max())
    denom = max_v - min_v
    if denom <= 0.0:
        return {k: 1.0 if v > 0 else 0.0 for k, v in values.items()}
    return {k: float((v - min_v) / denom) for k, v in values.items()}


def recommend_hybrid(
    movie_name: str,
    movies: pd.DataFrame,
    matrix: csr_matrix,
    nearest_neighbors: NearestNeighbors,
    collaborative_bundle: CollaborativeModelBundle,
    hybrid_model: HybridModel,
    *,
    movie_id: int | None = None,
    user_id: int | None = None,
    top_n: int = 10,
    candidate_multiplier: int | None = None,
    pop_scores: pd.Series | None = None,
    fresh_scores: pd.Series | None = None,
    exclude_movie_ids: set[int] | None = None,
    movie_id_to_row: dict[int, int] | None = None,
    movie_ids_arr: np.ndarray | None = None,
    titles_list: list[str] | None = None,
    top_pop_positions: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return weighted hybrid recommendations combining content, collaborative, popularity, and freshness."""
    if top_n <= 0:
        raise ValueError("top_n must be positive.")

    multiplier = candidate_multiplier or CONFIG.eval_candidate_multiplier
    row_index = resolve_movie_row_index(movies, movie_name=movie_name, movie_id=movie_id)
    excluded = exclude_movie_ids or set()
    candidate_count = min(max(top_n * multiplier + len(excluded), top_n + 1), len(movies))

    pop_arr = pop_scores.to_numpy() if pop_scores is not None else popularity_scores(movies).to_numpy()
    fresh_arr = fresh_scores.to_numpy() if fresh_scores is not None else freshness_scores(movies).to_numpy()
    weights = hybrid_model.normalized_weights()

    mids_arr = movie_ids_arr if movie_ids_arr is not None else movies["movie_id"].astype(int).to_numpy()
    titles = titles_list if titles_list is not None else movies["title"].tolist()
    id_to_row = movie_id_to_row if movie_id_to_row is not None else {int(mid): idx for idx, mid in enumerate(mids_arr)}

    # 1. Content nearest-neighbor candidates
    distances, indices = nearest_neighbors.kneighbors(matrix[row_index], n_neighbors=candidate_count)
    content_map: dict[int, float] = {
        int(index): float(np.clip(1.0 - distance, 0.0, 1.0))
        for distance, index in zip(distances[0], indices[0], strict=False)
    }

    # 2. Collaborative item-to-item candidates (vectorized via NumPy argpartition)
    query_movie_id = int(mids_arr[row_index])
    collab_vec = collaborative_bundle.movie_similarity_vector(query_movie_id)
    collab_movie_map = collaborative_bundle._get_movie_index_map()

    candidate_indices: set[int] = set(content_map.keys())
    if collab_vec is not None and len(collab_vec) > 0:
        k_collab = min(candidate_count, len(collab_vec))
        top_c_idx = np.argpartition(collab_vec, -k_collab)[-k_collab:]
        for c_idx in top_c_idx:
            mid = collaborative_bundle.movie_ids[int(c_idx)]
            pos = id_to_row.get(int(mid))
            if pos is not None:
                candidate_indices.add(pos)

    # 3. User-personalized collaborative candidates (when user_id is known)
    user_known = user_id is not None and collaborative_bundle.has_user(int(user_id))
    user_vec_scores: np.ndarray | None = None
    user_score_min = 0.0
    user_score_denom = 1.0
    if user_known and user_id is not None:
        u_idx = collaborative_bundle._get_user_index_map()[int(user_id)]
        u_vec = collaborative_bundle.user_factors[u_idx]
        user_means = getattr(collaborative_bundle, "user_means", None)
        baseline = float(user_means.get(int(user_id), collaborative_bundle.global_mean)) if user_means else 0.0
        user_vec_scores = baseline + np.dot(collaborative_bundle.movie_factors, u_vec)
        user_score_min = float(user_vec_scores.min())
        user_score_denom = float(user_vec_scores.max() - user_score_min) or 1.0

        k_user = min(candidate_count, len(user_vec_scores))
        top_u_idx = np.argpartition(user_vec_scores, -k_user)[-k_user:]
        for u_m_idx in top_u_idx:
            mid = collaborative_bundle.movie_ids[int(u_m_idx)]
            pos = id_to_row.get(int(mid))
            if pos is not None:
                candidate_indices.add(pos)

    # 4. Popularity candidates (use pre-sorted positions when available)
    if top_pop_positions is not None:
        for pos in top_pop_positions[:candidate_count]:
            candidate_indices.add(int(pos))
    else:
        for pos in np.argpartition(pop_arr, -candidate_count)[-candidate_count:]:
            candidate_indices.add(int(pos))

    candidate_indices.discard(row_index)
    if excluded:
        candidate_indices = {idx for idx in candidate_indices if int(mids_arr[idx]) not in excluded}
    if not candidate_indices:
        return pd.DataFrame(
            columns=["title", "movie_id", "hybrid_score", "content_score", "collaborative_score", "popularity_score", "freshness_score"]
        )

    # Compute exact content cosine similarity for non-content-neighbor candidates
    query_vec = matrix[row_index]
    missing_content_pos = [pos for pos in candidate_indices if pos not in content_map]
    if missing_content_pos:
        sims = (matrix[missing_content_pos] @ query_vec.T).toarray().ravel()
        for pos, sim in zip(missing_content_pos, sims, strict=False):
            content_map[pos] = float(np.clip(sim, 0.0, 1.0))

    records: list[dict[str, object]] = []
    w_c = weights["content"]
    w_col = weights["collaborative"]
    w_pop = weights["popularity"]
    w_fresh = weights["freshness"]

    for index in candidate_indices:
        m_id = int(mids_arr[index])
        content_score = content_map.get(index, 0.0)
        c_idx = collab_movie_map.get(m_id)
        item_collab = float(np.clip((float(collab_vec[c_idx]) + 1.0) / 2.0, 0.0, 1.0)) if (collab_vec is not None and c_idx is not None) else 0.0
        if user_known and user_vec_scores is not None and c_idx is not None:
            user_collab = float((float(user_vec_scores[c_idx]) - user_score_min) / user_score_denom)
            collaborative_score = 0.5 * item_collab + 0.5 * user_collab
        else:
            collaborative_score = item_collab

        pop_score = float(pop_arr[index])
        fresh_score = float(fresh_arr[index])
        score = w_c * content_score + w_col * collaborative_score + w_pop * pop_score + w_fresh * fresh_score
        records.append(
            {
                "title": titles[index],
                "movie_id": m_id,
                "hybrid_score": float(score),
                "content_score": float(content_score),
                "collaborative_score": float(collaborative_score),
                "popularity_score": pop_score,
                "freshness_score": fresh_score,
            }
        )
    return pd.DataFrame(records).sort_values("hybrid_score", ascending=False).head(top_n).reset_index(drop=True)


def save_hybrid_model(model: HybridModel, path: Path | None = None) -> Path:
    """Persist the hybrid model configuration."""
    return save_model_artifact(model, path or CONFIG.models_dir / "hybrid" / "hybrid_model.pkl")


def load_hybrid_model(path: Path | None = None) -> HybridModel:
    """Load persisted hybrid model configuration."""
    return joblib.load(path or CONFIG.models_dir / "hybrid" / "hybrid_model.pkl")


def recommend_from_saved_hybrid(movie_name: str, *, top_n: int = 10) -> pd.DataFrame:
    """Load saved artifacts and return hybrid recommendations."""
    movies, _, matrix, nearest_neighbors = load_content_artifacts()
    collaborative_bundle = load_collaborative_bundle()
    hybrid_model = load_hybrid_model()
    return recommend_hybrid(movie_name, movies, matrix, nearest_neighbors, collaborative_bundle, hybrid_model, top_n=top_n)
