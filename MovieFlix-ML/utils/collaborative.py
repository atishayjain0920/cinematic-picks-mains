"""Collaborative filtering utilities based on MovieLens ratings and SVD."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.decomposition import TruncatedSVD

from utils.config import CONFIG
from utils.preprocessing import resolve_dataset_path
from utils.storage import save_model_artifact
from utils.validation import validate_ratings_dataframe


@dataclass(frozen=True)
class CollaborativeArtifacts:
    """Filesystem locations for collaborative filtering artifacts."""

    svd_model_path: Path
    movie_factors_path: Path
    user_factors_path: Path
    mappings_path: Path


@dataclass
class CollaborativeModelBundle:
    """Serializable collaborative filtering bundle for training and inference."""

    svd_model: TruncatedSVD | None
    user_factors: np.ndarray
    movie_factors: np.ndarray
    user_ids: list[int]
    movielens_ids: list[int]
    movie_ids: list[int]
    global_mean: float
    user_means: dict[int, float] | None = None
    _user_index: dict[int, int] | None = field(default=None, init=False, repr=False, compare=False)
    _movie_index: dict[int, int] | None = field(default=None, init=False, repr=False, compare=False)
    _compact_user_ids: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _compact_user_rows: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _compact_user_means: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _movie_norms: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    def compact_for_inference(self) -> None:
        """Convert large Python user dicts/lists into compact sorted NumPy arrays and drop training SVD."""
        if getattr(self, "_compact_user_ids", None) is None and self.user_ids:
            uid_arr = np.asarray(self.user_ids, dtype=np.int64)
            order = np.argsort(uid_arr, kind="mergesort")
            self._compact_user_ids = uid_arr[order]
            self._compact_user_rows = order.astype(np.int32)
            if self.user_means:
                means_arr = np.array(
                    [float(self.user_means.get(int(uid), self.global_mean)) for uid in uid_arr],
                    dtype=np.float32,
                )
                self._compact_user_means = means_arr[order]
            else:
                self._compact_user_means = None
            self.user_ids = []
            self.user_means = None
            self._user_index = None
        self.svd_model = None
        gc.collect()

    def _lookup_user_row(self, user_id: int) -> int | None:
        """Return user factor row index using compact binary search when enabled, else O(1) dict."""
        compact_ids = getattr(self, "_compact_user_ids", None)
        compact_rows = getattr(self, "_compact_user_rows", None)
        if compact_ids is not None and compact_rows is not None:
            uid = int(user_id)
            pos = int(np.searchsorted(compact_ids, uid))
            if pos < len(compact_ids) and int(compact_ids[pos]) == uid:
                return int(compact_rows[pos])
            return None
        return self._get_user_index_map().get(int(user_id))

    def _lookup_user_mean(self, user_id: int) -> float | None:
        """Return user baseline mean if user_means were stored during training."""
        compact_ids = getattr(self, "_compact_user_ids", None)
        compact_means = getattr(self, "_compact_user_means", None)
        if compact_ids is not None:
            if compact_means is None:
                return None
            uid = int(user_id)
            pos = int(np.searchsorted(compact_ids, uid))
            if pos < len(compact_ids) and int(compact_ids[pos]) == uid:
                return float(compact_means[pos])
            return float(self.global_mean)
        user_means = getattr(self, "user_means", None)
        if not user_means:
            return None
        return float(user_means.get(int(user_id), self.global_mean))

    def _get_user_index_map(self) -> dict[int, int]:
        """Return lazy O(1) user_id -> row index mapping (pickle-safe)."""
        index_map = getattr(self, "_user_index", None)
        if index_map is None:
            index_map = {int(uid): idx for idx, uid in enumerate(self.user_ids)}
            self._user_index = index_map
        return index_map

    def _get_movie_index_map(self) -> dict[int, int]:
        """Return lazy O(1) movie_id -> col index mapping (pickle-safe)."""
        index_map = getattr(self, "_movie_index", None)
        if index_map is None:
            index_map = {int(mid): idx for idx, mid in enumerate(self.movie_ids)}
            self._movie_index = index_map
        return index_map

    def has_user(self, user_id: int) -> bool:
        """Return True if user_id exists in the collaborative model."""
        return self._lookup_user_row(int(user_id)) is not None

    def has_movie(self, movie_id: int) -> bool:
        """Return True if movie_id exists in the collaborative model."""
        return int(movie_id) in self._get_movie_index_map()

    def _get_movie_norms(self) -> np.ndarray:
        """Return cached 1D L2 norms for movie_factors (avoids duplicating full factor matrix)."""
        norms = getattr(self, "_movie_norms", None)
        if norms is None:
            norms = np.linalg.norm(self.movie_factors, axis=1).astype(np.float32)
            norms[norms == 0] = 1.0
            self._movie_norms = norms
        return norms

    def movie_similarity_vector(self, movie_id: int) -> np.ndarray | None:
        """Return dense float32 cosine similarity vector across all bundle.movie_ids."""
        index = self._get_movie_index_map().get(int(movie_id))
        if index is None:
            return None
        norms = self._get_movie_norms()
        query_vec = (self.movie_factors[index] / norms[index]).astype(np.float32)
        return ((self.movie_factors @ query_vec) / norms).astype(np.float32)

    def movie_similarity_scores(self, movie_id: int) -> dict[int, float]:
        """Return cosine similarity scores from one movie to all known movies."""
        scores = self.movie_similarity_vector(movie_id)
        if scores is None:
            return {}
        return {mid: float(score) for mid, score in zip(self.movie_ids, scores, strict=False)}

    def predict_user_movie_score(self, user_id: int, movie_id: int) -> float:
        """Predict user-item rating affinity score in [0.5, 5.0]."""
        u_idx = self._lookup_user_row(int(user_id))
        m_idx = self._get_movie_index_map().get(int(movie_id))
        if u_idx is None or m_idx is None:
            return float(self.global_mean)
        u_vec = self.user_factors[u_idx]
        m_vec = self.movie_factors[m_idx]
        mean_val = self._lookup_user_mean(int(user_id))
        baseline = mean_val if mean_val is not None else 0.0
        score = baseline + float(np.dot(u_vec, m_vec))
        return float(np.clip(score, 0.5, 5.0))

    def predict_user_scores_for_movies(
        self,
        user_id: int,
        movie_ids: Sequence[int] | None = None,
    ) -> dict[int, float]:
        """Predict user affinity scores across all or selected known movies."""
        u_idx = self._lookup_user_row(int(user_id))
        if u_idx is None:
            return {}
        u_vec = self.user_factors[u_idx]
        mean_val = self._lookup_user_mean(int(user_id))
        baseline = mean_val if mean_val is not None else 0.0

        if movie_ids is None:
            raw_scores = baseline + np.dot(self.movie_factors, u_vec)
            return {mid: float(score) for mid, score in zip(self.movie_ids, raw_scores, strict=False)}

        movie_map = self._get_movie_index_map()
        results: dict[int, float] = {}
        for mid in movie_ids:
            m_idx = movie_map.get(int(mid))
            if m_idx is not None:
                results[int(mid)] = float(baseline + np.dot(self.movie_factors[m_idx], u_vec))
        return results

    def predict_batch(
        self,
        user_ids: np.ndarray | Sequence[int],
        movie_ids: np.ndarray | Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized rating prediction for (user_id, movie_id) pairs.

        Returns (predictions_clipped, known_mask) where unknown pairs fall back to global_mean.
        """
        movie_map = self._get_movie_index_map()

        u_arr = np.asarray(user_ids, dtype=np.int64)
        m_arr = np.asarray(movie_ids, dtype=np.int64)
        n = len(u_arr)
        preds = np.full(n, float(self.global_mean), dtype=np.float32)

        u_idx = np.array(
            [row if (row := self._lookup_user_row(int(u))) is not None else -1 for u in u_arr],
            dtype=np.int64,
        )
        m_idx = np.array([movie_map.get(int(m), -1) for m in m_arr], dtype=np.int64)
        known_mask = (u_idx >= 0) & (m_idx >= 0)

        if np.any(known_mask):
            ku = u_idx[known_mask]
            km = m_idx[known_mask]
            dots = np.einsum("ij,ij->i", self.user_factors[ku], self.movie_factors[km])
            has_means = getattr(self, "_compact_user_means", None) is not None or bool(getattr(self, "user_means", None))
            if has_means:
                baselines = np.array(
                    [
                        mean if (mean := self._lookup_user_mean(int(u))) is not None else self.global_mean
                        for u in u_arr[known_mask]
                    ],
                    dtype=np.float32,
                )
            else:
                baselines = np.zeros(len(ku), dtype=np.float32)
            preds[known_mask] = np.clip(baselines + dots, 0.5, 5.0)

        return preds, known_mask


def default_collaborative_artifact_paths() -> CollaborativeArtifacts:
    """Return the default artifact paths for collaborative model outputs."""
    return CollaborativeArtifacts(
        svd_model_path=CONFIG.models_dir / "collaborative" / "svd_model.pkl",
        movie_factors_path=CONFIG.models_dir / "collaborative" / "movie_factors.npy",
        user_factors_path=CONFIG.models_dir / "collaborative" / "user_factors.npy",
        mappings_path=CONFIG.models_dir / "collaborative" / "collaborative_bundle.pkl",
    )


def load_ratings_with_movie_ids(
    *,
    chunksize: int | None = None,
    max_interactions: int | None = None,
    include_timestamp: bool = False,
) -> pd.DataFrame:
    """Stream MovieLens ratings and attach TMDB movie identifiers through links.csv."""
    chunk_sz = chunksize or CONFIG.ratings_chunk_size
    max_inter = max_interactions or CONFIG.max_ratings_interactions

    links = pd.read_csv(resolve_dataset_path("links.csv"), usecols=["movieId", "tmdbId"])
    links = links.dropna(subset=["movieId", "tmdbId"]).copy()
    links["movieId"] = links["movieId"].astype("int32")
    links["tmdbId"] = links["tmdbId"].astype("int32")
    movie_map = dict(zip(links["movieId"], links["tmdbId"], strict=False))

    usecols = ["userId", "movieId", "rating"] + (["timestamp"] if include_timestamp else [])
    out_cols = ["userid", "movielens_id", "movie_id", "rating"] + (["timestamp"] if include_timestamp else [])

    chunks: list[pd.DataFrame] = []
    loaded = 0
    for chunk in pd.read_csv(resolve_dataset_path("ratings.csv"), usecols=usecols, chunksize=chunk_sz):
        chunk = chunk[chunk["movieId"].isin(movie_map)].copy()
        chunk["movie_id"] = chunk["movieId"].map(movie_map)
        chunk = chunk.rename(columns={"userId": "userid", "movieId": "movielens_id"})
        chunk = chunk.dropna(subset=["userid", "movielens_id", "movie_id", "rating"])
        chunk["userid"] = chunk["userid"].astype("int32")
        chunk["movielens_id"] = chunk["movielens_id"].astype("int32")
        chunk["movie_id"] = chunk["movie_id"].astype("int32")
        chunk["rating"] = chunk["rating"].astype("float32")
        if include_timestamp and "timestamp" in chunk.columns:
            chunk["timestamp"] = pd.to_numeric(chunk["timestamp"], errors="coerce").fillna(0).astype("int64")
        if max_inter is not None:
            remaining = max_inter - loaded
            if remaining <= 0:
                break
            chunk = chunk.head(remaining)
        loaded += len(chunk)
        chunks.append(chunk[out_cols])
    if not chunks:
        raise ValueError("No ratings could be mapped to TMDB movie IDs.")

    ratings_df = pd.concat(chunks, ignore_index=True)
    validate_ratings_dataframe(ratings_df)
    return ratings_df


def build_user_item_matrix(ratings: pd.DataFrame) -> tuple[csr_matrix, list[int], list[int], list[int], float]:
    """Build a sparse float32 user-item ratings matrix with stable ID mappings."""
    user_ids = sorted(ratings["userid"].unique().astype(int).tolist())
    movielens_ids = sorted(ratings["movielens_id"].unique().astype(int).tolist())
    movie_lookup = ratings.drop_duplicates("movielens_id").set_index("movielens_id")["movie_id"].to_dict()
    movie_ids = [int(movie_lookup[movie_id]) for movie_id in movielens_ids]
    
    user_index = {user_id: index for index, user_id in enumerate(user_ids)}
    movie_index = {movie_id: index for index, movie_id in enumerate(movielens_ids)}
    
    rows = ratings["userid"].map(user_index).to_numpy()
    cols = ratings["movielens_id"].map(movie_index).to_numpy()
    values = ratings["rating"].astype("float32").to_numpy()
    
    matrix = coo_matrix((values, (rows, cols)), shape=(len(user_ids), len(movielens_ids)), dtype=np.float32).tocsr()
    return matrix, user_ids, movielens_ids, movie_ids, float(values.mean())


def train_collaborative_model(
    ratings: pd.DataFrame | None = None,
    *,
    n_components: int | None = None,
    center_by_user: bool = True,
) -> CollaborativeModelBundle:
    """Train a sparse matrix-factorization model with TruncatedSVD (mean-centered by default)."""
    n_comp = n_components or CONFIG.svd_n_components
    rating_frame = ratings if ratings is not None else load_ratings_with_movie_ids()
    matrix, user_ids, movielens_ids, movie_ids, global_mean = build_user_item_matrix(rating_frame)

    if center_by_user:
        # Mean-center only observed entries so unrated entries (0) represent user's average rather than 0-star ratings.
        user_means_series = rating_frame.groupby("userid")["rating"].mean()
        user_means_map: dict[int, float] = {int(uid): float(val) for uid, val in user_means_series.items()}
        user_means: dict[int, float] | None = user_means_map
        svd_matrix = matrix.copy()
        row_means = np.array([user_means_map.get(uid, global_mean) for uid in user_ids], dtype=np.float32)
        row_nnz = np.diff(svd_matrix.indptr)
        svd_matrix.data = (svd_matrix.data - np.repeat(row_means, row_nnz)).astype(np.float32)
    else:
        user_means = None
        svd_matrix = matrix

    components = max(2, min(n_comp, min(svd_matrix.shape) - 1))

    svd = TruncatedSVD(n_components=components, random_state=CONFIG.random_state)
    user_factors = svd.fit_transform(svd_matrix).astype("float32")
    movie_factors = svd.components_.T.astype("float32")

    return CollaborativeModelBundle(
        svd_model=svd,
        user_factors=user_factors,
        movie_factors=movie_factors,
        user_ids=user_ids,
        movielens_ids=movielens_ids,
        movie_ids=movie_ids,
        global_mean=global_mean,
        user_means=user_means,
    )


def save_collaborative_artifacts(bundle: CollaborativeModelBundle, paths: CollaborativeArtifacts | None = None) -> CollaborativeArtifacts:
    """Persist SVD, factor arrays, and collaborative bundle."""
    output_paths = paths or default_collaborative_artifact_paths()
    output_paths.svd_model_path.parent.mkdir(parents=True, exist_ok=True)
    save_model_artifact(bundle.svd_model, output_paths.svd_model_path)
    np.save(output_paths.movie_factors_path, bundle.movie_factors)
    np.save(output_paths.user_factors_path, bundle.user_factors)
    save_model_artifact(bundle, output_paths.mappings_path)
    return output_paths


def load_collaborative_bundle(
    path: Path | None = None,
    *,
    mmap_factors: bool = False,
    for_inference: bool = False,
) -> CollaborativeModelBundle:
    """Load saved collaborative model bundle, optionally memory-mapping factor arrays."""
    bundle_path = path or default_collaborative_artifact_paths().mappings_path
    bundle: CollaborativeModelBundle = joblib.load(bundle_path)
    if mmap_factors or for_inference:
        uf_path = bundle_path.parent / "user_factors.npy"
        mf_path = bundle_path.parent / "movie_factors.npy"
        if uf_path.exists():
            uf_mmap = np.load(uf_path, mmap_mode="r")
            if uf_mmap.shape == bundle.user_factors.shape:
                bundle.user_factors = uf_mmap
        if mf_path.exists():
            mf_mmap = np.load(mf_path, mmap_mode="r")
            if mf_mmap.shape == bundle.movie_factors.shape:
                bundle.movie_factors = mf_mmap
    if for_inference:
        bundle.compact_for_inference()
    else:
        gc.collect()
    return bundle
