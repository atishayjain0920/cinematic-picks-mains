"""Cold-Start recommendation module for new users and new unrated movies."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from utils.config import CONFIG
from utils.preprocessing import join_tokens, normalize_text

GENRE_ALIASES: dict[str, str] = {
    "sci fi": "science fiction",
    "scifi": "science fiction",
}


class ColdStartEngine:
    """Multi-tiered cold-start recommender strategy."""

    def recommend_for_new_user(
        self,
        movies: pd.DataFrame,
        preferred_genres: list[str] | None = None,
        top_n: int = 10,
        *,
        exclude_movie_ids: set[int] | None = None,
        diversity_penalty: float = 0.15,
    ) -> pd.DataFrame:
        """Generate diverse cold-start recommendations for a user with no interaction history."""
        if top_n <= 0:
            raise ValueError("top_n must be positive.")
        if movies.empty:
            return pd.DataFrame(columns=["title", "movie_id", "cold_start_score"])

        frame = movies.copy()
        if exclude_movie_ids:
            frame = frame[~frame["movie_id"].astype(int).isin(exclude_movie_ids)]
            if frame.empty:
                return pd.DataFrame(columns=["title", "movie_id", "cold_start_score"])

        # Calculate Bayesian score from votes and rating, weighted by configured popularity weights
        mean_rating = float(frame["vote_average"].mean()) if "vote_average" in frame else 5.0
        votes = pd.to_numeric(frame.get("vote_count", pd.Series(0, index=frame.index)), errors="coerce").fillna(0.0)
        ratings = pd.to_numeric(frame.get("vote_average", pd.Series(0, index=frame.index)), errors="coerce").fillna(0.0)
        rating_counts = pd.to_numeric(
            frame.get("rating_count", pd.Series(0, index=frame.index)), errors="coerce"
        ).fillna(0.0)

        prior_votes = 100.0
        bayesian_score = ((votes * ratings) + (prior_votes * mean_rating)) / (votes + prior_votes)

        vote_w = max(CONFIG.popular_vote_weight, 0.0)
        rc_w = max(CONFIG.popular_rating_count_weight, 0.0)
        total_w = (vote_w + rc_w) or 1.0
        if rc_w > 0 and rating_counts.max() > 0:
            rc_norm = np.log1p(rating_counts) / float(np.log1p(rating_counts.max()))
            base_score = (vote_w / total_w) * (bayesian_score / 10.0) + (rc_w / total_w) * rc_norm
            frame["bayesian_score"] = base_score * 10.0
        else:
            frame["bayesian_score"] = bayesian_score

        if preferred_genres:
            patterns: list[re.Pattern[str]] = []
            for raw_genre in preferred_genres:
                norm_g = normalize_text(raw_genre)
                if not norm_g:
                    continue
                canonical = GENRE_ALIASES.get(norm_g, norm_g)
                patterns.append(re.compile(rf"(?<!\w){re.escape(canonical)}(?!\w)"))

            if patterns and "genres" in frame.columns:
                genres_series = frame["genres"].fillna("").map(normalize_text)

                def match_genre(genre_text: str) -> float:
                    overlap = sum(1 for pat in patterns if pat.search(genre_text))
                    # Reward both total matched genres and coverage ratio of requested genres
                    return float(overlap * 2.0 + (overlap / len(patterns)))

                genre_boost = genres_series.map(match_genre)
                frame["cold_start_score"] = frame["bayesian_score"] + genre_boost
            else:
                frame["cold_start_score"] = frame["bayesian_score"]
        else:
            frame["cold_start_score"] = frame["bayesian_score"]

        # Diversity-aware greedy selection over top pool to avoid repetitive identical-genre slates
        pool_size = min(len(frame), max(top_n * 5, 50))
        pool = frame.sort_values("cold_start_score", ascending=False).head(pool_size)
        if diversity_penalty <= 0.0 or "genres" not in pool.columns or len(pool) <= top_n:
            results = pool.head(top_n)
            return results[["title", "movie_id", "cold_start_score"]].reset_index(drop=True)

        return self._select_diverse_from_pool(
            titles=pool["title"].tolist(),
            movie_ids=pool["movie_id"].astype(int).tolist(),
            scores=pool["cold_start_score"].astype(float).tolist(),
            genres=[str(g or "") for g in pool["genres"].tolist()],
            top_n=top_n,
            diversity_penalty=diversity_penalty,
        )

    def recommend_for_new_user_fast(
        self,
        *,
        titles: list[str],
        movie_ids: np.ndarray,
        base_scores: np.ndarray,
        normalized_genres: list[str],
        preferred_genres: list[str] | None = None,
        top_n: int = 10,
        exclude_movie_ids: set[int] | None = None,
        diversity_penalty: float = 0.15,
    ) -> pd.DataFrame:
        """Zero-copy fast path for ColdStartEngine using precomputed catalog arrays."""
        if top_n <= 0:
            raise ValueError("top_n must be positive.")
        n = len(movie_ids)
        if n == 0:
            return pd.DataFrame(columns=["title", "movie_id", "cold_start_score"])

        scores = base_scores.copy()
        if preferred_genres:
            patterns: list[re.Pattern[str]] = []
            for raw_genre in preferred_genres:
                norm_g = normalize_text(raw_genre)
                if not norm_g:
                    continue
                canonical = GENRE_ALIASES.get(norm_g, norm_g)
                patterns.append(re.compile(rf"(?<!\w){re.escape(canonical)}(?!\w)"))

            if patterns:
                n_pat = len(patterns)
                boosts = np.zeros(n, dtype=np.float64)
                for pat in patterns:
                    pat_search = pat.search
                    boosts += np.fromiter((1.0 if pat_search(g) else 0.0 for g in normalized_genres), dtype=np.float64, count=n)
                scores += boosts * (2.0 + 1.0 / n_pat)

        if exclude_movie_ids:
            excl = exclude_movie_ids
            mask = np.fromiter((int(mid) in excl for mid in movie_ids), dtype=bool, count=n)
            scores[mask] = -1e9

        pool_size = min(n, max(top_n * 5, 50))
        if pool_size < n:
            top_part = np.argpartition(scores, -pool_size)[-pool_size:]
            top_idx = top_part[np.argsort(scores[top_part])[::-1]]
        else:
            top_idx = np.argsort(scores)[::-1]

        if exclude_movie_ids:
            top_idx = top_idx[scores[top_idx] > -1e8]
        if len(top_idx) == 0:
            return pd.DataFrame(columns=["title", "movie_id", "cold_start_score"])

        if diversity_penalty <= 0.0 or len(top_idx) <= top_n:
            chosen = top_idx[:top_n]
            return pd.DataFrame(
                {
                    "title": [titles[int(i)] for i in chosen],
                    "movie_id": [int(movie_ids[int(i)]) for i in chosen],
                    "cold_start_score": [float(scores[int(i)]) for i in chosen],
                }
            )

        return self._select_diverse_from_pool(
            titles=[titles[int(i)] for i in top_idx],
            movie_ids=[int(movie_ids[int(i)]) for i in top_idx],
            scores=[float(scores[int(i)]) for i in top_idx],
            genres=[normalized_genres[int(i)] for i in top_idx],
            top_n=top_n,
            diversity_penalty=diversity_penalty,
        )

    @staticmethod
    def _select_diverse_from_pool(
        *,
        titles: list[str],
        movie_ids: list[int],
        scores: list[float],
        genres: list[str],
        top_n: int,
        diversity_penalty: float,
    ) -> pd.DataFrame:
        """Greedy genre-diversity re-ranking over a pre-sorted top-K pool."""
        selected_rows: list[dict[str, Any]] = []
        seen_genres: dict[str, int] = {}
        remaining = [
            {
                "title": titles[i],
                "movie_id": movie_ids[i],
                "cold_start_score": scores[i],
                "genre_tokens": set(genres[i].split()),
            }
            for i in range(len(titles))
        ]

        while remaining and len(selected_rows) < top_n:
            best_idx = 0
            best_adj = -1e9
            for idx, cand in enumerate(remaining):
                overlap_pen = sum(seen_genres.get(g, 0) for g in cand["genre_tokens"])
                adj = cand["cold_start_score"] - diversity_penalty * overlap_pen
                if adj > best_adj:
                    best_adj = adj
                    best_idx = idx
            chosen = remaining.pop(best_idx)
            for g in chosen["genre_tokens"]:
                seen_genres[g] = seen_genres.get(g, 0) + 1
            selected_rows.append(
                {
                    "title": chosen["title"],
                    "movie_id": chosen["movie_id"],
                    "cold_start_score": chosen["cold_start_score"],
                }
            )
        return pd.DataFrame(selected_rows, columns=["title", "movie_id", "cold_start_score"])

    def recommend_for_sparse_user(
        self,
        movies: pd.DataFrame,
        liked_movie_ids: list[int] | None = None,
        preferred_genres: list[str] | None = None,
        top_n: int = 10,
        *,
        exclude_movie_ids: set[int] | None = None,
    ) -> pd.DataFrame:
        """Recommend for users with very limited history (1-4 ratings) by inferring genre preferences."""
        inferred_genres: list[str] = list(preferred_genres or [])
        if liked_movie_ids and "genres" in movies.columns:
            liked_rows = movies[movies["movie_id"].astype(int).isin(set(liked_movie_ids))]
            for g_str in liked_rows["genres"].fillna("").astype(str):
                for token in g_str.split():
                    if token and token not in inferred_genres:
                        inferred_genres.append(token)
        excluded = set(exclude_movie_ids or set()) | set(liked_movie_ids or [])
        return self.recommend_for_new_user(
            movies,
            preferred_genres=inferred_genres or None,
            top_n=top_n,
            exclude_movie_ids=excluded,
        )

    def recommend_for_new_movie(
        self,
        new_movie_metadata: dict[str, str],
        movies: pd.DataFrame,
        matrix: Any,
        vectorizer: Any,
        nearest_neighbors: Any,
        top_n: int = 10,
    ) -> pd.DataFrame:
        """Generate similarity recommendations for a newly ingested movie missing interaction history."""
        if top_n <= 0:
            raise ValueError("top_n must be positive.")
        if movies.empty:
            return pd.DataFrame(columns=["title", "movie_id", "similarity_score"])

        text_parts = [
            normalize_text(new_movie_metadata.get(key, ""))
            for key in ["title", "overview", "genres", "keyword_names", "cast_names", "director_names"]
        ]
        content_text = join_tokens(text_parts)
        query_vec = vectorizer.transform([content_text])

        distances, indices = nearest_neighbors.kneighbors(query_vec, n_neighbors=min(top_n, len(movies)))
        records = []
        for dist, idx in zip(distances[0], indices[0], strict=False):
            movie = movies.iloc[int(idx)]
            records.append(
                {
                    "title": movie["title"],
                    "movie_id": int(movie["movie_id"]),
                    "similarity_score": float(1.0 - dist),
                }
            )
        return pd.DataFrame(records, columns=["title", "movie_id", "similarity_score"])
