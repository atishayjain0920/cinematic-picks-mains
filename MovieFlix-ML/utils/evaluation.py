"""Evaluation metrics for MovieFlix recommendation models."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.cold_start import ColdStartEngine
from utils.collaborative import CollaborativeModelBundle
from utils.config import CONFIG
from utils.hybrid import (
    HybridModel,
    freshness_scores,
    popularity_scores,
    recommend_hybrid,
)
from utils.recommendation import (
    _min_max_normalize_dict,
    recommend_content,
    recommend_popular,
    recommend_trending,
)
from utils.storage import save_json_metadata


def _top_k(items: Sequence[int], k: int) -> list[int]:
    """Return at most k items as a list."""
    return list(items[:k])


def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Compute precision@k for a single recommendation list."""
    if k <= 0:
        raise ValueError("k must be positive.")
    top = _top_k(recommended, k)
    if not top:
        return 0.0
    return len(set(top) & relevant) / len(top)


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Compute recall@k for a single recommendation list."""
    if not relevant:
        return 0.0
    top = _top_k(recommended, k)
    return len(set(top) & relevant) / len(relevant)


def average_precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Compute average precision@k for one query."""
    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for index, item in enumerate(_top_k(recommended, k), start=1):
        if item in relevant:
            hits += 1
            score += hits / index
    return score / min(len(relevant), k)


def reciprocal_rank_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Compute reciprocal rank@k for one query."""
    for index, item in enumerate(_top_k(recommended, k), start=1):
        if item in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Compute binary normalized discounted cumulative gain@k."""
    dcg = 0.0
    for index, item in enumerate(_top_k(recommended, k), start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    ideal = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / ideal


def coverage(recommendation_lists: Iterable[Sequence[int]], catalog_size: int) -> float:
    """Compute catalog coverage across recommendation lists."""
    if catalog_size <= 0:
        return 0.0
    recommended_items = {item for items in recommendation_lists for item in items}
    return len(recommended_items) / catalog_size


def novelty(recommended: Sequence[int], popularity: dict[int, int], catalog_size: int) -> float:
    """Estimate recommendation novelty from inverse item popularity."""
    if not recommended or catalog_size <= 0:
        return 0.0
    return float(np.mean([-math.log2((popularity.get(item, 0) + 1) / (catalog_size + 1)) for item in recommended]))


def diversity(recommended: Sequence[int], item_genres: dict[int, set[str]]) -> float:
    """Compute average pairwise genre dissimilarity for a recommendation list."""
    if len(recommended) < 2:
        return 0.0
    distances: list[float] = []
    for left_index, left in enumerate(recommended):
        for right in recommended[left_index + 1 :]:
            left_genres = item_genres.get(left, set())
            right_genres = item_genres.get(right, set())
            union = left_genres | right_genres
            if not union:
                continue
            distances.append(1.0 - (len(left_genres & right_genres) / len(union)))
    return float(np.mean(distances)) if distances else 0.0


def evaluate_movie_to_movie_hybrid(
    movies: pd.DataFrame,
    matrix: Any,
    nearest_neighbors: Any,
    collaborative_bundle: CollaborativeModelBundle,
    hybrid_model: HybridModel,
    *,
    sample_size: int | None = None,
    k: int | None = None,
) -> dict[str, float]:
    """Evaluate hybrid movie recommendations with genre-overlap relevance."""
    sample_sz = sample_size or CONFIG.eval_sample_size
    top_k_val = k or CONFIG.eval_k
    
    sample = movies[movies["genres"].fillna("").str.len() > 0].head(sample_sz)
    recommendation_lists: list[list[int]] = []
    precision_values: list[float] = []
    recall_values: list[float] = []
    map_values: list[float] = []
    mrr_values: list[float] = []
    ndcg_values: list[float] = []
    novelty_values: list[float] = []
    diversity_values: list[float] = []

    item_genres = {
        int(row.movie_id): set(str(row.genres).split())
        for row in movies[["movie_id", "genres"]].itertuples(index=False)
    }
    popularity_counts = dict(zip(movies["movie_id"].astype(int), pd.to_numeric(movies.get("rating_count", 0), errors="coerce").fillna(0).astype(int), strict=False))

    for row in sample.itertuples(index=False):
        query_genres = set(str(row.genres).split())
        relevant = {
            mid
            for mid, gset in item_genres.items()
            if mid != int(row.movie_id) and (query_genres & gset)
        }
        recommendations = recommend_hybrid(
            str(row.title), movies, matrix, nearest_neighbors, collaborative_bundle, hybrid_model, top_n=top_k_val
        )
        recommended_ids = recommendations["movie_id"].astype(int).tolist()
        recommendation_lists.append(recommended_ids)
        precision_values.append(precision_at_k(recommended_ids, relevant, top_k_val))
        recall_values.append(recall_at_k(recommended_ids, relevant, top_k_val))
        map_values.append(average_precision_at_k(recommended_ids, relevant, top_k_val))
        mrr_values.append(reciprocal_rank_at_k(recommended_ids, relevant, top_k_val))
        ndcg_values.append(ndcg_at_k(recommended_ids, relevant, top_k_val))
        novelty_values.append(novelty(recommended_ids, popularity_counts, len(movies)))
        diversity_values.append(diversity(recommended_ids, item_genres))

    return {
        "precision_at_k": float(np.mean(precision_values)) if precision_values else 0.0,
        "recall_at_k": float(np.mean(recall_values)) if recall_values else 0.0,
        "map_at_k": float(np.mean(map_values)) if map_values else 0.0,
        "mrr_at_k": float(np.mean(mrr_values)) if map_values else 0.0,
        "ndcg_at_k": float(np.mean(ndcg_values)) if ndcg_values else 0.0,
        "coverage": coverage(recommendation_lists, len(movies)),
        "novelty": float(np.mean(novelty_values)) if novelty_values else 0.0,
        "diversity": float(np.mean(diversity_values)) if diversity_values else 0.0,
        "sample_size": float(len(sample)),
        "k": float(top_k_val),
    }


def save_evaluation_metrics(metrics: dict[str, float], path: Path | None = None) -> Path:
    """Persist evaluation metrics as JSON."""
    return save_json_metadata(metrics, path or CONFIG.evaluation_dir / "metrics.json")


def rmse(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Compute Root Mean Squared Error."""
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if len(t) == 0:
        return 0.0
    return float(np.sqrt(np.mean((t - p) ** 2)))


def mae(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Compute Mean Absolute Error."""
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if len(t) == 0:
        return 0.0
    return float(np.mean(np.abs(t - p)))


def split_ratings_chronological(
    ratings: pd.DataFrame,
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    min_user_interactions: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ratings per-user chronologically (or seeded shuffle if no timestamp) into train/val/test.

    Users with fewer than `min_user_interactions` remain in `train` only so evaluated users
    always have training history and zero leakage is guaranteed.
    """
    if ratings.empty:
        raise ValueError("Cannot split an empty ratings DataFrame.")
    if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("val_ratio + test_ratio must be in [0, 1).")

    df = ratings.copy()
    has_ts = "timestamp" in df.columns
    if has_ts:
        df = df.sort_values(["userid", "timestamp", "movie_id"], kind="mergesort")
    else:
        rng = np.random.default_rng(random_state)
        df = df.assign(_rand=rng.random(len(df))).sort_values(["userid", "_rand"], kind="mergesort").drop(columns=["_rand"])

    # Deduplicate repeated (userid, movie_id) keeping the latest interaction to prevent pair leakage
    df = df.drop_duplicates(subset=["userid", "movie_id"], keep="last").reset_index(drop=True)

    user_counts = df.groupby("userid")["movie_id"].transform("count").to_numpy()
    rank_in_user = df.groupby("userid").cumcount().to_numpy()

    eligible = user_counts >= min_user_interactions
    test_counts = np.where(eligible, np.maximum(1, np.floor(user_counts * test_ratio).astype(int)), 0)
    val_counts = np.where(eligible, np.maximum(1, np.floor(user_counts * val_ratio).astype(int)), 0)
    train_ends = user_counts - val_counts - test_counts
    # Guarantee at least 1 training interaction for every user
    train_ends = np.maximum(1, train_ends)
    val_ends = np.minimum(user_counts, train_ends + val_counts)

    is_train = rank_in_user < train_ends
    is_val = (rank_in_user >= train_ends) & (rank_in_user < val_ends)
    is_test = rank_in_user >= val_ends

    train_df = df.loc[is_train].reset_index(drop=True)
    val_df = df.loc[is_val].reset_index(drop=True)
    test_df = df.loc[is_test].reset_index(drop=True)
    return train_df, val_df, test_df


def evaluate_rating_predictions(
    bundle: CollaborativeModelBundle,
    eval_ratings: pd.DataFrame,
) -> dict[str, float]:
    """Evaluate collaborative rating prediction RMSE and MAE on held-out ratings."""
    if eval_ratings.empty:
        return {"rmse": 0.0, "mae": 0.0, "known_pair_ratio": 0.0, "num_ratings": 0.0}

    preds, known_mask = bundle.predict_batch(
        eval_ratings["userid"].to_numpy(),
        eval_ratings["movie_id"].to_numpy(),
    )
    y_true = eval_ratings["rating"].to_numpy(dtype=np.float64)
    return {
        "rmse": rmse(y_true, preds),
        "mae": mae(y_true, preds),
        "known_pair_ratio": float(np.mean(known_mask)),
        "num_ratings": float(len(eval_ratings)),
    }


def mean_and_ci95(values: Sequence[float]) -> tuple[float, float]:
    """Compute sample mean and 95% normal-approximation confidence interval half-width."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    mean_val = float(np.mean(arr))
    if n == 1:
        return mean_val, 0.0
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    return mean_val, float(1.96 * se)


def _assign_user_stratum(train_count: int) -> str:
    if train_count < 20:
        return "sparse"
    if train_count < 100:
        return "moderate"
    return "heavy"


def _select_eval_users(
    train_ratings: pd.DataFrame,
    eval_ratings: pd.DataFrame,
    catalog_movie_ids: set[int],
    *,
    relevance_threshold: float = 3.5,
    sample_size: int = 450,
    random_state: int = 42,
    stratified: bool = True,
) -> tuple[list[int], dict[int, str], dict[int, int], dict[int, set[int]], dict[int, set[int]]]:
    """Deterministically select users (stratified across sparse/moderate/heavy) with train seeds and held-out hits."""
    train_in_cat = train_ratings[train_ratings["movie_id"].isin(catalog_movie_ids)]
    eval_rel = eval_ratings[
        (eval_ratings["rating"] >= relevance_threshold) & (eval_ratings["movie_id"].isin(catalog_movie_ids))
    ]

    train_counts = train_in_cat.groupby("userid")["movie_id"].count()
    eval_users = set(eval_rel["userid"].unique().tolist())
    candidates = sorted(set(train_counts.index.astype(int).tolist()) & eval_users)
    if not candidates:
        return [], {}, {}, {}, {}

    rng = np.random.default_rng(random_state)
    user_stratum_map: dict[int, str] = {
        uid: _assign_user_stratum(int(train_counts.loc[uid])) for uid in candidates
    }

    if stratified:
        strata_groups: dict[str, list[int]] = {"sparse": [], "moderate": [], "heavy": []}
        for uid in candidates:
            strata_groups[user_stratum_map[uid]].append(uid)

        non_empty = [k for k, v in strata_groups.items() if v]
        selected_users: list[int] = []
        if non_empty:
            per_stratum = max(1, sample_size // len(non_empty))
            for stratum_name in non_empty:
                pool = strata_groups[stratum_name]
                take = min(per_stratum, len(pool))
                if take == len(pool):
                    selected_users.extend(pool)
                else:
                    chosen_idx = rng.choice(len(pool), size=take, replace=False)
                    selected_users.extend(int(pool[i]) for i in chosen_idx)
        selected_users = sorted(selected_users)[:sample_size]
    else:
        if len(candidates) > sample_size:
            chosen_idx = rng.choice(len(candidates), size=sample_size, replace=False)
            selected_users = sorted(int(candidates[i]) for i in chosen_idx)
        else:
            selected_users = [int(u) for u in candidates]

    selected_set = set(selected_users)
    sub_train = train_in_cat[train_in_cat["userid"].isin(selected_set)]
    sub_eval = eval_rel[eval_rel["userid"].isin(selected_set)]

    # Seed query movie: highest-rated (latest tie-broken) training movie per user
    if "timestamp" in sub_train.columns:
        sub_train_sorted = sub_train.sort_values(["userid", "rating", "timestamp"], ascending=[True, False, False])
    else:
        sub_train_sorted = sub_train.sort_values(["userid", "rating"], ascending=[True, False])
    seed_movies = (
        sub_train_sorted.drop_duplicates("userid", keep="first")
        .set_index("userid")["movie_id"]
        .astype(int)
        .to_dict()
    )
    seen_by_user: dict[int, set[int]] = (
        sub_train.groupby("userid")["movie_id"].apply(lambda s: set(s.astype(int))).to_dict()
    )
    relevant_by_user: dict[int, set[int]] = (
        sub_eval.groupby("userid")["movie_id"].apply(lambda s: set(s.astype(int))).to_dict()
    )
    selected_strata = {uid: user_stratum_map[uid] for uid in selected_users}
    return selected_users, selected_strata, seed_movies, seen_by_user, relevant_by_user


def _aggregate_ranking_metrics(
    user_recs: list[tuple[int, list[int]]],
    rel_map: dict[int, set[int]],
    item_genres: dict[int, set[str]],
    catalog_size: int,
    ks: Sequence[int],
) -> dict[int, dict[str, float]]:
    """Compute aggregate ranking metrics and 95% CIs across a list of (uid, rec_ids)."""
    by_k: dict[int, dict[str, float]] = {}
    for k_val in ks:
        precisions, recalls, ndcgs, mrrs, diversities = [], [], [], [], []
        rec_lists: list[list[int]] = []
        for uid, rec_ids in user_recs:
            top_k = rec_ids[:k_val]
            rel = rel_map[uid]
            rec_lists.append(top_k)
            precisions.append(precision_at_k(top_k, rel, k_val))
            recalls.append(recall_at_k(top_k, rel, k_val))
            ndcgs.append(ndcg_at_k(top_k, rel, k_val))
            mrrs.append(reciprocal_rank_at_k(top_k, rel, k_val))
            diversities.append(diversity(top_k, item_genres))

        p_mean, p_ci = mean_and_ci95(precisions)
        r_mean, r_ci = mean_and_ci95(recalls)
        n_mean, n_ci = mean_and_ci95(ndcgs)
        m_mean, m_ci = mean_and_ci95(mrrs)
        d_mean, d_ci = mean_and_ci95(diversities)
        by_k[int(k_val)] = {
            "precision_at_k": p_mean,
            "precision_ci95": p_ci,
            "recall_at_k": r_mean,
            "recall_ci95": r_ci,
            "ndcg_at_k": n_mean,
            "ndcg_ci95": n_ci,
            "mrr_at_k": m_mean,
            "mrr_ci95": m_ci,
            "coverage": coverage(rec_lists, catalog_size),
            "diversity": d_mean,
            "diversity_ci95": d_ci,
        }
    return by_k


def evaluate_strategy_ranking(
    strategy: str,
    movies: pd.DataFrame,
    matrix: Any,
    nearest_neighbors: Any,
    bundle: CollaborativeModelBundle,
    hybrid_model: HybridModel,
    train_ratings: pd.DataFrame,
    eval_ratings: pd.DataFrame,
    *,
    ks: Sequence[int] = (5, 10, 20),
    relevance_threshold: float = 3.5,
    sample_size: int = 450,
    random_state: int = 42,
    stratified: bool = True,
    pop_scores: pd.Series | None = None,
    fresh_scores: pd.Series | None = None,
) -> dict[str, Any]:
    """Evaluate a recommendation strategy on held-out user interactions across multiple K values and strata."""
    t0 = time.perf_counter()
    max_k = max(ks)
    catalog_ids = set(movies["movie_id"].astype(int).tolist())
    movie_id_to_row = {int(mid): idx for idx, mid in enumerate(movies["movie_id"].astype(int).tolist())}

    item_genres = {
        int(row.movie_id): set(str(row.genres).split())
        for row in movies[["movie_id", "genres"]].itertuples(index=False)
    }

    users, user_strata, seeds, seen_map, rel_map = _select_eval_users(
        train_ratings,
        eval_ratings,
        catalog_ids,
        relevance_threshold=relevance_threshold,
        sample_size=sample_size,
        random_state=random_state,
        stratified=stratified,
    )
    if not users:
        return {"strategy": strategy, "sample_size": 0, "by_k": {}, "by_stratum": {}}

    pop = pop_scores if pop_scores is not None else popularity_scores(movies)
    fresh = fresh_scores if fresh_scores is not None else freshness_scores(movies)
    cold_start_engine = ColdStartEngine()

    per_user_recs: list[tuple[int, list[int]]] = []
    for uid in users:
        seed_mid = seeds[uid]
        seen_ids = seen_map.get(uid, set())
        seed_row = movie_id_to_row[seed_mid]
        seed_title = str(movies.iloc[seed_row]["title"])

        if strategy == "content":
            df = recommend_content(
                seed_title, movies, matrix, nearest_neighbors,
                movie_id=seed_mid, top_n=max_k, exclude_movie_ids=seen_ids,
            )
        elif strategy == "collaborative":
            item_sims = bundle.movie_similarity_scores(seed_mid)
            norm_item = {mid: (s + 1.0) / 2.0 for mid, s in item_sims.items()}
            user_known = bundle.has_user(uid)
            norm_user = _min_max_normalize_dict(bundle.predict_user_scores_for_movies(uid)) if user_known else {}
            if user_known and norm_item:
                combined = {
                    mid: 0.5 * norm_item.get(mid, 0.0) + 0.5 * norm_user.get(mid, 0.0)
                    for mid in (set(norm_item) | set(norm_user))
                    if mid != seed_mid and mid not in seen_ids and mid in movie_id_to_row
                }
            elif user_known:
                combined = {
                    mid: s for mid, s in norm_user.items()
                    if mid != seed_mid and mid not in seen_ids and mid in movie_id_to_row
                }
            else:
                combined = {
                    mid: s for mid, s in norm_item.items()
                    if mid != seed_mid and mid not in seen_ids and mid in movie_id_to_row
                }
            top_mids = [mid for mid, _ in sorted(combined.items(), key=lambda x: x[1], reverse=True)[:max_k]]
            df = pd.DataFrame({"movie_id": top_mids})
        elif strategy == "hybrid":
            df = recommend_hybrid(
                seed_title, movies, matrix, nearest_neighbors, bundle, hybrid_model,
                movie_id=seed_mid, user_id=uid, top_n=max_k,
                pop_scores=pop, fresh_scores=fresh, exclude_movie_ids=seen_ids,
            )
        elif strategy == "popular":
            df = recommend_popular(movies, top_n=max_k, exclude_movie_ids=seen_ids)
        elif strategy == "trending":
            df = recommend_trending(movies, top_n=max_k, exclude_movie_ids=seen_ids)
        elif strategy == "cold_start":
            seed_genres = str(movies.iloc[seed_row].get("genres", "")).split()
            df = cold_start_engine.recommend_for_new_user(
                movies, preferred_genres=seed_genres[:2] or None, top_n=max_k, exclude_movie_ids=seen_ids,
            )
        else:
            raise ValueError(f"Unsupported evaluation strategy: {strategy}")

        rec_ids = df["movie_id"].astype(int).tolist() if not df.empty else []
        per_user_recs.append((uid, rec_ids))

    by_k = _aggregate_ranking_metrics(per_user_recs, rel_map, item_genres, len(movies), ks)

    by_stratum: dict[str, dict[str, Any]] = {}
    for stratum_name in ("sparse", "moderate", "heavy"):
        stratum_recs = [(uid, rec_ids) for uid, rec_ids in per_user_recs if user_strata.get(uid) == stratum_name]
        if stratum_recs:
            by_stratum[stratum_name] = {
                "sample_size": len(stratum_recs),
                "by_k": _aggregate_ranking_metrics(stratum_recs, rel_map, item_genres, len(movies), ks),
            }

    return {
        "strategy": strategy,
        "sample_size": len(users),
        "stratified": stratified,
        "relevance_threshold": relevance_threshold,
        "eval_time_s": round(time.perf_counter() - t0, 3),
        "by_k": by_k,
        "by_stratum": by_stratum,
    }


def tune_hybrid_weights(
    movies: pd.DataFrame,
    matrix: Any,
    nearest_neighbors: Any,
    bundle: CollaborativeModelBundle,
    train_ratings: pd.DataFrame,
    val_ratings: pd.DataFrame,
    *,
    candidates: Sequence[tuple[float, float, float, float]] | None = None,
    k: int = 10,
    sample_size: int = 100,
    random_state: int = 42,
) -> tuple[HybridModel, list[dict[str, Any]]]:
    """Tune hybrid weights strictly on validation data (never the test set)."""
    weight_grid = candidates or [
        (0.50, 0.25, 0.15, 0.10),  # Baseline
        (0.35, 0.45, 0.10, 0.10),
        (0.30, 0.55, 0.05, 0.10),
        (0.25, 0.60, 0.05, 0.10),
        (0.40, 0.45, 0.05, 0.10),
        (0.20, 0.65, 0.05, 0.10),
    ]
    pop = popularity_scores(movies)
    fresh = freshness_scores(movies)

    results: list[dict[str, Any]] = []
    best_model = HybridModel(*weight_grid[0])
    best_score = -1.0

    for cw, colw, pw, fw in weight_grid:
        model = HybridModel(cw, colw, pw, fw)
        res = evaluate_strategy_ranking(
            "hybrid",
            movies,
            matrix,
            nearest_neighbors,
            bundle,
            model,
            train_ratings,
            val_ratings,
            ks=(k,),
            sample_size=sample_size,
            random_state=random_state,
            pop_scores=pop,
            fresh_scores=fresh,
        )
        metrics_k = res["by_k"].get(k, {})
        ndcg = float(metrics_k.get("ndcg_at_k", 0.0))
        div = float(metrics_k.get("diversity", 0.0))
        # Primary objective: NDCG@K; slight tie-break toward diversity
        objective = ndcg + 0.02 * div
        results.append(
            {
                "weights": {"content": cw, "collaborative": colw, "popularity": pw, "freshness": fw},
                "ndcg_at_k": ndcg,
                "precision_at_k": float(metrics_k.get("precision_at_k", 0.0)),
                "recall_at_k": float(metrics_k.get("recall_at_k", 0.0)),
                "diversity": div,
                "coverage": float(metrics_k.get("coverage", 0.0)),
            }
        )
        if objective > best_score:
            best_score = objective
            best_model = model

    return best_model, results
