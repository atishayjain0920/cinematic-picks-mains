"""Phase 2 corrected fair offline evaluation, stratified ranking, and statistical reliability."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.collaborative import (
    load_collaborative_bundle,
    load_ratings_with_movie_ids,
    train_collaborative_model,
)
from utils.config import CONFIG
from utils.evaluation import (
    evaluate_rating_predictions,
    evaluate_strategy_ranking,
    save_evaluation_metrics,
    split_ratings_chronological,
    tune_hybrid_weights,
)
from utils.hybrid import (
    HybridModel,
    freshness_scores,
    load_hybrid_model,
    popularity_scores,
)
from utils.logger import LOGGER, Timer
from utils.recommendation import load_content_artifacts
from utils.storage import save_json_metadata


def main() -> None:
    """Run fair train-only baseline vs mean-centered SVD comparison and 450-user stratified evaluation."""
    with Timer("Phase 2 Fair Offline Evaluation"):
        movies, _, matrix, nearest_neighbors = load_content_artifacts()
        pop = popularity_scores(movies)
        fresh = freshness_scores(movies)

        LOGGER.info("Loading MovieLens ratings with timestamps for chronological split...")
        t_load = time.perf_counter()
        ratings = load_ratings_with_movie_ids(include_timestamp=True)
        load_time_s = round(time.perf_counter() - t_load, 2)

        train_df, val_df, test_df = split_ratings_chronological(
            ratings,
            val_ratio=0.1,
            test_ratio=0.1,
            min_user_interactions=5,
            random_state=CONFIG.random_state,
        )
        LOGGER.info(f"Split -> train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")

        # 1. Fair SVD comparison: train OLD uncentered SVD strictly on train_df (zero test leakage)
        t_base = time.perf_counter()
        fair_baseline_svd = train_collaborative_model(
            train_df,
            n_components=CONFIG.svd_n_components,
            center_by_user=False,
        )
        base_train_time_s = round(time.perf_counter() - t_base, 2)
        fair_baseline_rating_metrics = evaluate_rating_predictions(fair_baseline_svd, test_df)
        LOGGER.info(f"Fair uncentered SVD (train-only, {base_train_time_s}s) test metrics: {fair_baseline_rating_metrics}")

        # 2. Verify promoted mean-centered SVD (trained strictly on train_df)
        promoted_svd = load_collaborative_bundle()
        if getattr(promoted_svd, "user_means", None) is None:
            raise RuntimeError("Promoted collaborative_bundle.pkl is missing user_means.")
        promoted_rating_metrics = evaluate_rating_predictions(promoted_svd, test_df)
        LOGGER.info(f"Promoted mean-centered SVD (train-only) test metrics: {promoted_rating_metrics}")

        # 3. Validation-only hybrid weight tuning (never using test_df)
        baseline_hybrid = HybridModel(0.50, 0.25, 0.15, 0.10)
        promoted_hybrid = load_hybrid_model()
        _, tuning_trials = tune_hybrid_weights(
            movies,
            matrix,
            nearest_neighbors,
            promoted_svd,
            train_df,
            val_df,
            k=10,
            sample_size=150,
            random_state=CONFIG.random_state,
        )

        # 4. Stratified 450-user ranking evaluation (150 sparse, 150 moderate, 150 heavy)
        strategies = ["content", "collaborative", "popular", "trending", "hybrid", "cold_start"]
        strategy_results: dict[str, dict[str, Any]] = {}
        for strat in strategies:
            model_for_eval = promoted_hybrid if strat == "hybrid" else baseline_hybrid
            res = evaluate_strategy_ranking(
                strat,
                movies,
                matrix,
                nearest_neighbors,
                promoted_svd,
                model_for_eval,
                train_df,
                test_df,
                ks=(5, 10, 20),
                relevance_threshold=3.5,
                sample_size=450,
                random_state=CONFIG.random_state,
                stratified=True,
                pop_scores=pop,
                fresh_scores=fresh,
            )
            strategy_results[strat] = res
            LOGGER.info(f"Strategy '{strat}' (n={res['sample_size']}) K=10: {res['by_k'].get(10)}")

        # Fair baseline hybrid on test_df (train-only uncentered SVD + baseline weights)
        fair_baseline_hybrid_test = evaluate_strategy_ranking(
            "hybrid",
            movies,
            matrix,
            nearest_neighbors,
            fair_baseline_svd,
            baseline_hybrid,
            train_df,
            test_df,
            ks=(5, 10, 20),
            relevance_threshold=3.5,
            sample_size=450,
            random_state=CONFIG.random_state,
            stratified=True,
            pop_scores=pop,
            fresh_scores=fresh,
        )

        report = {
            "dataset": {
                "total_ratings": len(ratings),
                "unique_users": int(ratings["userid"].nunique()),
                "unique_movies": int(ratings["movie_id"].nunique()),
                "train_ratings": len(train_df),
                "val_ratings": len(val_df),
                "test_ratings": len(test_df),
                "load_time_s": load_time_s,
                "baseline_uncentered_train_time_s": base_train_time_s,
            },
            "rating_prediction_comparison": {
                "fair_baseline_uncentered_svd_train_only": fair_baseline_rating_metrics,
                "promoted_mean_centered_svd_train_only": promoted_rating_metrics,
            },
            "hybrid_tuning": {
                "baseline_weights": baseline_hybrid.normalized_weights(),
                "selected_weights": promoted_hybrid.normalized_weights(),
                "validation_trials": tuning_trials,
                "fair_baseline_hybrid_test": fair_baseline_hybrid_test,
            },
            "strategy_comparison": strategy_results,
        }
        save_json_metadata(report, CONFIG.evaluation_dir / "phase2_report.json")

        h10 = strategy_results["hybrid"]["by_k"][10]
        save_evaluation_metrics(
            {
                "rmse": promoted_rating_metrics["rmse"],
                "mae": promoted_rating_metrics["mae"],
                "precision_at_k": float(h10["precision_at_k"]),
                "recall_at_k": float(h10["recall_at_k"]),
                "ndcg_at_k": float(h10["ndcg_at_k"]),
                "mrr_at_k": float(h10["mrr_at_k"]),
                "coverage": float(h10["coverage"]),
                "diversity": float(h10["diversity"]),
                "k": 10.0,
                "sample_size": float(strategy_results["hybrid"]["sample_size"]),
            }
        )
        LOGGER.info("Saved corrected evaluation/phase2_report.json and evaluation/metrics.json.")


if __name__ == "__main__":
    main()
