"""Tests for evaluation metric implementations."""

from utils.evaluation import (
    average_precision_at_k,
    coverage,
    diversity,
    ndcg_at_k,
    novelty,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


def test_ranking_metrics_for_known_relevance() -> None:
    """Ranking metrics should match simple hand-checkable examples."""
    recommended = [1, 2, 3]
    relevant = {2, 3, 4}

    assert precision_at_k(recommended, relevant, 3) == 2 / 3
    assert recall_at_k(recommended, relevant, 3) == 2 / 3
    assert average_precision_at_k(recommended, relevant, 3) == ((1 / 2) + (2 / 3)) / 3
    assert reciprocal_rank_at_k(recommended, relevant, 3) == 1 / 2
    assert 0 < ndcg_at_k(recommended, relevant, 3) <= 1


def test_catalog_metrics_return_positive_values() -> None:
    """Coverage, novelty, and diversity should produce bounded useful values."""
    assert coverage([[1, 2], [2, 3]], catalog_size=6) == 0.5
    assert novelty([1, 2], {1: 10, 2: 1}, catalog_size=100) > 0
    assert diversity([1, 2], {1: {"action"}, 2: {"comedy"}}) == 1.0
