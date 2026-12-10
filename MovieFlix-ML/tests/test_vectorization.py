"""Tests for sparse text vectorization."""

from scipy.sparse import csr_matrix, issparse

from utils.vectorization import fit_text_vectorizer, transform_text_features


def test_fit_text_vectorizer_returns_sparse_matrix() -> None:
    """TF-IDF training must keep movie features sparse."""
    vectorizer, matrix = fit_text_vectorizer(
        ["space dream thriller", "space mission adventure", "romantic comedy wedding"],
        min_df=1,
    )

    assert issparse(matrix)
    assert isinstance(matrix, csr_matrix)
    assert matrix.shape[0] == 3
    assert len(vectorizer.get_feature_names_out()) > 0


def test_transform_text_features_returns_sparse_matrix() -> None:
    """Inference-time transforms should also remain sparse."""
    vectorizer, _ = fit_text_vectorizer(["space dream", "family animation"], min_df=1)

    matrix = transform_text_features(vectorizer, ["space animation"])

    assert issparse(matrix)
    assert matrix.shape[0] == 1
