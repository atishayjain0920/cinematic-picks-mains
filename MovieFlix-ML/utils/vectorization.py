"""Sparse TF-IDF vectorization utilities for content recommendations."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from utils.config import CONFIG


def fit_text_vectorizer(
    texts: list[str],
    *,
    max_features: int | None = None,
    min_df: int | None = None,
    max_df: float | None = None,
    ngram_range: tuple[int, int] | None = None,
) -> tuple[TfidfVectorizer, csr_matrix]:
    """Fit a TF-IDF vectorizer and return a sparse float32 CSR feature matrix."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        lowercase=True,
        strip_accents="unicode",
        max_features=max_features or CONFIG.content_max_features,
        min_df=min_df or CONFIG.content_min_df,
        max_df=max_df or CONFIG.content_max_df,
        ngram_range=ngram_range or CONFIG.content_ngram_range,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix.tocsr()


def transform_text_features(vectorizer: TfidfVectorizer, texts: list[str]) -> csr_matrix:
    """Transform text into a sparse float32 CSR matrix using a fitted vectorizer."""
    return vectorizer.transform(texts).tocsr()
