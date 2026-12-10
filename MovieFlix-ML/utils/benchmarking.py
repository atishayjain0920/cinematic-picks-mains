"""Benchmarking suite for vectorizers, ANN indexes, and recommendation latency."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from utils.logger import LOGGER, get_memory_usage_mb


def benchmark_vectorizer(texts: list[str], vectorizer_cls: Any, **kwargs: Any) -> dict[str, Any]:
    """Measure fit time, memory delta, and output shape for a text vectorizer."""
    start_mem = get_memory_usage_mb()
    start_time = time.perf_counter()
    
    vec = vectorizer_cls(**kwargs)
    matrix = vec.fit_transform(texts)
    
    elapsed = time.perf_counter() - start_time
    mem_delta = get_memory_usage_mb() - start_mem
    
    return {
        "vectorizer": vectorizer_cls.__name__,
        "fit_time_seconds": round(elapsed, 4),
        "memory_delta_mb": round(mem_delta, 2),
        "matrix_shape": matrix.shape,
        "vocabulary_size": len(getattr(vec, "vocabulary_", {})),
    }


def run_benchmark_suite(movies_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Execute complete benchmarking suite comparing TF-IDF and CountVectorizer."""
    if "content_text" not in movies_df.columns:
        return []

    texts = movies_df["content_text"].fillna("").astype(str).tolist()
    results = []

    # Benchmark TF-IDF
    tfidf_res = benchmark_vectorizer(texts, TfidfVectorizer, max_features=50000, stop_words="english")
    results.append(tfidf_res)

    # Benchmark CountVectorizer
    count_res = benchmark_vectorizer(texts, CountVectorizer, max_features=50000, stop_words="english")
    results.append(count_res)

    LOGGER.info(f"Benchmark results: {results}")
    return results
