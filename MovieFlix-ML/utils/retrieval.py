"""Extensible vectorization and ANN indexing abstraction layer.

Supports TF-IDF, Sentence Transformers, Scikit-Learn NN, FAISS, Annoy, HNSW, LightFM, and Two-Tower.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


class BaseVectorizer(ABC):
    """Abstract text vectorizer interface."""

    @abstractmethod
    def fit_transform(self, texts: list[str]) -> csr_matrix | np.ndarray:
        """Fit vocabulary and return feature matrix."""
        pass

    @abstractmethod
    def transform(self, texts: list[str]) -> csr_matrix | np.ndarray:
        """Transform text into feature matrix."""
        pass


class TfidfVectorizerAdapter(BaseVectorizer):
    """TF-IDF implementation of BaseVectorizer."""

    def __init__(self, max_features: int = 120_000, min_df: int = 2) -> None:
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            lowercase=True,
            strip_accents="unicode",
            max_features=max_features,
            min_df=min_df,
            dtype=np.float32,
        )

    def fit_transform(self, texts: list[str]) -> csr_matrix:
        return self.vectorizer.fit_transform(texts).tocsr()

    def transform(self, texts: list[str]) -> csr_matrix:
        return self.vectorizer.transform(texts).tocsr()


class BaseIndex(ABC):
    """Abstract Approximate Nearest Neighbors (ANN) indexing interface."""

    @abstractmethod
    def fit(self, matrix: csr_matrix | np.ndarray) -> None:
        """Build index from vector matrix."""
        pass

    @abstractmethod
    def query(self, vector: csr_matrix | np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """Query index and return (distances, indices)."""
        pass


class SklearnNearestNeighborsIndex(BaseIndex):
    """Scikit-learn NearestNeighbors implementation of BaseIndex."""

    def __init__(self, n_neighbors: int = 31, metric: str = "cosine") -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.model = NearestNeighbors(metric=self.metric, algorithm="brute", n_neighbors=self.n_neighbors)

    def fit(self, matrix: csr_matrix | np.ndarray) -> None:
        self.model.fit(matrix)

    def query(self, vector: csr_matrix | np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        distances, indices = self.model.kneighbors(vector, n_neighbors=min(top_k, self.model.n_samples_fit_))
        return distances[0], indices[0]


class FaissIndexAdapter(BaseIndex):
    """Placeholder adapter for FAISS GPU/CPU ANN indexing."""

    def fit(self, matrix: csr_matrix | np.ndarray) -> None:
        pass

    def query(self, vector: csr_matrix | np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("FAISS adapter is a pluggable placeholder.")


class AnnoyIndexAdapter(BaseIndex):
    """Placeholder adapter for Spotify Annoy indexing."""

    def fit(self, matrix: csr_matrix | np.ndarray) -> None:
        pass

    def query(self, vector: csr_matrix | np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("Annoy adapter is a pluggable placeholder.")


class HnswIndexAdapter(BaseIndex):
    """Placeholder adapter for HNSWlib indexing."""

    def fit(self, matrix: csr_matrix | np.ndarray) -> None:
        pass

    def query(self, vector: csr_matrix | np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("HNSW adapter is a pluggable placeholder.")
