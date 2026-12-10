"""Pluggable embedding interfaces for User, Movie, and Interaction representations."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class BaseMovieEmbedding(ABC):
    """Abstract interface for movie feature vector embeddings."""

    @abstractmethod
    def get_movie_vector(self, movie_id: int) -> np.ndarray:
        """Return dense or sparse vector representation for a movie ID."""
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        """Return the vector dimensionality."""
        pass


class BaseUserEmbedding(ABC):
    """Abstract interface for user profile vector embeddings."""

    @abstractmethod
    def get_user_vector(self, user_id: int) -> np.ndarray:
        """Return vector representation for a user ID."""
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        """Return the vector dimensionality."""
        pass


class BaseInteractionEmbedding(ABC):
    """Abstract interface for joint user-item interaction embeddings."""

    @abstractmethod
    def score_pair(self, user_id: int, movie_id: int) -> float:
        """Compute predicted affinity score for user-item pair."""
        pass
