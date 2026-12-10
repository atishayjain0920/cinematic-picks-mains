"""Train and validate the MovieFlix weighted hybrid recommendation model."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.collaborative import default_collaborative_artifact_paths, save_collaborative_artifacts, train_collaborative_model
from utils.config import CONFIG
from utils.hybrid import recommend_from_saved_hybrid, save_hybrid_model, train_hybrid_model
from utils.logger import LOGGER, Timer
from utils.model_registry import ModelRegistry
from utils.preprocessing import prepare_processed_movies
from utils.recommendation import default_content_artifact_paths, save_content_artifacts, train_content_recommender
from utils.versioning import generate_version_metadata


def main() -> None:
    """Ensure prerequisites exist, then save and promote weighted hybrid model."""
    with Timer("Hybrid Model Training"):
        content_paths = default_content_artifact_paths()
        if not content_paths.nearest_neighbors_path.exists() or not content_paths.matrix_path.exists():
            movies = prepare_processed_movies()
            vectorizer, matrix, nearest_neighbors = train_content_recommender(movies)
            save_content_artifacts(movies, vectorizer, matrix, nearest_neighbors)

        collab_paths = default_collaborative_artifact_paths()
        if not collab_paths.mappings_path.exists():
            save_collaborative_artifacts(train_collaborative_model())

        hybrid_model = train_hybrid_model()
        output_path = save_hybrid_model(hybrid_model)

        # Register and promote in Model Registry
        meta = generate_version_metadata(
            model_name="weighted_hybrid",
            hyperparameters=hybrid_model.normalized_weights(),
        )
        registry = ModelRegistry()
        registry.register_version(
            version_id="hybrid-v1",
            metadata=meta,
            artifacts=[str(output_path)],
        )
        registry.promote_to_production("hybrid-v1")

        LOGGER.info(f"Saved hybrid model: {output_path}")
        sample = recommend_from_saved_hybrid("Inception", top_n=5)
        LOGGER.info(f"Sample recommendations:\n{sample}")


if __name__ == "__main__":
    main()
