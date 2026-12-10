"""Train the MovieFlix collaborative filtering model."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.collaborative import save_collaborative_artifacts, train_collaborative_model
from utils.config import CONFIG
from utils.logger import LOGGER, Timer
from utils.model_registry import ModelRegistry
from utils.versioning import generate_version_metadata


def main() -> None:
    """Train MovieLens ratings SVD matrix factorization model."""
    with Timer("Collaborative Model Training"):
        bundle = train_collaborative_model()
        paths = save_collaborative_artifacts(bundle)
        
        meta = generate_version_metadata(
            model_name="collaborative_svd",
            hyperparameters={
                "n_components": CONFIG.svd_n_components,
                "users_count": len(bundle.user_ids),
                "movies_count": len(bundle.movie_ids),
            },
        )
        registry = ModelRegistry()
        registry.register_version(
            version_id="collaborative-v1",
            metadata=meta,
            artifacts=[str(paths.svd_model_path), str(paths.movie_factors_path), str(paths.user_factors_path), str(paths.mappings_path)],
        )

        LOGGER.info(f"Trained SVD with {len(bundle.user_ids):,} users and {len(bundle.movie_ids):,} movies.")
        LOGGER.info(f"Saved SVD model: {paths.svd_model_path}")


if __name__ == "__main__":
    main()
