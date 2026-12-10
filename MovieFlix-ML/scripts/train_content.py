"""Train the MovieFlix content-based recommendation model."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.config import CONFIG
from utils.logger import LOGGER, Timer
from utils.model_registry import ModelRegistry
from utils.preprocessing import prepare_processed_movies
from utils.recommendation import save_content_artifacts, train_content_recommender
from utils.versioning import generate_version_metadata


def main() -> None:
    """Train content-based TF-IDF and NearestNeighbors recommender."""
    with Timer("Content Model Training"):
        movies_path = CONFIG.processed_data_dir / "processed_movies.parquet"
        pkl_path = CONFIG.processed_data_dir / "processed_movies.pkl"
        if movies_path.exists() or pkl_path.exists():
            from utils.storage import load_dataframe_parquet
            target = movies_path if movies_path.exists() else pkl_path
            movies = load_dataframe_parquet(target)
        else:
            LOGGER.info("Processed dataset absent. Running data preparation...")
            movies = prepare_processed_movies()

        vectorizer, matrix, model = train_content_recommender(movies)
        paths = save_content_artifacts(movies, vectorizer, matrix, model)
        
        # Versioning metadata & Model Registry
        meta = generate_version_metadata(
            model_name="content_tfidf_nn",
            hyperparameters={
                "max_features": CONFIG.content_max_features,
                "min_df": CONFIG.content_min_df,
                "n_neighbors": CONFIG.content_n_neighbors,
            },
        )
        registry = ModelRegistry()
        registry.register_version(
            version_id="content-v1",
            metadata=meta,
            artifacts=[str(paths.vectorizer_path), str(paths.matrix_path), str(paths.nearest_neighbors_path)],
        )
        
        LOGGER.info(f"Trained Content model on {len(movies):,} movies. Sparse matrix shape: {matrix.shape}")
        LOGGER.info(f"Saved artifacts to {paths.vectorizer_path.parent}")


if __name__ == "__main__":
    main()
