"""Prepare, clean, validate, and store production movie datasets."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.feature_store import FeatureStore
from utils.logger import LOGGER, Timer
from utils.preprocessing import prepare_processed_movies, save_processed_dataset


def main() -> None:
    """Ingest, clean, merge, validate, and store processed movie dataset."""
    with Timer("Data Preparation Pipeline"):
        movies = prepare_processed_movies()
        output_path = save_processed_dataset(movies)
        
        # Register features in Feature Store
        fs = FeatureStore()
        fs.push_movie_features(movies, version="v1")
        
        LOGGER.info(f"Successfully processed {len(movies):,} movies into {output_path}")


if __name__ == "__main__":
    main()
