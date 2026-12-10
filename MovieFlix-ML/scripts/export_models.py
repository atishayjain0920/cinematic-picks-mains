"""Export MovieFlix ML production bundle with version metadata manifest."""

from pathlib import Path
import shutil
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.config import CONFIG
from utils.helpers import file_size_bytes, utc_now_iso
from utils.logger import LOGGER, Timer
from utils.model_registry import ModelRegistry
from utils.storage import save_json_metadata
from utils.versioning import get_git_commit_hash


EXPORT_FILES = [
    CONFIG.processed_data_dir / "processed_movies.parquet",
    CONFIG.models_dir / "content" / "movie_vectors.npz",
    CONFIG.models_dir / "vectorizers" / "tfidf_vectorizer.pkl",
    CONFIG.models_dir / "content" / "nearest_neighbors.pkl",
    CONFIG.models_dir / "collaborative" / "svd_model.pkl",
    CONFIG.models_dir / "collaborative" / "collaborative_bundle.pkl",
    CONFIG.models_dir / "hybrid" / "hybrid_model.pkl",
    CONFIG.evaluation_dir / "metrics.json",
]


def main() -> None:
    """Copy production artifacts into an export bundle with a manifest."""
    with Timer("Export Production Bundle"):
        # Fallback check if parquet exists or legacy pkl
        missing = []
        for path in EXPORT_FILES:
            if not path.exists():
                # If parquet is missing check pkl
                if path.name == "processed_movies.parquet" and (CONFIG.processed_data_dir / "processed_movies.pkl").exists():
                    continue
                missing.append(path)

        if missing:
            raise FileNotFoundError(f"Cannot export; missing artifacts: {missing}")

        export_dir = CONFIG.artifacts_dir / "production_bundle"
        export_dir.mkdir(parents=True, exist_ok=True)
        manifest_files = []

        for source in EXPORT_FILES:
            if not source.exists() and source.name == "processed_movies.parquet":
                source = CONFIG.processed_data_dir / "processed_movies.pkl"

            destination = export_dir / source.name
            shutil.copy2(source, destination)
            manifest_files.append({"file": destination.name, "bytes": file_size_bytes(destination)})

        registry = ModelRegistry()
        prod_meta = registry.get_production_version()

        manifest = {
            "project": CONFIG.project_name,
            "version": CONFIG.version,
            "created_at": utc_now_iso(),
            "git_commit": get_git_commit_hash(),
            "production_registry_metadata": prod_meta,
            "files": manifest_files,
        }
        
        manifest_path = save_json_metadata(manifest, export_dir / "manifest.json")
        LOGGER.info(f"Exported {len(manifest_files)} files to {export_dir}")
        LOGGER.info(f"Saved production manifest: {manifest_path}")


if __name__ == "__main__":
    main()
