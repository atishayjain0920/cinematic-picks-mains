"""Production ML artifact validation script for deployment and CI checks."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.collaborative import load_collaborative_bundle
from utils.config import CONFIG
from utils.hybrid import HybridModel, load_hybrid_model
from utils.logger import LOGGER
from utils.recommendation import ContentModelArtifacts, load_content_artifacts
from utils.serving import ServingEngine

REQUIRED_ARTIFACT_REL_PATHS: tuple[str, ...] = (
    "datasets/processed/processed_movies.pkl",
    "models/collaborative/collaborative_bundle.pkl",
    "models/collaborative/svd_model.pkl",
    "models/collaborative/movie_factors.npy",
    "models/collaborative/user_factors.npy",
    "models/content/movie_vectors.npz",
    "models/content/nearest_neighbors.pkl",
    "models/vectorizers/tfidf_vectorizer.pkl",
    "models/hybrid/hybrid_model.pkl",
    "models/registry/registry_manifest.json",
)


def check_required_files_exist(root_dir: Path | None = None) -> dict[str, int]:
    """Verify all required production artifacts exist and are non-empty."""
    base_dir = (root_dir or CONFIG.root_dir).resolve()
    missing: list[str] = []
    empty: list[str] = []
    sizes: dict[str, int] = {}

    for rel_path in REQUIRED_ARTIFACT_REL_PATHS:
        target = base_dir / rel_path
        if not target.exists():
            missing.append(rel_path)
            continue
        size = target.stat().st_size
        if size <= 0:
            empty.append(rel_path)
            continue
        sizes[rel_path] = size

    if missing or empty:
        parts: list[str] = []
        if missing:
            parts.append(f"missing files: {', '.join(missing)}")
        if empty:
            parts.append(f"empty (0-byte) files: {', '.join(empty)}")
        raise FileNotFoundError(
            "Production ML artifact check failed ("
            + "; ".join(parts)
            + "). Ensure Git LFS objects are pulled (`git lfs pull`) or regenerate artifacts."
        )

    return sizes


def validate_production_artifacts(
    root_dir: Path | None = None,
    *,
    run_sample_recommendation: bool = True,
) -> dict[str, Any]:
    """Load and validate all production ML artifacts, dimensions, and sample serving output."""
    base_dir = (root_dir or CONFIG.root_dir).resolve()
    file_sizes = check_required_files_exist(base_dir)

    # 1. Registry manifest portability & production stage check
    manifest_path = base_dir / "models/registry/registry_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prod_id = manifest.get("stages", {}).get("Production")
    if not prod_id or prod_id not in manifest.get("versions", {}):
        raise ValueError("Registry manifest does not define a valid Production model version.")
    for version_id, entry in manifest.get("versions", {}).items():
        for artifact_ref in entry.get("artifacts", []):
            if ":\\" in artifact_ref or artifact_ref.startswith("C:/"):
                raise ValueError(
                    f"Non-portable Windows absolute path found in registry_manifest.json ({version_id}): {artifact_ref}"
                )

    # 2. Content artifacts & vector dimensions
    content_paths = ContentModelArtifacts(
        processed_movies_path=base_dir / "datasets/processed/processed_movies.pkl",
        vectorizer_path=base_dir / "models/vectorizers/tfidf_vectorizer.pkl",
        nearest_neighbors_path=base_dir / "models/content/nearest_neighbors.pkl",
        matrix_path=base_dir / "models/content/movie_vectors.npz",
    )
    movies, vectorizer, matrix, nearest_neighbors = load_content_artifacts(content_paths)
    if len(movies) == 0:
        raise ValueError("processed_movies dataset is empty.")
    if matrix.shape[0] != len(movies):
        raise ValueError(f"Row mismatch: movies={len(movies)} vs movie_vectors={matrix.shape[0]}.")
    if getattr(nearest_neighbors, "n_samples_fit_", None) != matrix.shape[0]:
        raise ValueError(
            f"NearestNeighbors mismatch: n_samples_fit_={getattr(nearest_neighbors, 'n_samples_fit_', None)} "
            f"vs movie_vectors={matrix.shape[0]}."
        )
    if len(vectorizer.vocabulary_) != matrix.shape[1]:
        raise ValueError(
            f"TF-IDF vocabulary mismatch: vocab={len(vectorizer.vocabulary_)} vs matrix_cols={matrix.shape[1]}."
        )

    # 3. Collaborative artifacts & factor matrix dimensions
    collab_bundle = load_collaborative_bundle(base_dir / "models/collaborative/collaborative_bundle.pkl")
    svd_model = joblib.load(base_dir / "models/collaborative/svd_model.pkl")
    movie_factors_npy = np.load(base_dir / "models/collaborative/movie_factors.npy")
    user_factors_npy = np.load(base_dir / "models/collaborative/user_factors.npy")

    if collab_bundle.movie_factors.shape != movie_factors_npy.shape:
        raise ValueError(
            f"movie_factors shape mismatch: bundle={collab_bundle.movie_factors.shape} vs npy={movie_factors_npy.shape}."
        )
    if collab_bundle.user_factors.shape != user_factors_npy.shape:
        raise ValueError(
            f"user_factors shape mismatch: bundle={collab_bundle.user_factors.shape} vs npy={user_factors_npy.shape}."
        )
    if len(collab_bundle.movie_ids) != collab_bundle.movie_factors.shape[0]:
        raise ValueError("collaborative_bundle.movie_ids length does not match movie_factors rows.")
    if len(collab_bundle.user_ids) != collab_bundle.user_factors.shape[0]:
        raise ValueError("collaborative_bundle.user_ids length does not match user_factors rows.")
    expected_svd_shape = (collab_bundle.movie_factors.shape[1], collab_bundle.movie_factors.shape[0])
    if svd_model.components_.shape != expected_svd_shape:
        raise ValueError(
            f"svd_model.components_ shape {svd_model.components_.shape} does not match expected {expected_svd_shape}."
        )

    catalog_ids = set(movies["movie_id"].dropna().astype(int).tolist())
    collab_overlap = len(catalog_ids & {int(mid) for mid in collab_bundle.movie_ids})
    if collab_overlap == 0:
        raise ValueError("No movie_id overlap between processed_movies catalog and collaborative_bundle.")

    # 4. Hybrid model validation
    hybrid_model = load_hybrid_model(base_dir / "models/hybrid/hybrid_model.pkl")
    if not isinstance(hybrid_model, HybridModel):
        raise TypeError(f"Expected HybridModel instance, got {type(hybrid_model)!r}.")
    raw_weights = (
        hybrid_model.content_weight,
        hybrid_model.collaborative_weight,
        hybrid_model.popularity_weight,
        hybrid_model.freshness_weight,
    )
    if any(not math.isfinite(w) or w < 0.0 for w in raw_weights):
        raise ValueError(f"HybridModel contains invalid weights: {raw_weights}")
    if sum(raw_weights) <= 0.0:
        raise ValueError("HybridModel weights must sum to a positive value.")
    norm_weights = hybrid_model.normalized_weights()
    if not math.isclose(sum(norm_weights.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"HybridModel normalized_weights() does not sum to 1.0: {norm_weights}")

    # 5. Real sample recommendation check
    sample_titles: list[str] = []
    if run_sample_recommendation:
        engine = ServingEngine()
        engine.warmup()
        response = engine.get_recommendations(movie_name="Inception", top_n=5, strategy="hybrid")
        recs = response.get("recommendations", []) if isinstance(response, dict) else []
        if not recs:
            raise RuntimeError("Sample hybrid recommendation for 'Inception' returned empty results.")
        sample_titles = [str(item.get("title", "")) for item in recs]
        if any(not item.get("movie_id") or not item.get("title") for item in recs):
            raise RuntimeError(f"Sample recommendation returned malformed records: {recs}")

    return {
        "status": "ok",
        "production_version": prod_id,
        "artifact_count": len(file_sizes),
        "total_bytes": sum(file_sizes.values()),
        "file_sizes": file_sizes,
        "catalog_movies": len(movies),
        "collab_movies": len(collab_bundle.movie_ids),
        "collab_users": len(collab_bundle.user_ids),
        "collab_catalog_overlap": collab_overlap,
        "hybrid_weights": norm_weights,
        "sample_recommendations": sample_titles,
    }


def main() -> int:
    try:
        summary = validate_production_artifacts(run_sample_recommendation=True)
    except (FileNotFoundError, ValueError, TypeError, RuntimeError, OSError) as exc:
        LOGGER.error(f"Artifact validation failed: {exc}")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "status": summary["status"],
                "production_version": summary["production_version"],
                "artifact_count": summary["artifact_count"],
                "total_mb": round(summary["total_bytes"] / (1024 * 1024), 2),
                "catalog_movies": summary["catalog_movies"],
                "collab_movies": summary["collab_movies"],
                "collab_users": summary["collab_users"],
                "collab_catalog_overlap": summary["collab_catalog_overlap"],
                "hybrid_weights": summary["hybrid_weights"],
                "sample_recommendations": summary["sample_recommendations"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
