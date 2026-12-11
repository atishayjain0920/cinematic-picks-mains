"""Model Registry for stage management, versioning, and rollback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.config import CONFIG
from utils.logger import LOGGER
from utils.storage import load_json_metadata, save_json_metadata


class ModelRegistry:
    """Production Model Registry managing versions and stage transitions."""

    def __init__(self, registry_dir: Path | None = None) -> None:
        self.registry_dir = registry_dir or CONFIG.registry_dir
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.registry_dir / "registry_manifest.json"
        self._init_manifest()

    def _init_manifest(self) -> None:
        if not self.manifest_path.exists():
            save_json_metadata({"versions": {}, "stages": {"Production": None, "Staging": None}}, self.manifest_path)

    @staticmethod
    def _normalize_artifact_path(artifact_path: str) -> str:
        """Convert local paths inside the ML project root to portable relative POSIX paths."""
        candidate = Path(artifact_path)
        try:
            return candidate.resolve().relative_to(CONFIG.root_dir.resolve()).as_posix()
        except ValueError:
            return artifact_path.replace("\\", "/")

    def register_version(self, version_id: str, metadata: dict[str, Any], artifacts: list[str]) -> None:
        """Register a new trained model version with metadata and artifact links."""
        manifest = load_json_metadata(self.manifest_path)
        normalized_artifacts = [self._normalize_artifact_path(path) for path in artifacts]
        manifest["versions"][version_id] = {
            "version_id": version_id,
            "metadata": metadata,
            "artifacts": normalized_artifacts,
            "stage": "Staging",
        }
        manifest["stages"]["Staging"] = version_id
        save_json_metadata(manifest, self.manifest_path)
        LOGGER.info(f"Registered model version '{version_id}' in Staging.")

    def promote_to_production(self, version_id: str) -> None:
        """Promote a registered model version to Production stage."""
        manifest = load_json_metadata(self.manifest_path)
        if version_id not in manifest["versions"]:
            raise ValueError(f"Version '{version_id}' not found in registry.")

        current_prod = manifest["stages"].get("Production")
        if current_prod and current_prod in manifest["versions"]:
            manifest["versions"][current_prod]["stage"] = "Archived"

        manifest["versions"][version_id]["stage"] = "Production"
        manifest["stages"]["Production"] = version_id
        save_json_metadata(manifest, self.manifest_path)
        LOGGER.info(f"Promoted model version '{version_id}' to Production.")

    def get_production_version(self) -> dict[str, Any] | None:
        """Return the current Production model version entry."""
        manifest = load_json_metadata(self.manifest_path)
        prod_id = manifest["stages"].get("Production")
        return manifest["versions"].get(prod_id) if prod_id else None
