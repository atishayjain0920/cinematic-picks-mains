"""Script to validate MovieFlix configuration files and resolved ProjectConfig."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.config import load_config
from utils.logger import LOGGER


def main() -> int:
    """Load and validate full system configuration."""
    try:
        config = load_config()
        LOGGER.info(f"Configuration successfully validated for project: '{config.project_name}' v{config.version}")
        LOGGER.info(f"Root dir: {config.root_dir}")
        LOGGER.info(f"Hybrid weights: content={config.content_weight}, collab={config.collaborative_weight}, pop={config.popularity_weight}, freshness={config.freshness_weight}")
        LOGGER.info(f"API endpoint: {config.api_host}:{config.api_port}")
        print("Configuration validation PASSED.")
        return 0
    except Exception as err:
        LOGGER.error(f"Configuration validation FAILED: {err}")
        print(f"Configuration validation FAILED: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
