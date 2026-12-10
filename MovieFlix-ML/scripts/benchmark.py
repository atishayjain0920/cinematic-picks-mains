"""Execute vectorizer and model benchmarking suite."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.benchmarking import run_benchmark_suite
from utils.logger import LOGGER, Timer
from utils.preprocessing import prepare_processed_movies


def main() -> None:
    """Run vectorizer benchmarking suite."""
    with Timer("Benchmark Execution"):
        movies = prepare_processed_movies()
        results = run_benchmark_suite(movies)
        LOGGER.info(f"Completed benchmark suite. Results count: {len(results)}")
        for r in results:
            print(r)


if __name__ == "__main__":
    main()
