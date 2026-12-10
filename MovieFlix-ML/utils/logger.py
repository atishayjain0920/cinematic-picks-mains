"""Production logger utility for MovieFlix ML."""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from utils.config import CONFIG


def get_memory_usage_mb() -> float:
    """Get process Resident Set Size (RSS) memory usage in megabytes."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0


def setup_logger(name: str = "movieflix", log_file: Path | str | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure and return a production logger with standard formatting."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console output
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # File output if specified or default log dir
    log_dir = CONFIG.logs_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    file_path = Path(log_file) if log_file else log_dir / "pipeline.log"
    
    file_handler = logging.FileHandler(file_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


LOGGER = setup_logger()


@contextmanager
def Timer(activity_name: str, logger: logging.Logger = LOGGER) -> Generator[None, None, None]:
    """Context manager to measure execution time and memory delta for pipeline steps."""
    start_mem = get_memory_usage_mb()
    start_time = time.perf_counter()
    logger.info(f"Started: {activity_name} (Initial RAM: {start_mem:.2f} MB)")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start_time
        end_mem = get_memory_usage_mb()
        mem_delta = end_mem - start_mem
        logger.info(
            f"Finished: {activity_name} in {elapsed:.3f}s (Final RAM: {end_mem:.2f} MB, Delta: {mem_delta:+.2f} MB)"
        )
