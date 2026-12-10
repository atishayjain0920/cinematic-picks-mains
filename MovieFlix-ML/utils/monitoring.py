"""Production monitoring, latency metric tracking, and telemetry logger."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from utils.logger import LOGGER


class ProductionMonitor:
    """Production monitor tracking latency, throughput, and recommendation metrics."""

    def __init__(self) -> None:
        self.latencies: list[float] = []
        self.request_count: int = 0
        self.error_count: int = 0

    def record_request(self, latency_seconds: float, success: bool = True) -> None:
        """Log latency and execution success status."""
        self.request_count += 1
        if success:
            self.latencies.append(latency_seconds)
        else:
            self.error_count += 1

    def get_telemetry_report(self) -> dict[str, Any]:
        """Compute latency percentiles (p50, p95, p99) and error rate statistics."""
        if not self.latencies:
            return {
                "total_requests": self.request_count,
                "error_count": self.error_count,
                "error_rate": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "p99_latency_ms": 0.0,
            }

        lat_ms = np.array(self.latencies) * 1000.0
        return {
            "total_requests": self.request_count,
            "successful_requests": len(self.latencies),
            "error_count": self.error_count,
            "error_rate": float(self.error_count / max(1, self.request_count)),
            "p50_latency_ms": float(np.percentile(lat_ms, 50)),
            "p95_latency_ms": float(np.percentile(lat_ms, 95)),
            "p99_latency_ms": float(np.percentile(lat_ms, 99)),
            "mean_latency_ms": float(np.mean(lat_ms)),
        }
