from __future__ import annotations

import time
from typing import Callable

from fastapi import Request, Response
from prometheus_client import Counter, Histogram
from starlette.middleware.base import BaseHTTPMiddleware

REQUEST_COUNT = Counter(
    "risklens_http_requests_total",
    "Total HTTP requests handled by RiskLens API",
    ["method", "path", "status"],
)
SCORING_LATENCY = Histogram(
    "risklens_scoring_latency_ms",
    "Real-time transaction scoring latency in milliseconds",
    buckets=(2.0, 5.0, 10.0, 15.0, 25.0, 35.0, 50.0, 75.0, 100.0, 250.0),
)
DECISION_COUNTER = Counter(
    "risklens_decisions_total",
    "Count of fraud decisions emitted by action tier",
    ["action"],
)


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Records Prometheus HTTP metrics and attaches X-Process-Time-Ms response header."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
        REQUEST_COUNT.labels(
            method=request.method,
            path=request.url.path,
            status=str(response.status_code),
        ).inc()
        if request.url.path == "/v1/score":
            SCORING_LATENCY.observe(elapsed_ms)
        return response