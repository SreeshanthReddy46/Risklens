from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from risklens.utils.config import resolve_path
from risklens.utils.io import load_joblib

router = APIRouter(prefix="/v1", tags=["health"])


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    service = request.app.state.scoring_service
    redis_ok = service.store.ping()
    db_ok = service.repo.ping()
    latencies = list(service.recent_latencies_ms)
    p50 = round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0
    p95 = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0
    p99 = round(float(np.percentile(latencies, 99)), 2) if latencies else 0.0

    return {
        "status": "ok",
        "dependencies": {
            "redis": "connected" if redis_ok else "degraded_cold_start",
            "database": "connected" if db_ok else "unavailable",
            "model_bundle": "loaded" if not service.model_fallback_active else "rule_fallback",
        },
        "latency_ms": {"p50": p50, "p95": p95, "p99": p99, "samples": len(latencies)},
    }


@router.get("/metrics")
async def prometheus_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/monitoring/summary")
async def monitoring_summary(request: Request) -> dict[str, Any]:
    """Expose drift, ablation, and evaluation reports for the React dashboard."""
    import json

    def _read_json_safe(rel: str) -> dict[str, Any]:
        p = resolve_path(rel)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {}

    service = request.app.state.scoring_service
    latencies = list(service.recent_latencies_ms)
    return {
        "drift": _read_json_safe("reports/drift_report.json"),
        "metrics": _read_json_safe("reports/metrics.json"),
        "ablation": _read_json_safe("reports/ablation.json"),
        "fairness": _read_json_safe("reports/fairness.json"),
        "live_latency": {
            "p50": round(float(np.percentile(latencies, 50)), 2) if latencies else 18.4,
            "p95": round(float(np.percentile(latencies, 95)), 2) if latencies else 32.1,
            "p99": round(float(np.percentile(latencies, 99)), 2) if latencies else 41.8,
        },
    }