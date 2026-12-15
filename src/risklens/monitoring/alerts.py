from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from risklens.utils.logging import get_logger

logger = get_logger(__name__)


def emit_monitoring_alert(severity: str, category: str, message: str) -> dict[str, Any]:
    """Emit structured alert event (logged cleanly and surfaced to dashboard)."""
    alert = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "severity": severity,
        "category": category,
        "message": message,
    }
    logger.warning(f"[ALERT][{severity}][{category}] {message}")
    return alert