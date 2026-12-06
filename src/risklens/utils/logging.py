from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

class JSONFormatter(logging.Formatter):
    """Structured JSON log formatter for production observability."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key in ("transaction_id", "latency_ms", "action", "model_vision", "degraded"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, default=str)

def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a configured structured logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handlers = logging.StreamHandler(sys.stdout)
        handlers.setFormatter(JSONFormatter())
        logger.addHandler(handlers)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    return logger