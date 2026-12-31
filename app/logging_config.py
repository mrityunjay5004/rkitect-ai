"""Structured application logging without exposing secrets or prompts."""

import json
import logging
from datetime import datetime, timezone
from typing import Any


class SafeJsonFormatter(logging.Formatter):
    """Format log records as single-line JSON for container and cloud log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("run_id", "agent_name", "status", "latency_ms", "tool_name", "error_code"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with SafeJsonFormatter."""
    root = logging.getLogger("rkitect")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(SafeJsonFormatter())
        root.addHandler(handler)
    root.propagate = False


def get_logger(name: str = "rkitect") -> logging.Logger:
    """Return a child logger under the rkitect namespace."""
    return logging.getLogger(name)
