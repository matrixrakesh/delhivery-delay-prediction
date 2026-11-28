"""Structured logging utilities supporting JSON and human-readable text output."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class TextLogFormatter(logging.Formatter):
    """Formats log records as concise readable lines with optional structured context."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        base = f"{timestamp} | {record.levelname:<8} | {record.name} | {record.getMessage()}"
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict) and extra_fields:
            context = " ".join(f"{k}={v}" for k, v in extra_fields.items())
            base = f"{base} | {context}"
        if record.exc_info:
            base = f"{base}\n{self.formatException(record.exc_info)}"
        return base


def configure_logging(level: str = "INFO", log_format: str = "text") -> None:
    """Configure root logger handlers and formatting idempotently.

    Args:
        level: Standard Python logging level name (e.g. ``INFO``, ``DEBUG``).
        log_format: Output format, either ``json`` or ``text``.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger("delhivery_delay")
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()
    root_logger.propagate = False

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(numeric_level)
    formatter: logging.Formatter = (
        JsonLogFormatter() if log_format.lower() == "json" else TextLogFormatter()
    )
    handler.setFormatter(formatter)
    root_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced child logger under ``delhivery_delay``.

    Args:
        name: Module or component name.
    """
    if name.startswith("delhivery_delay"):
        return logging.getLogger(name)
    return logging.getLogger(f"delhivery_delay.{name}")
