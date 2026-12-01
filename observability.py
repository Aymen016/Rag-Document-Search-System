"""
Structured logging and request IDs.

Every log line is one JSON object (set LOG_FORMAT=text for plain lines), and
carries the current request ID so one /chat call can be followed through
retrieval, rerank and generation. Nothing here needs a logging service.
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import sys
import uuid

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

LOGGER_NAME = "rag"


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "event": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, default=str)


class _TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields = " ".join(f"{k}={v}" for k, v in getattr(record, "fields", {}).items())
        return f"{self.formatTime(record, '%H:%M:%S')} {record.levelname} [{request_id_var.get()}] {record.getMessage()} {fields}".rstrip()


def configure_logging() -> None:
    """Idempotent. Safe to call from app startup and from scripts."""
    logger = logging.getLogger(LOGGER_NAME)
    if getattr(logger, "_configured", False):
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        _TextFormatter() if os.getenv("LOG_FORMAT", "json").lower() == "text" else JsonFormatter()
    )
    logger.addHandler(handler)
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    logger.propagate = False
    logger._configured = True  # type: ignore[attr-defined]


def log_event(event: str, level: int = logging.INFO, **fields) -> None:
    logging.getLogger(LOGGER_NAME).log(level, event, extra={"fields": fields})
