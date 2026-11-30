"""Structured logging configuration with correlation ID tracking."""

from __future__ import annotations

import uuid
import logging
import sys
from contextvars import ContextVar
from typing import Optional

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

# Context variable for request correlation
correlation_id_var: ContextVar[Optional[str]] = ContextVar("correlation_id", default=None)


class CorrelationIdFilter(logging.Filter):
    """Inject correlation_id into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = correlation_id_var.get() or "no-correlation"
        return True


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Assign a unique correlation ID to every incoming request."""

    async def dispatch(self, request: Request, call_next):
        # Use incoming header or generate new UUID
        cid = request.headers.get("X-Correlation-ID") or str(uuid.uuid4())[:12]
        correlation_id_var.set(cid)

        response = await call_next(request)
        response.headers["X-Correlation-ID"] = cid
        return response


def setup_logging(level: str = "INFO") -> None:
    """Configure structured logging for the application."""
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Structured format with correlation ID
    formatter = logging.Formatter(
        fmt=(
            "%(asctime)s | %(levelname)-8s | %(correlation_id)s | "
            "%(name)s | %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(CorrelationIdFilter())
    root_logger.addHandler(handler)

    # Suppress noisy third-party loggers
    for noisy in ("uvicorn.access", "httpcore", "httpx", "watchfiles"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
