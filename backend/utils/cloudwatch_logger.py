"""
AWS CloudWatch logging helper for API latency and inference metrics.
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Generator, Optional

logger = logging.getLogger(__name__)

_CLOUDWATCH_ENABLED = os.getenv("ENABLE_CLOUDWATCH", "false").lower() == "true"
_LOG_GROUP = os.getenv("CLOUDWATCH_LOG_GROUP", "/medical-diagnosis-ai/api")
_LOG_STREAM = os.getenv("CLOUDWATCH_LOG_STREAM", "inference")


class CloudWatchLogger:
    """
    Optional CloudWatch Logs client.

    Falls back to standard Python logging when boto3 or credentials are unavailable.
    """

    def __init__(self, enabled: Optional[bool] = None) -> None:
        self.enabled = _CLOUDWATCH_ENABLED if enabled is None else enabled
        self._client = None
        if self.enabled:
            try:
                import boto3

                self._client = boto3.client("logs", region_name=os.getenv("AWS_REGION", "us-east-1"))
                logger.info("CloudWatch logging enabled: %s", _LOG_GROUP)
            except Exception as exc:
                logger.warning("CloudWatch unavailable, using local logs: %s", exc)
                self.enabled = False

    def log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        message = json.dumps({"event": event_type, **payload}, default=str)
        logger.info("cloudwatch | %s", message)
        if not self.enabled or self._client is None:
            return
        try:
            self._client.put_log_events(
                logGroupName=_LOG_GROUP,
                logStreamName=_LOG_STREAM,
                logEvents=[{"timestamp": int(time.time() * 1000), "message": message}],
            )
        except Exception as exc:
            logger.warning("CloudWatch put_log_events failed: %s", exc)

    def log_inference(self, endpoint: str, latency_ms: float, meta: dict[str, Any]) -> None:
        self.log_event(
            "inference",
            {"endpoint": endpoint, "latency_ms": latency_ms, **meta},
        )

    def log_api_latency(self, path: str, method: str, status_code: int, latency_ms: float) -> None:
        self.log_event(
            "api_latency",
            {"path": path, "method": method, "status_code": status_code, "latency_ms": latency_ms},
        )


@contextmanager
def timed_inference(cloudwatch: CloudWatchLogger, endpoint: str, **meta: Any) -> Generator[None, None, None]:
    """Context manager that logs inference duration to CloudWatch."""
    start = time.perf_counter()
    try:
        yield
    finally:
        latency_ms = (time.perf_counter() - start) * 1000.0
        cloudwatch.log_inference(endpoint, latency_ms, meta)
