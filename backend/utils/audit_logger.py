"""
SQLite audit logger for inference requests.

Designed for future CloudWatch / centralized logging extension.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Optional

logger = logging.getLogger(__name__)

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "audit.db"


class AuditLogger:
    """Persist prediction audit records to SQLite."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or Path(__file__).resolve().parents[2] / "data" / "audit.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    filename TEXT,
                    user_id TEXT,
                    endpoint TEXT,
                    prediction TEXT
                )
                """
            )

    def log_prediction(
        self,
        filename: str,
        prediction: dict[str, Any],
        user_id: str = "anonymous",
        endpoint: str = "unknown",
    ) -> None:
        """
        Record an inference event.

        Args:
            filename: Uploaded file name.
            prediction: Serializable prediction payload.
            user_id: Caller identifier (header or auth subject).
            endpoint: API route name.
        """
        ts = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(prediction, default=str)
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO audit_log (timestamp, filename, user_id, endpoint, prediction) VALUES (?, ?, ?, ?, ?)",
                    (ts, filename, user_id, endpoint, payload),
                )
            logger.debug("Audit logged: %s | %s", endpoint, filename)
        except sqlite3.Error as exc:
            logger.error("Audit log failed: %s", exc)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch recent audit entries."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]
