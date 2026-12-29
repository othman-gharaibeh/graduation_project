import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IncidentStore:
    def __init__(self, database_path: Path):
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    alert_payload TEXT NOT NULL,
                    state TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def create(
        self,
        incident_id: str,
        payload: Dict[str, Any],
        state: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = utc_now()
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO incidents (
                    incident_id, status, alert_payload, state, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    incident_id,
                    "processing",
                    json.dumps(payload),
                    json.dumps(state or {}),
                    now,
                    now,
                ),
            )
            connection.commit()

    def update(
        self,
        incident_id: str,
        status: str,
        state: Optional[Dict[str, Any]] = None,
    ) -> bool:
        now = utc_now()
        with self._lock, closing(self._connect()) as connection:
            if state is None:
                cursor = connection.execute(
                    """
                    UPDATE incidents
                    SET status = ?, updated_at = ?
                    WHERE incident_id = ?
                    """,
                    (status, now, incident_id),
                )
            else:
                cursor = connection.execute(
                    """
                    UPDATE incidents
                    SET status = ?, state = ?, updated_at = ?
                    WHERE incident_id = ?
                    """,
                    (status, json.dumps(state), now, incident_id),
                )
            connection.commit()
            return cursor.rowcount == 1

    def claim_approval(self, incident_id: str) -> bool:
        with self._lock, closing(self._connect()) as connection:
            cursor = connection.execute(
                """
                UPDATE incidents
                SET status = ?, updated_at = ?
                WHERE incident_id = ? AND status = ?
                """,
                ("approved", utc_now(), incident_id, "awaiting_approval"),
            )
            connection.commit()
            return cursor.rowcount == 1

    def claim_rejection(self, incident_id: str) -> bool:
        with self._lock, closing(self._connect()) as connection:
            cursor = connection.execute(
                """
                UPDATE incidents
                SET status = ?, updated_at = ?
                WHERE incident_id = ? AND status = ?
                """,
                ("rejected", utc_now(), incident_id, "awaiting_approval"),
            )
            connection.commit()
            return cursor.rowcount == 1

    def get(self, incident_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM incidents WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()
        return self._serialize(row) if row else None

    def list_all(self, limit: int = 100) -> list[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT * FROM incidents
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._serialize(row) for row in rows]

    def list_by_status(self, statuses: tuple[str, ...]) -> list[Dict[str, Any]]:
        if not statuses:
            return []
        placeholders = ", ".join("?" for _ in statuses)
        with self._lock, closing(self._connect()) as connection:
            rows = connection.execute(
                f"SELECT * FROM incidents WHERE status IN ({placeholders})",
                statuses,
            ).fetchall()
        return [self._serialize(row) for row in rows]

    @staticmethod
    def _serialize(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "incident_id": row["incident_id"],
            "status": row["status"],
            "alert_payload": json.loads(row["alert_payload"]),
            "state": json.loads(row["state"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
