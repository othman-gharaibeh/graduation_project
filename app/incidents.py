import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional

from app.config import DEFAULT_MODEL_ID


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
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS incidents (
                        incident_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        alert_payload TEXT NOT NULL,
                        state TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        model_id TEXT NOT NULL DEFAULT '{DEFAULT_MODEL_ID}',
                        fingerprint TEXT,
                        starts_at TEXT
                    )
                    """
                )
                columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(incidents)")
                }
                if "model_id" not in columns:
                    connection.execute(
                        "ALTER TABLE incidents ADD COLUMN model_id TEXT "
                        f"NOT NULL DEFAULT '{DEFAULT_MODEL_ID}'"
                    )
                if "fingerprint" not in columns:
                    connection.execute(
                        "ALTER TABLE incidents ADD COLUMN fingerprint TEXT"
                    )
                if "starts_at" not in columns:
                    connection.execute(
                        "ALTER TABLE incidents ADD COLUMN starts_at TEXT"
                    )
                connection.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_incidents_dedup
                    ON incidents (fingerprint, starts_at)
                    WHERE fingerprint IS NOT NULL AND starts_at IS NOT NULL
                    """
                )

                rows = connection.execute(
                    "SELECT incident_id, alert_payload, state, model_id FROM incidents"
                ).fetchall()
                for row in rows:
                    model_id = row["model_id"] or DEFAULT_MODEL_ID
                    payload = json.loads(row["alert_payload"])
                    state = json.loads(row["state"])
                    if not isinstance(payload, dict) or not isinstance(state, dict):
                        raise ValueError(
                            f"Incident '{row['incident_id']}' has invalid stored JSON"
                        )
                    labels = payload.setdefault("labels", {})
                    if not isinstance(labels, dict):
                        raise ValueError(
                            f"Incident '{row['incident_id']}' has invalid alert labels"
                        )
                    labels.setdefault("model_id", model_id)
                    state.setdefault("model_id", model_id)
                    connection.execute(
                        """
                        UPDATE incidents
                        SET model_id = ?, alert_payload = ?, state = ?
                        WHERE incident_id = ?
                        """,
                        (
                            model_id,
                            json.dumps(payload),
                            json.dumps(state),
                            row["incident_id"],
                        ),
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def create(
        self,
        incident_id: str,
        payload: Dict[str, Any],
        state: Optional[Dict[str, Any]] = None,
        model_id: str = DEFAULT_MODEL_ID,
        fingerprint: Optional[str] = None,
        starts_at: Optional[str] = None,
    ) -> None:
        now = utc_now()
        stored_payload = dict(payload)
        labels = stored_payload.setdefault("labels", {})
        if not isinstance(labels, dict):
            raise ValueError("Alert labels must be an object")
        labels.setdefault("model_id", model_id)
        stored_state = dict(state or {})
        stored_state.setdefault("model_id", model_id)
        dedup_fp = fingerprint if isinstance(fingerprint, str) and fingerprint else None
        dedup_start = starts_at if isinstance(starts_at, str) and starts_at else None
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO incidents (
                    incident_id, status, alert_payload, state, created_at, updated_at,
                    model_id, fingerprint, starts_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    incident_id,
                    "processing",
                    json.dumps(stored_payload),
                    json.dumps(stored_state),
                    now,
                    now,
                    model_id,
                    dedup_fp,
                    dedup_start,
                ),
            )
            connection.commit()

    def get_by_dedup_key(
        self,
        fingerprint: str,
        starts_at: str,
    ) -> Optional[Dict[str, Any]]:
        if not fingerprint or not starts_at:
            return None
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT * FROM incidents
                WHERE fingerprint = ? AND starts_at = ?
                LIMIT 1
                """,
                (fingerprint, starts_at),
            ).fetchone()
        return self._serialize(row) if row else None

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

    def get_low_confidence_for_window(
        self,
        model_id: str,
        window_start: str,
    ) -> Optional[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT * FROM incidents
                WHERE model_id = ?
                  AND created_at >= ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (
                    model_id,
                    window_start,
                ),
            ).fetchone()
            if row is None:
                return None
            incident = self._serialize(row)
        payload = incident["alert_payload"]
        labels = payload.get("labels", {}) if isinstance(payload, dict) else {}
        if (
            isinstance(labels, dict)
            and labels.get("alertname") == "low_image_confidence"
        ):
            return incident
        return None

    @staticmethod
    def _serialize(row: sqlite3.Row) -> Dict[str, Any]:
        model_id = row["model_id"] or DEFAULT_MODEL_ID
        state = json.loads(row["state"])
        state.setdefault("model_id", model_id)
        return {
            "incident_id": row["incident_id"],
            "model_id": model_id,
            "status": row["status"],
            "alert_payload": json.loads(row["alert_payload"]),
            "state": state,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
