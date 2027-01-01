import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Optional


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FeedbackStore:
    def __init__(self, database_path: Path, image_directory: Path):
        self.database_path = database_path
        self.image_directory = image_directory
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.image_directory.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS feedback_cases (
                    case_id TEXT PRIMARY KEY,
                    incident_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    backbone_version TEXT NOT NULL,
                    embedding_json TEXT,
                    label TEXT,
                    labelable INTEGER NOT NULL DEFAULT 0,
                    image_path TEXT,
                    image_deleted INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    labelled_at TEXT
                )
                """
            )
            connection.commit()

    def create_case(
        self,
        incident_id: str,
        model_id: str,
        model_version: str,
        embedding: Optional[list[float]],
        labelable: bool,
        image_bytes: Optional[bytes] = None,
    ) -> dict:
        case_id = str(uuid.uuid4())
        image_path = None
        if labelable:
            if image_bytes is None:
                raise ValueError("Labelable feedback case requires image bytes")
            filename = case_id
            image_path = self.image_directory / filename
            image_path.write_bytes(image_bytes)

        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO feedback_cases (
                    case_id, incident_id, model_id, model_version,
                    backbone_version, embedding_json, label, labelable,
                    image_path, image_deleted, created_at, labelled_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, 0, ?, NULL)
                """,
                (
                    case_id,
                    incident_id,
                    model_id,
                    model_version,
                    model_version,
                    json.dumps(embedding) if embedding is not None else None,
                    1 if labelable else 0,
                    str(image_path) if image_path is not None else None,
                    utc_now(),
                ),
            )
            connection.commit()
        return self.get_case(case_id)

    def get_case(self, case_id: str) -> Optional[dict]:
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM feedback_cases WHERE case_id = ?",
                (case_id,),
            ).fetchone()
        return self._serialize(row) if row else None

    def list_cases(self, limit: int = 100) -> list[dict]:
        with self._lock, closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT * FROM feedback_cases
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._serialize(row) for row in rows]

    def label_case(self, case_id: str, label: str) -> Optional[dict]:
        if not 1 <= len(label) <= 128:
            raise ValueError("Label must contain between 1 and 128 characters")
        with self._lock, closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM feedback_cases WHERE case_id = ?",
                (case_id,),
            ).fetchone()
            if row is None:
                connection.rollback()
                return None
            if not row["labelable"]:
                connection.rollback()
                raise ValueError("This flagged case is not labelable")
            if row["label"] is not None:
                connection.rollback()
                raise ValueError("This flagged case has already been labelled")
            image_path = Path(row["image_path"]) if row["image_path"] else None
            if image_path is not None and image_path.is_file():
                image_path.unlink()
            connection.execute(
                """
                UPDATE feedback_cases
                SET label = ?, labelled_at = ?, image_deleted = 1,
                    image_path = NULL
                WHERE case_id = ?
                """,
                (label, utc_now(), case_id),
            )
            connection.commit()
            row = connection.execute(
                "SELECT * FROM feedback_cases WHERE case_id = ?",
                (case_id,),
            ).fetchone()
        return self._serialize(row)

    @staticmethod
    def _serialize(row: sqlite3.Row) -> dict:
        return {
            "case_id": row["case_id"],
            "incident_id": row["incident_id"],
            "model_id": row["model_id"],
            "model_version": row["model_version"],
            "backbone_version": row["backbone_version"],
            "embedding": (
                json.loads(row["embedding_json"])
                if row["embedding_json"]
                else None
            ),
            "label": row["label"],
            "labelable": bool(row["labelable"]),
            "image_deleted": bool(row["image_deleted"]),
            "created_at": row["created_at"],
            "labelled_at": row["labelled_at"],
        }
