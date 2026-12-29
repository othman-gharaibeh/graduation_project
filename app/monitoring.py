import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PredictionMonitor:
    def __init__(
        self,
        database_path: Path,
        window_size: int = 50,
        class_distribution_threshold: float = 0.3,
        confidence_drop_threshold: float = 0.15,
    ):
        if window_size < 2:
            raise ValueError("Monitoring window size must be at least 2")
        if not 0 <= class_distribution_threshold <= 1:
            raise ValueError("Class distribution threshold must be between 0 and 1")
        if not 0 <= confidence_drop_threshold <= 1:
            raise ValueError("Confidence drop threshold must be between 0 and 1")

        self.database_path = database_path
        self.window_size = window_size
        self.class_distribution_threshold = class_distribution_threshold
        self.confidence_drop_threshold = confidence_drop_threshold
        self._lock = Lock()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    probability_non_fractured REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    recorded_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_prediction_events_model_version
                ON prediction_events (model_version, event_id)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS monitoring_alert_state (
                    model_version TEXT PRIMARY KEY,
                    last_alert_at TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def record_prediction(
        self,
        model_version: str,
        predicted_class: str,
        confidence: float,
        probability_non_fractured: float,
        latency_ms: float,
    ) -> dict[str, Any]:
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO prediction_events (
                    model_version, predicted_class, confidence,
                    probability_non_fractured, latency_ms, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    model_version,
                    predicted_class,
                    confidence,
                    probability_non_fractured,
                    latency_ms,
                    _utc_now().isoformat(),
                ),
            )
            connection.commit()
            return self._snapshot(connection, model_version)

    def get_status(self, model_version: str) -> dict[str, Any]:
        with self._lock, closing(self._connect()) as connection:
            return self._snapshot(connection, model_version)

    def claim_drift_alert(self, model_version: str, cooldown_seconds: int) -> bool:
        if cooldown_seconds < 0:
            raise ValueError("Monitoring alert cooldown cannot be negative")
        now = _utc_now()
        with self._lock, closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT last_alert_at
                FROM monitoring_alert_state
                WHERE model_version = ?
                """,
                (model_version,),
            ).fetchone()
            if row is not None:
                last_alert = datetime.fromisoformat(row["last_alert_at"])
                if (now - last_alert).total_seconds() < cooldown_seconds:
                    connection.rollback()
                    return False

            connection.execute(
                """
                INSERT INTO monitoring_alert_state (model_version, last_alert_at)
                VALUES (?, ?)
                ON CONFLICT(model_version)
                DO UPDATE SET last_alert_at = excluded.last_alert_at
                """,
                (model_version, now.isoformat()),
            )
            connection.commit()
            return True

    def _snapshot(
        self,
        connection: sqlite3.Connection,
        model_version: str,
    ) -> dict[str, Any]:
        count = connection.execute(
            "SELECT COUNT(*) FROM prediction_events WHERE model_version = ?",
            (model_version,),
        ).fetchone()[0]
        baseline_rows = connection.execute(
            """
            SELECT predicted_class, confidence, latency_ms
            FROM prediction_events
            WHERE model_version = ?
            ORDER BY event_id
            LIMIT ?
            """,
            (model_version, self.window_size),
        ).fetchall()
        current_rows = []
        if count >= self.window_size * 2:
            current_rows = list(
                reversed(
                    connection.execute(
                        """
                        SELECT predicted_class, confidence, latency_ms
                        FROM prediction_events
                        WHERE model_version = ?
                        ORDER BY event_id DESC
                        LIMIT ?
                        """,
                        (model_version, self.window_size),
                    ).fetchall()
                )
            )

        baseline = self._summarize(baseline_rows)
        current = self._summarize(current_rows)
        class_distance = None
        confidence_drop = None
        drift_reasons = []
        if current_rows:
            labels = set(baseline["class_distribution"]) | set(
                current["class_distribution"]
            )
            class_distance = 0.5 * sum(
                abs(
                    baseline["class_distribution"].get(label, 0.0)
                    - current["class_distribution"].get(label, 0.0)
                )
                for label in labels
            )
            confidence_drop = max(
                0.0,
                baseline["mean_confidence"] - current["mean_confidence"],
            )
            if class_distance >= self.class_distribution_threshold:
                drift_reasons.append("predicted_class_distribution_shift")
            if confidence_drop >= self.confidence_drop_threshold:
                drift_reasons.append("mean_confidence_drop")

        status = (
            "warming_up"
            if count < self.window_size
            else "collecting_comparison_window"
            if count < self.window_size * 2
            else "monitoring"
        )
        last_alert = connection.execute(
            """
            SELECT last_alert_at
            FROM monitoring_alert_state
            WHERE model_version = ?
            """,
            (model_version,),
        ).fetchone()

        return {
            "status": status,
            "model_version": model_version,
            "prediction_count": count,
            "baseline_size": len(baseline_rows),
            "comparison_window_size": len(current_rows),
            "window_size": self.window_size,
            "baseline": baseline,
            "current_window": current,
            "class_distribution_distance": class_distance,
            "confidence_drop": confidence_drop,
            "drift_detected": bool(drift_reasons),
            "drift_reasons": drift_reasons,
            "thresholds": {
                "class_distribution_distance": self.class_distribution_threshold,
                "confidence_drop": self.confidence_drop_threshold,
            },
            "last_drift_alert_at": last_alert["last_alert_at"] if last_alert else None,
        }

    @staticmethod
    def _summarize(rows: list[sqlite3.Row]) -> dict[str, Any]:
        if not rows:
            return {
                "class_distribution": {},
                "mean_confidence": None,
                "mean_latency_ms": None,
            }

        counts = Counter(row["predicted_class"] for row in rows)
        return {
            "class_distribution": {
                label: count / len(rows) for label, count in sorted(counts.items())
            },
            "mean_confidence": sum(row["confidence"] for row in rows) / len(rows),
            "mean_latency_ms": sum(row["latency_ms"] for row in rows) / len(rows),
        }
