import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from app.config import DEFAULT_MODEL_ID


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
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS prediction_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        model_version TEXT NOT NULL,
                        predicted_class TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        probability_non_fractured REAL NOT NULL,
                        latency_ms REAL NOT NULL,
                        recorded_at TEXT NOT NULL,
                        model_id TEXT NOT NULL DEFAULT '{DEFAULT_MODEL_ID}',
                        probabilities_json TEXT NOT NULL DEFAULT '{{}}'
                    )
                    """
                )
                columns = {
                    row["name"]
                    for row in connection.execute(
                        "PRAGMA table_info(prediction_events)"
                    )
                }
                if "model_id" not in columns:
                    connection.execute(
                        "ALTER TABLE prediction_events ADD COLUMN model_id TEXT "
                        f"NOT NULL DEFAULT '{DEFAULT_MODEL_ID}'"
                    )
                if "probabilities_json" not in columns:
                    connection.execute(
                        "ALTER TABLE prediction_events ADD COLUMN "
                        "probabilities_json TEXT NOT NULL DEFAULT '{}'"
                    )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_prediction_events_model_identity
                    ON prediction_events (model_id, model_version, event_id)
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS embedding_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        model_id TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        embedding_json TEXT NOT NULL,
                        recorded_at TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_embedding_events_identity
                    ON embedding_events (model_id, model_version, event_id)
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS reference_embeddings (
                        model_id TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        embedding_json TEXT NOT NULL,
                        PRIMARY KEY (model_id, model_version)
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS embedding_drift_state (
                        model_id TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        consecutive_windows INTEGER NOT NULL DEFAULT 0,
                        clean_auc_threshold REAL,
                        last_drift_auc REAL,
                        PRIMARY KEY (model_id, model_version)
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS quality_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        model_id TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        brightness REAL NOT NULL,
                        sharpness REAL NOT NULL,
                        recorded_at TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_quality_events_identity
                    ON quality_events (model_id, model_version, event_id)
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS quality_drift_state (
                        model_id TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        brightness_mean REAL,
                        brightness_std REAL,
                        sharpness_mean REAL,
                        sharpness_std REAL,
                        PRIMARY KEY (model_id, model_version)
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS monitoring_alert_state (
                        model_id TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        last_alert_at TEXT NOT NULL,
                        PRIMARY KEY (model_id, model_version)
                    )
                    """
                )
                self._migrate_alert_state(connection)
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    @staticmethod
    def _migrate_alert_state(connection: sqlite3.Connection) -> None:
        columns = {
            row["name"]: row["pk"]
            for row in connection.execute(
                "PRAGMA table_info(monitoring_alert_state)"
            )
        }
        primary_key = {name for name, position in columns.items() if position}
        if primary_key == {"model_id", "model_version"}:
            return

        rows = connection.execute("SELECT * FROM monitoring_alert_state").fetchall()
        connection.execute(
            """
            CREATE TABLE monitoring_alert_state_migrating (
                model_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                last_alert_at TEXT NOT NULL,
                PRIMARY KEY (model_id, model_version)
            )
            """
        )
        for row in rows:
            model_id = (
                row["model_id"]
                if "model_id" in row.keys() and row["model_id"]
                else DEFAULT_MODEL_ID
            )
            connection.execute(
                """
                INSERT INTO monitoring_alert_state_migrating
                    (model_id, model_version, last_alert_at)
                VALUES (?, ?, ?)
                """,
                (model_id, row["model_version"], row["last_alert_at"]),
            )
        connection.execute("DROP TABLE monitoring_alert_state")
        connection.execute(
            "ALTER TABLE monitoring_alert_state_migrating "
            "RENAME TO monitoring_alert_state"
        )

    def record_prediction(
        self,
        model_version: str,
        predicted_class: str,
        confidence: float,
        probability_non_fractured: float,
        latency_ms: float,
        model_id: str = DEFAULT_MODEL_ID,
        window_size: int | None = None,
        class_distribution_threshold: float | None = None,
        confidence_drop_threshold: float | None = None,
        probabilities: dict[str, float] | None = None,
        embedding: list[float] | None = None,
        image_quality: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        effective_window_size = self.window_size if window_size is None else window_size
        self._validate_parameters(
            effective_window_size,
            class_distribution_threshold
            if class_distribution_threshold is not None
            else self.class_distribution_threshold,
            confidence_drop_threshold
            if confidence_drop_threshold is not None
            else self.confidence_drop_threshold,
        )
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO prediction_events (
                    model_version, predicted_class, confidence,
                    probability_non_fractured, latency_ms, recorded_at, model_id,
                    probabilities_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_version,
                    predicted_class,
                    confidence,
                    probability_non_fractured,
                    latency_ms,
                    _utc_now().isoformat(),
                    model_id,
                    json.dumps(probabilities or {}),
                ),
            )
            if embedding is not None:
                if not embedding or not all(
                    isinstance(value, (int, float)) and
                    value == value and
                    abs(float(value)) != float("inf")
                    for value in embedding
                ):
                    raise ValueError("Embedding must contain finite numeric values")
                connection.execute(
                    """
                    INSERT INTO embedding_events (
                        model_id, model_version, embedding_json, recorded_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        model_id,
                        model_version,
                        json.dumps([float(value) for value in embedding]),
                        _utc_now().isoformat(),
                    ),
                )
            if image_quality is not None:
                brightness = float(image_quality["brightness"])
                sharpness = float(image_quality["sharpness"])
                if not all(
                    value == value and abs(value) != float("inf")
                    for value in (brightness, sharpness)
                ):
                    raise ValueError("Image-quality values must be finite")
                connection.execute(
                    """
                    INSERT INTO quality_events (
                        model_id, model_version, brightness, sharpness, recorded_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        model_id,
                        model_version,
                        brightness,
                        sharpness,
                        _utc_now().isoformat(),
                    ),
                )
            connection.commit()
            return self._snapshot(
                connection,
                model_version,
                model_id,
                effective_window_size,
                class_distribution_threshold,
                confidence_drop_threshold,
            )

    def get_status(
        self,
        model_version: str,
        model_id: str = DEFAULT_MODEL_ID,
        window_size: int | None = None,
        class_distribution_threshold: float | None = None,
        confidence_drop_threshold: float | None = None,
    ) -> dict[str, Any]:
        effective_window_size = self.window_size if window_size is None else window_size
        self._validate_parameters(
            effective_window_size,
            class_distribution_threshold
            if class_distribution_threshold is not None
            else self.class_distribution_threshold,
            confidence_drop_threshold
            if confidence_drop_threshold is not None
            else self.confidence_drop_threshold,
        )
        with self._lock, closing(self._connect()) as connection:
            return self._snapshot(
                connection,
                model_version,
                model_id,
                effective_window_size,
                class_distribution_threshold,
                confidence_drop_threshold,
            )

    def set_reference_embeddings(
        self,
        model_id: str,
        model_version: str,
        embeddings: list[list[float]],
    ) -> dict[str, Any]:
        if len(embeddings) < 10:
            raise ValueError("Approved reference set needs at least 10 embeddings")
        serialized = []
        dimension = len(embeddings[0])
        if dimension == 0:
            raise ValueError("Embeddings cannot be empty")
        for embedding in embeddings:
            if len(embedding) != dimension:
                raise ValueError("Reference embeddings must share one dimension")
            if not all(
                isinstance(value, (int, float))
                and value == value
                and abs(float(value)) != float("inf")
                for value in embedding
            ):
                raise ValueError("Reference embeddings must contain finite values")
            serialized.append([float(value) for value in embedding])

        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO reference_embeddings (
                    model_id, model_version, embedding_json
                ) VALUES (?, ?, ?)
                ON CONFLICT(model_id, model_version)
                DO UPDATE SET embedding_json = excluded.embedding_json
                """,
                (model_id, model_version, json.dumps(serialized)),
            )
            threshold = self._clean_vs_clean_auc_threshold(serialized)
            connection.execute(
                """
                INSERT INTO embedding_drift_state (
                    model_id, model_version, consecutive_windows,
                    clean_auc_threshold, last_drift_auc
                ) VALUES (?, ?, 0, ?, NULL)
                ON CONFLICT(model_id, model_version)
                DO UPDATE SET
                    consecutive_windows = 0,
                    clean_auc_threshold = excluded.clean_auc_threshold,
                    last_drift_auc = NULL
                """,
                (model_id, model_version, threshold),
            )
            connection.commit()
        return {
            "model_id": model_id,
            "model_version": model_version,
            "reference_embedding_count": len(serialized),
            "embedding_dimension": dimension,
            "clean_auc_threshold": threshold,
        }

    @staticmethod
    def _clean_vs_clean_auc_threshold(
        reference_embeddings: list[list[float]],
    ) -> float:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score

        values = np.asarray(reference_embeddings, dtype=float)
        if len(values) < 20:
            raise ValueError("Clean-vs-clean calibration needs at least 20 embeddings")
        clean_scores = []
        rng = np.random.default_rng(42)
        for _ in range(20):
            permutation = rng.permutation(len(values))
            split_at = len(values) // 2
            combined = np.vstack(
                (
                    values[permutation[:split_at]],
                    values[permutation[split_at:]],
                )
            )
            labels = np.concatenate(
                (
                    np.zeros(split_at, dtype=int),
                    np.ones(len(values) - split_at, dtype=int),
                )
            )
            splitter = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42,
            )
            scores = cross_val_score(
                LogisticRegression(max_iter=1000),
                combined,
                labels,
                cv=splitter,
                scoring="roc_auc",
            )
            clean_scores.extend(scores.tolist())
        if not clean_scores:
            return 0.5
        mean = float(np.mean(clean_scores))
        std = float(np.std(clean_scores))
        return min(1.0, max(0.5, mean + 2.0 * std))

    def score_embedding_drift(
        self,
        model_id: str,
        model_version: str,
        recent_embeddings: list[list[float]],
        consecutive_windows_required: int = 2,
    ) -> dict[str, Any]:
        if consecutive_windows_required < 1:
            raise ValueError("consecutive_windows_required must be at least 1")
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT embedding_json
                FROM reference_embeddings
                WHERE model_id = ? AND model_version = ?
                """,
                (model_id, model_version),
            ).fetchone()
            if row is None:
                return {
                    "model_id": model_id,
                    "model_version": model_version,
                    "drift_detected": False,
                    "drift_auc": None,
                    "clean_auc_threshold": None,
                    "consecutive_windows": 0,
                    "status": "reference_not_approved",
                }
            reference = json.loads(row["embedding_json"])
            if len(reference) < 10 or len(recent_embeddings) < 10:
                return {
                    "model_id": model_id,
                    "model_version": model_version,
                    "drift_detected": False,
                    "drift_auc": None,
                    "clean_auc_threshold": None,
                    "consecutive_windows": 0,
                    "status": "collecting_embeddings",
                }
            drift_auc = self._reference_vs_recent_auc(reference, recent_embeddings)
            state_row = connection.execute(
                """
                SELECT consecutive_windows, clean_auc_threshold
                FROM embedding_drift_state
                WHERE model_id = ? AND model_version = ?
                """,
                (model_id, model_version),
            ).fetchone()
            threshold = (
                float(state_row["clean_auc_threshold"])
                if state_row and state_row["clean_auc_threshold"] is not None
                else 0.5
            )
            consecutive = (
                int(state_row["consecutive_windows"])
                if state_row
                else 0
            )
            if drift_auc >= threshold:
                consecutive += 1
            else:
                consecutive = 0
            drift_detected = consecutive >= consecutive_windows_required
            connection.execute(
                """
                INSERT INTO embedding_drift_state (
                    model_id, model_version, consecutive_windows,
                    clean_auc_threshold, last_drift_auc
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(model_id, model_version)
                DO UPDATE SET
                    consecutive_windows = excluded.consecutive_windows,
                    clean_auc_threshold = excluded.clean_auc_threshold,
                    last_drift_auc = excluded.last_drift_auc
                """,
                (
                    model_id,
                    model_version,
                    consecutive,
                    threshold,
                    drift_auc,
                ),
            )
            connection.commit()
            return {
                "model_id": model_id,
                "model_version": model_version,
                "drift_detected": drift_detected,
                "drift_auc": drift_auc,
                "clean_auc_threshold": threshold,
                "consecutive_windows": consecutive,
                "status": "drift_detected" if drift_detected else "monitoring",
            }

    def get_recent_embeddings(
        self,
        model_id: str,
        model_version: str,
        limit: int,
    ) -> list[list[float]]:
        with self._lock, closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT embedding_json
                FROM embedding_events
                WHERE model_id = ? AND model_version = ?
                ORDER BY event_id DESC
                LIMIT ?
                """,
                (model_id, model_version, limit),
            ).fetchall()
        embeddings = []
        for row in rows:
            embedding = json.loads(row["embedding_json"])
            if isinstance(embedding, list):
                embeddings.append(embedding)
        return list(reversed(embeddings))

    def set_reference_quality(
        self,
        model_id: str,
        model_version: str,
        quality_samples: list[dict[str, float]],
    ) -> dict[str, Any]:
        if len(quality_samples) < 200:
            raise ValueError("Reference quality set needs at least 200 samples")
        brightness = [
            float(sample["brightness"]) for sample in quality_samples
        ]
        sharpness = [
            float(sample["sharpness"]) for sample in quality_samples
        ]
        brightness_mean = sum(brightness) / len(brightness)
        sharpness_mean = sum(sharpness) / len(sharpness)
        brightness_std = (
            sum((value - brightness_mean) ** 2 for value in brightness)
            / len(brightness)
        ) ** 0.5
        sharpness_std = (
            sum((value - sharpness_mean) ** 2 for value in sharpness)
            / len(sharpness)
        ) ** 0.5
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO quality_drift_state (
                    model_id, model_version,
                    brightness_mean, brightness_std,
                    sharpness_mean, sharpness_std
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id, model_version)
                DO UPDATE SET
                    brightness_mean = excluded.brightness_mean,
                    brightness_std = excluded.brightness_std,
                    sharpness_mean = excluded.sharpness_mean,
                    sharpness_std = excluded.sharpness_std
                """,
                (
                    model_id,
                    model_version,
                    brightness_mean,
                    max(brightness_std, 1e-6),
                    sharpness_mean,
                    max(sharpness_std, 1e-6),
                ),
            )
            connection.commit()
        return {
            "model_id": model_id,
            "model_version": model_version,
            "brightness_mean": brightness_mean,
            "brightness_std": max(brightness_std, 1e-6),
            "sharpness_mean": sharpness_mean,
            "sharpness_std": max(sharpness_std, 1e-6),
        }

    def score_quality_drift(
        self,
        model_id: str,
        model_version: str,
        quality_window: dict[str, float],
    ) -> dict[str, Any]:
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT brightness_mean, brightness_std,
                       sharpness_mean, sharpness_std
                FROM quality_drift_state
                WHERE model_id = ? AND model_version = ?
                """,
                (model_id, model_version),
            ).fetchone()
        if row is None:
            return {
                "drift_detected": False,
                "status": "reference_not_approved",
            }
        brightness_z = abs(
            (float(quality_window["brightness"]) - float(row["brightness_mean"]))
            / float(row["brightness_std"])
        )
        sharpness_z = (
            (float(row["sharpness_mean"]) - float(quality_window["sharpness"]))
            / float(row["sharpness_std"])
        )
        return {
            "brightness_z": brightness_z,
            "sharpness_z": sharpness_z,
            "drift_detected": brightness_z >= 3.0 or sharpness_z >= 3.0,
        }

    @staticmethod
    def _reference_vs_recent_auc(
        reference_embeddings: list[list[float]],
        recent_embeddings: list[list[float]],
    ) -> float:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        reference = np.asarray(reference_embeddings, dtype=float)
        recent = np.asarray(recent_embeddings, dtype=float)
        if reference.shape[1:] != recent.shape[1:]:
            raise ValueError("Reference and recent embedding dimensions differ")
        combined = np.vstack((reference, recent))
        labels = np.concatenate(
            (
                np.zeros(len(reference), dtype=int),
                np.ones(len(recent), dtype=int),
            )
        )
        folds = min(5, len(reference), len(recent))
        if folds < 2:
            raise ValueError("Drift scoring needs at least two samples per class")
        scores = cross_val_score(
            LogisticRegression(max_iter=1000),
            combined,
            labels,
            cv=folds,
            scoring="roc_auc",
        )
        return float(np.mean(scores))

    def claim_drift_alert(
        self,
        model_version: str,
        cooldown_seconds: int,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> bool:
        if cooldown_seconds < 0:
            raise ValueError("Monitoring alert cooldown cannot be negative")
        now = _utc_now()
        with self._lock, closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT last_alert_at
                FROM monitoring_alert_state
                WHERE model_id = ? AND model_version = ?
                """,
                (model_id, model_version),
            ).fetchone()
            if row is not None:
                last_alert = datetime.fromisoformat(row["last_alert_at"])
                if (now - last_alert).total_seconds() < cooldown_seconds:
                    connection.rollback()
                    return False

            connection.execute(
                """
                INSERT INTO monitoring_alert_state
                    (model_id, model_version, last_alert_at)
                VALUES (?, ?, ?)
                ON CONFLICT(model_id, model_version)
                DO UPDATE SET last_alert_at = excluded.last_alert_at
                """,
                (model_id, model_version, now.isoformat()),
            )
            connection.commit()
            return True

    def _snapshot(
        self,
        connection: sqlite3.Connection,
        model_version: str,
        model_id: str,
        window_size: int,
        class_distribution_threshold: float | None,
        confidence_drop_threshold: float | None,
    ) -> dict[str, Any]:
        count = connection.execute(
            """
            SELECT COUNT(*) FROM prediction_events
            WHERE model_id = ? AND model_version = ?
            """,
            (model_id, model_version),
        ).fetchone()[0]
        baseline_rows = connection.execute(
            """
            SELECT predicted_class, confidence, latency_ms
            FROM prediction_events
            WHERE model_id = ? AND model_version = ?
            ORDER BY event_id
            LIMIT ?
            """,
            (model_id, model_version, window_size),
        ).fetchall()
        current_rows = []
        if count >= window_size * 2:
            current_rows = list(
                reversed(
                    connection.execute(
                        """
                        SELECT predicted_class, confidence, latency_ms
                        FROM prediction_events
                        WHERE model_id = ? AND model_version = ?
                        ORDER BY event_id DESC
                        LIMIT ?
                        """,
                        (model_id, model_version, window_size),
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
            effective_class_threshold = (
                class_distribution_threshold
                if class_distribution_threshold is not None
                else self.class_distribution_threshold
            )
            effective_confidence_threshold = (
                confidence_drop_threshold
                if confidence_drop_threshold is not None
                else self.confidence_drop_threshold
            )
            if class_distance >= effective_class_threshold:
                drift_reasons.append("predicted_class_distribution_shift")
            if confidence_drop >= effective_confidence_threshold:
                drift_reasons.append("mean_confidence_drop")

        status = (
            "warming_up"
            if count < window_size
            else "collecting_comparison_window"
            if count < window_size * 2
            else "monitoring"
        )
        last_alert = connection.execute(
            """
            SELECT last_alert_at
            FROM monitoring_alert_state
            WHERE model_id = ? AND model_version = ?
            """,
            (model_id, model_version),
        ).fetchone()

        return {
            "status": status,
            "model_id": model_id,
            "model_version": model_version,
            "prediction_count": count,
            "baseline_size": len(baseline_rows),
            "comparison_window_size": len(current_rows),
            "window_size": window_size,
            "baseline": baseline,
            "current_window": current,
            "class_distribution_distance": class_distance,
            "confidence_drop": confidence_drop,
            "drift_detected": bool(drift_reasons),
            "drift_reasons": drift_reasons,
            "thresholds": {
                "class_distribution_distance": (
                    class_distribution_threshold
                    if class_distribution_threshold is not None
                    else self.class_distribution_threshold
                ),
                "confidence_drop": (
                    confidence_drop_threshold
                    if confidence_drop_threshold is not None
                    else self.confidence_drop_threshold
                ),
            },
            "last_drift_alert_at": last_alert["last_alert_at"] if last_alert else None,
        }

    @staticmethod
    def _validate_parameters(
        window_size: int,
        class_distribution_threshold: float,
        confidence_drop_threshold: float,
    ) -> None:
        if window_size < 2:
            raise ValueError("Monitoring window size must be at least 2")
        if not 0 <= class_distribution_threshold <= 1:
            raise ValueError("Class distribution threshold must be between 0 and 1")
        if not 0 <= confidence_drop_threshold <= 1:
            raise ValueError("Confidence drop threshold must be between 0 and 1")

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
