import sqlite3
import unittest

from app.monitoring import PredictionMonitor
from tests.test_support import isolated_directory


class PredictionMonitorTests(unittest.TestCase):
    def test_reference_quality_stores_brightness_and_sharpness(self):
        with isolated_directory() as directory:
            monitor = PredictionMonitor(
                directory / "monitoring.db",
                window_size=20,
            )
            quality = [
                {"brightness": float(index), "sharpness": float(100 + index)}
                for index in range(200)
            ]
            result = monitor.set_reference_quality(
                "fracture",
                "fracture-v1",
                quality,
            )
            self.assertEqual(result["model_id"], "fracture")
            self.assertGreater(result["brightness_mean"], 0)
            self.assertGreater(result["sharpness_std"], 0)
            status = monitor.score_quality_drift(
                "fracture",
                "fracture-v1",
                {"brightness": 500.0, "sharpness": 0.0},
            )
            self.assertTrue(status["drift_detected"])

    def test_embedding_reference_and_consecutive_drift(self):
        with isolated_directory() as directory:
            monitor = PredictionMonitor(
                directory / "monitoring.db",
                window_size=10,
            )
            clean_reference = [
                [float(index), 1.0] for index in range(10)
            ] + [
                [float(index) + 20.0, 1.0] for index in range(10)
            ]
            result = monitor.set_reference_embeddings(
                "flowers",
                "flowers-v1",
                clean_reference,
            )
            self.assertGreaterEqual(
                result["clean_auc_threshold"],
                0.5,
            )

            drifted = [
                [1000.0 + float(index), 100.0]
                for index in range(10)
            ]
            first = monitor.score_embedding_drift(
                "flowers",
                "flowers-v1",
                drifted,
                consecutive_windows_required=2,
            )
            second = monitor.score_embedding_drift(
                "flowers",
                "flowers-v1",
                drifted,
                consecutive_windows_required=2,
            )
            self.assertGreaterEqual(first["drift_auc"], 0.5)
            self.assertFalse(first["drift_detected"])
            self.assertTrue(second["drift_detected"])

    def test_compares_new_window_to_baseline_and_rate_limits_alerts(self):
        with isolated_directory() as directory:
            monitor = PredictionMonitor(
                directory / "monitoring.db",
                window_size=2,
                class_distribution_threshold=0.5,
                confidence_drop_threshold=0.2,
            )

            first = monitor.record_prediction(
                "model-v1", "Non-Fractured", 0.9, 0.9, 10
            )
            second = monitor.record_prediction(
                "model-v1", "Non-Fractured", 0.9, 0.9, 10
            )
            self.assertEqual(first["status"], "warming_up")
            self.assertEqual(second["status"], "collecting_comparison_window")
            self.assertFalse(second["drift_detected"])

            monitor.record_prediction("model-v1", "Fractured", 0.6, 0.4, 20)
            current = monitor.record_prediction(
                "model-v1", "Fractured", 0.6, 0.4, 20
            )

            self.assertTrue(current["drift_detected"])
            self.assertIn(
                "predicted_class_distribution_shift",
                current["drift_reasons"],
            )
            self.assertEqual(current["class_distribution_distance"], 1.0)
            self.assertTrue(monitor.claim_drift_alert("model-v1", 3600))
            self.assertFalse(monitor.claim_drift_alert("model-v1", 3600))

    def test_model_versions_have_independent_baselines(self):
        with isolated_directory() as directory:
            monitor = PredictionMonitor(directory / "monitoring.db", window_size=2)
            for _ in range(2):
                monitor.record_prediction("model-v1", "Fractured", 0.8, 0.2, 10)

            status = monitor.get_status("model-v2")
            self.assertEqual(status["prediction_count"], 0)
            self.assertEqual(status["baseline_size"], 0)
            self.assertEqual(status["status"], "warming_up")

    def test_monitoring_is_isolated_by_model_id_and_supports_many_classes(self):
        with isolated_directory() as directory:
            monitor = PredictionMonitor(
                directory / "monitoring.db",
                window_size=2,
                class_distribution_threshold=0.5,
                confidence_drop_threshold=0.2,
            )
            for label in ("daisy", "tulips", "sunflowers", "sunflowers"):
                status = monitor.record_prediction(
                    model_version="v1",
                    predicted_class=label,
                    confidence=0.9,
                    probability_non_fractured=0.0,
                    latency_ms=10,
                    model_id="flowers",
                )

            self.assertTrue(status["drift_detected"])
            self.assertEqual(status["model_id"], "flowers")
            self.assertEqual(
                set(status["baseline"]["class_distribution"]),
                {"daisy", "tulips"},
            )
            self.assertEqual(
                set(status["current_window"]["class_distribution"]),
                {"sunflowers"},
            )

            other_model = monitor.get_status("v1", model_id="fracture")
            other_version = monitor.get_status("v2", model_id="flowers")
            self.assertEqual(other_model["prediction_count"], 0)
            self.assertEqual(other_version["prediction_count"], 0)
            self.assertTrue(monitor.claim_drift_alert("v1", 3600, model_id="flowers"))
            self.assertFalse(monitor.claim_drift_alert("v1", 3600, model_id="flowers"))
            self.assertTrue(monitor.claim_drift_alert("v1", 3600, model_id="fracture"))
            self.assertTrue(monitor.claim_drift_alert("v2", 3600, model_id="flowers"))

    def test_migrates_legacy_monitoring_rows_to_fracture_identity(self):
        with isolated_directory() as directory:
            database_path = directory / "legacy-monitoring.db"
            connection = sqlite3.connect(database_path)
            connection.executescript(
                """
                CREATE TABLE prediction_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    probability_non_fractured REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    recorded_at TEXT NOT NULL
                );
                CREATE TABLE monitoring_alert_state (
                    model_version TEXT PRIMARY KEY,
                    last_alert_at TEXT NOT NULL
                );
                """
            )
            connection.execute(
                """
                INSERT INTO prediction_events (
                    model_version, predicted_class, confidence,
                    probability_non_fractured, latency_ms, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                ("legacy-v1", "Fractured", 0.8, 0.2, 12, "2025-01-01T00:00:00+00:00"),
            )
            connection.execute(
                "INSERT INTO monitoring_alert_state VALUES (?, ?)",
                ("legacy-v1", "2025-01-01T00:00:00+00:00"),
            )
            connection.commit()
            connection.close()

            monitor = PredictionMonitor(database_path, window_size=2)
            status = monitor.get_status("legacy-v1")

            self.assertEqual(status["prediction_count"], 1)
            self.assertEqual(status["model_id"], "fracture")
            self.assertEqual(status["last_drift_alert_at"], "2025-01-01T00:00:00+00:00")
            connection = sqlite3.connect(database_path)
            alert_columns = {
                row[1]: row[5]
                for row in connection.execute(
                    "PRAGMA table_info(monitoring_alert_state)"
                )
            }
            prediction_columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(prediction_events)")
            }
            connection.close()
            self.assertEqual(
                {name for name, order in alert_columns.items() if order},
                {"model_id", "model_version"},
            )
            self.assertIn("model_id", prediction_columns)
            self.assertIn("probabilities_json", prediction_columns)


if __name__ == "__main__":
    unittest.main()
