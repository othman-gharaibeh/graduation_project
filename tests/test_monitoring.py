import unittest

from app.monitoring import PredictionMonitor
from tests.test_support import isolated_directory


class PredictionMonitorTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
