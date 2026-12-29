import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.api as api
from app.incidents import IncidentStore
from app.monitoring import PredictionMonitor
from app.workflow import create_mlops_graph
from tests.test_support import isolated_directory


class IncidentApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_context = isolated_directory()
        self.temp_directory = self.temp_context.__enter__()
        self.original_store = api.incident_store
        api.incident_store = IncidentStore(
            self.temp_directory / "incidents.db"
        )
        self.original_monitor = api.prediction_monitor
        api.prediction_monitor = PredictionMonitor(
            self.temp_directory / "incidents.db",
            window_size=2,
            class_distribution_threshold=0.5,
            confidence_drop_threshold=0.2,
        )
        self.original_graph = api.mlops_graph
        api.mlops_graph = create_mlops_graph(
            self.temp_directory / "checkpoints.db"
        )
        self.token_patch = patch.object(api, "APPROVAL_API_TOKEN", "test-token")
        self.token_patch.start()
        self.client = TestClient(api.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        api.incident_store = self.original_store
        api.prediction_monitor = self.original_monitor
        api.mlops_graph = self.original_graph
        self.token_patch.stop()
        self.temp_context.__exit__(None, None, None)

    def test_incident_routes_require_token(self):
        response = self.client.get("/incidents")
        self.assertEqual(response.status_code, 401)

    def test_approval_rejects_unknown_incident(self):
        response = self.client.post(
            "/webhook/approve/missing",
            headers={"X-API-Token": "test-token"},
        )
        self.assertEqual(response.status_code, 404)

    def test_reject_route_requires_token_and_rejects_pending_incident(self):
        api.incident_store.create("incident-reject", {})
        api.incident_store.update("incident-reject", "awaiting_approval")

        unauthorized = self.client.post("/webhook/reject/incident-reject")
        self.assertEqual(unauthorized.status_code, 401)

        with patch("app.api.log_incident_event", return_value="mlflow-run"):
            response = self.client.post(
                "/webhook/reject/incident-reject",
                headers={"X-API-Token": "test-token"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "Remediation rejected")
        self.assertEqual(
            api.incident_store.get("incident-reject")["status"],
            "rejected",
        )

        approval = self.client.post(
            "/webhook/approve/incident-reject",
            headers={"X-API-Token": "test-token"},
        )
        self.assertEqual(approval.status_code, 409)

    def test_mlflow_run_listing_requires_token(self):
        unauthorized = self.client.get("/mlflow/runs")
        self.assertEqual(unauthorized.status_code, 401)

        with patch("app.api.list_mlflow_runs", return_value=[{"run_id": "run-1"}]):
            response = self.client.get(
                "/mlflow/runs",
                headers={"X-API-Token": "test-token"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["runs"][0]["run_id"], "run-1")

    def test_low_confidence_image_inference_emits_firing_incident(self):
        with patch("app.api.predict_image", return_value=0.51), patch.object(
            api, "CONFIDENCE_THRESHOLD", 0.8
        ), patch("app.api.trigger_langgraph"):
            response = self.client.post(
                "/predict/image",
                files={"image": ("image.png", b"image-bytes", "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertTrue(result["incident_emitted"])
        self.assertIsNotNone(result["incident_id"])
        incident = api.incident_store.get(result["incident_id"])
        self.assertEqual(
            incident["alert_payload"]["labels"]["alertname"],
            "low_image_confidence",
        )

    def test_confident_image_inference_does_not_emit_incident(self):
        with patch("app.api.predict_image", return_value=0.9), patch.object(
            api, "CONFIDENCE_THRESHOLD", 0.8
        ):
            response = self.client.post(
                "/predict/image",
                files={"image": ("image.png", b"image-bytes", "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["incident_emitted"])
        self.assertIsNone(response.json()["incident_id"])

    def test_prediction_window_shift_emits_drift_incident(self):
        with (
            patch(
                "app.api.predict_image",
                side_effect=[0.9, 0.9, 0.1, 0.1],
            ),
            patch.object(api, "CONFIDENCE_THRESHOLD", 0.7),
            patch.object(api, "MONITORING_ALERT_COOLDOWN_SECONDS", 3600),
            patch("app.api.trigger_langgraph"),
        ):
            responses = [
                self.client.post(
                    "/predict/image",
                    files={"image": ("image.png", b"image-bytes", "image/png")},
                )
                for _ in range(4)
            ]

        self.assertTrue(all(response.status_code == 200 for response in responses))
        result = responses[-1].json()
        self.assertTrue(result["monitoring"]["drift_detected"])
        self.assertTrue(result["incident_emitted"])
        incident = api.incident_store.get(result["incident_id"])
        self.assertEqual(
            incident["alert_payload"]["labels"]["alertname"],
            "model_output_drift",
        )
        self.assertEqual(result["monitoring"]["prediction_count"], 4)

    def test_monitoring_status_requires_token(self):
        unauthorized = self.client.get("/monitoring/status")
        self.assertEqual(unauthorized.status_code, 401)

        response = self.client.get(
            "/monitoring/status",
            headers={"X-API-Token": "test-token"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "warming_up")

    def test_health_liveness_is_available_without_token(self):
        response = self.client.get("/health/live")
        self.assertEqual(response.status_code, 200)

    def test_readiness_requires_configured_services(self):
        with patch(
            "app.api._check_ollama",
            return_value={"status": "unavailable"},
        ):
            response = self.client.get("/health/ready")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "not_ready")


if __name__ == "__main__":
    unittest.main()
