import json
import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.api as api
from app.auth import AuthStore
from app.incidents import IncidentStore
from app.feedback import FeedbackStore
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
        self.original_feedback_store = api.feedback_store
        api.feedback_store = FeedbackStore(
            self.temp_directory / "feedback.db",
            self.temp_directory / "flagged",
        )
        self.original_graph = api.mlops_graph
        api.mlops_graph = create_mlops_graph(
            self.temp_directory / "checkpoints.db"
        )
        self.original_auth_store = api.auth_store
        api.auth_store = AuthStore(self.temp_directory / "auth.db")
        api.auth_store.create_user("test-operator", "operator-pass-123", "operator")
        self.token_patch = patch.object(api, "APPROVAL_API_TOKEN", "test-token")
        self.webhook_token_patch = patch.object(
            api,
            "WEBHOOK_API_TOKEN",
            "test-webhook-token",
        )
        self.token_patch.start()
        self.webhook_token_patch.start()
        self.client = TestClient(api.app)
        self.client.__enter__()
        login = self.client.post(
            "/auth/login",
            json={"username": "test-operator", "password": "operator-pass-123"},
        )
        self.operator_headers = {
            "Authorization": f"Bearer {login.json()['access_token']}"
        }
        self.webhook_headers = {"Authorization": "Bearer test-webhook-token"}
        self.temp_fracture_model = self.temp_directory / "fracture_model.keras.zip"
        self.temp_fracture_model.write_bytes(b"placeholder-fracture-model")

    def _fracture_registry(self):
        config = SimpleNamespace(
            id="fracture",
            model_path=self.temp_fracture_model,
            class_names=("Fractured", "Non-Fractured"),
            thresholds={
                "confidence": 0.7,
                "class_distribution_distance": 0.5,
                "confidence_drop": 0.2,
            },
            temperature=1.0,
            keep_flagged_images=False,
        )
        return SimpleNamespace(get=lambda model_id: config)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        api.incident_store = self.original_store
        api.prediction_monitor = self.original_monitor
        api.feedback_store = self.original_feedback_store
        api.mlops_graph = self.original_graph
        api.auth_store = self.original_auth_store
        self.webhook_token_patch.stop()
        self.token_patch.stop()
        self.temp_context.__exit__(None, None, None)

    def test_incident_routes_require_token(self):
        response = self.client.get("/incidents")
        self.assertEqual(response.status_code, 401)

    def test_labelling_requires_the_approval_api_token(self):
        case = api.feedback_store.create_case(
            "incident-label",
            "flowers",
            "flowers-v1",
            [0.1, 0.2],
            True,
            b"server-generated-image",
        )
        unauthorized = self.client.post(
            f"/feedback/cases/{case['case_id']}/label",
            json={"label": "daisy"},
        )
        self.assertEqual(unauthorized.status_code, 401)

        shared_token_forbidden = self.client.post(
            f"/feedback/cases/{case['case_id']}/label",
            headers={"X-API-Token": "test-token"},
            json={"label": "daisy"},
        )
        self.assertEqual(shared_token_forbidden.status_code, 403)

        authorized = self.client.post(
            f"/feedback/cases/{case['case_id']}/label",
            headers=self.operator_headers,
            json={"label": "daisy"},
        )
        self.assertEqual(authorized.status_code, 200)
        self.assertEqual(authorized.json()["label"], "daisy")
        self.assertTrue(authorized.json()["image_deleted"])

    def test_approval_rejects_unknown_incident(self):
        response = self.client.post(
            "/webhook/approve/missing",
            headers=self.operator_headers,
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
                headers=self.operator_headers,
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "Remediation rejected")
        self.assertEqual(
            api.incident_store.get("incident-reject")["status"],
            "rejected",
        )

        approval = self.client.post(
            "/webhook/approve/incident-reject",
            headers=self.operator_headers,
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
        with (
            patch.object(api, "model_registry", self._fracture_registry()),
            patch(
                "app.api.predict_image_for_model",
                return_value={"Fractured": 0.49, "Non-Fractured": 0.51},
            ),
            patch("app.api.trigger_langgraph"),
        ):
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
        self.assertEqual(incident["model_id"], "fracture")
        self.assertEqual(
            incident["alert_payload"]["labels"]["model_id"],
            "fracture",
        )

    def test_confident_image_inference_does_not_emit_incident(self):
        with (
            patch.object(api, "model_registry", self._fracture_registry()),
            patch(
                "app.api.predict_image_for_model",
                return_value={"Fractured": 0.1, "Non-Fractured": 0.9},
            ),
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
            patch.object(api, "model_registry", self._fracture_registry()),
            patch(
                "app.api.predict_image_for_model",
                side_effect=[
                    {"Fractured": 0.1, "Non-Fractured": 0.9},
                    {"Fractured": 0.1, "Non-Fractured": 0.9},
                    {"Fractured": 0.9, "Non-Fractured": 0.1},
                    {"Fractured": 0.9, "Non-Fractured": 0.1},
                ],
            ),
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
        self.assertEqual(result["model_id"], "fracture")

    def test_monitoring_status_requires_token(self):
        unauthorized = self.client.get("/monitoring/status")
        self.assertEqual(unauthorized.status_code, 401)

        response = self.client.get(
            "/monitoring/status",
            headers={"X-API-Token": "test-token"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "warming_up")

    def test_unknown_model_ids_are_rejected_without_partial_incidents(self):
        with patch("app.api.predict_image_for_model") as predict:
            prediction = self.client.post(
                "/predict/image?model_id=unknown",
                files={"image": ("image.png", b"image-bytes", "image/png")},
            )
        self.assertEqual(prediction.status_code, 422)
        predict.assert_not_called()

        before = api.incident_store.list_all()
        response = self.client.post(
            "/webhook/alertmanager",
            headers=self.webhook_headers,
            json={
                "alerts": [
                    {
                        "status": "firing",
                        "labels": {"model_id": "fracture"},
                    },
                    {
                        "status": "firing",
                        "labels": {"model_id": "unknown"},
                    },
                ]
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(api.incident_store.list_all(), before)

    def test_model_listing_uses_configured_ids(self):
        response = self.client.get("/models")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            {model["model_id"] for model in response.json()["models"]},
            {"fracture", "flowers"},
        )

    def test_prediction_supports_a_multiclass_model(self):
        model_path = self.temp_directory / "flowers.keras"
        model_path.write_bytes(b"configured-model-marker")
        model_config = SimpleNamespace(
            id="flowers",
            model_path=model_path,
            class_names=("daisy", "dandelion", "roses", "sunflowers", "tulips"),
            thresholds={
                "confidence": 0.5,
                "class_distribution_distance": 0.3,
                "confidence_drop": 0.15,
            },
        )

        class Registry:
            @staticmethod
            def get(model_id):
                if model_id != "flowers":
                    raise AssertionError(f"Unexpected model id: {model_id}")
                return model_config

        probabilities = {
            "daisy": 0.1,
            "dandelion": 0.1,
            "roses": 0.1,
            "sunflowers": 0.1,
            "tulips": 0.6,
        }
        with (
            patch.object(api, "model_registry", Registry()),
            patch("app.api.predict_image_for_model", return_value=probabilities),
        ):
            response = self.client.post(
                "/predict/image?model_id=flowers",
                files={"image": ("flower.png", b"image-bytes", "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["model_id"], "flowers")
        self.assertEqual(result["model_version"], "flowers.keras")
        self.assertEqual(result["predicted_class"], "tulips")
        self.assertEqual(result["class_probabilities"], probabilities)
        self.assertIsNone(result["probability_non_fractured"])
        self.assertEqual(result["monitoring"]["model_id"], "flowers")
        self.assertEqual(result["monitoring"]["prediction_count"], 1)
        connection = sqlite3.connect(api.prediction_monitor.database_path)
        try:
            stored_probabilities = connection.execute(
                "SELECT probabilities_json FROM prediction_events WHERE model_id = ?",
                ("flowers",),
            ).fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(json.loads(stored_probabilities), probabilities)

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
