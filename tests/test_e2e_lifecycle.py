import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app.api as api
import app.mlflow_events as mlflow_events
from app.auth import AuthStore
from app.diagnosis_agent import DiagnosisExplanation
from app.incidents import IncidentStore
from app.remediation import ExecutionResult
from app.workflow import create_mlops_graph
from tests.test_support import isolated_directory


def _drift_evidence(allowed_actions: list[str]) -> dict:
    return {
        "prediction_stats": {
            "window_count": 60,
            "mean_confidence": 0.62,
            "confidence_drop": 0.20,
            "class_distribution_distance": 0.12,
            "decode_error_rate": 0.0,
        },
        "model_history": {
            "allowed_actions": allowed_actions,
            "recent_version_change": False,
            "days_since_promotion": 20,
        },
        "reference_comparison": {
            "embedding_auc": 0.83,
            "auc_threshold": 0.67,
            "consecutive_drift_windows": 3,
            "brightness_ratio": 1.0,
            "sharpness_ratio": 0.99,
            "domain_mismatch_likely": False,
        },
        "past_incidents": [],
    }


def _modality_evidence(allowed_actions: list[str]) -> dict:
    return {
        "prediction_stats": {
            "window_count": 20,
            "mean_confidence": None,
            "confidence_drop": None,
            "class_distribution_distance": None,
            "decode_error_rate": 0.8,
        },
        "model_history": {
            "allowed_actions": allowed_actions,
            "recent_version_change": False,
            "days_since_promotion": 20,
        },
        "reference_comparison": {
            "embedding_auc": None,
            "auc_threshold": 0.67,
            "consecutive_drift_windows": 0,
            "brightness_ratio": None,
            "sharpness_ratio": None,
            "domain_mismatch_likely": False,
        },
        "past_incidents": [],
    }


class IncidentLifecycleE2ETests(unittest.TestCase):
    def setUp(self):
        self.directory_context = isolated_directory()
        root = self.directory_context.__enter__()
        self.original_store = api.incident_store
        self.original_graph = api.mlops_graph
        self.original_auth = api.auth_store
        api.incident_store = IncidentStore(root / "incidents.db")
        api.mlops_graph = create_mlops_graph(root / "checkpoints.db")
        api.auth_store = AuthStore(root / "auth.db")
        api.auth_store.create_user("alice", "operator-pass-123", "operator")
        self.tracking_uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
        self.patches = [
            patch.object(api, "APPROVAL_API_TOKEN", "e2e-shared-token"),
            patch.object(api, "WEBHOOK_API_TOKEN", "e2e-webhook-token"),
            patch.object(mlflow_events, "MLFLOW_TRACKING_URI", self.tracking_uri),
        ]
        for active_patch in self.patches:
            active_patch.start()
        self.client = TestClient(api.app)
        self.client.__enter__()
        login = self.client.post(
            "/auth/login",
            json={"username": "alice", "password": "operator-pass-123"},
        )
        self.headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        self.webhook_headers = {"Authorization": "Bearer e2e-webhook-token"}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        api.incident_store = self.original_store
        api.mlops_graph = self.original_graph
        api.auth_store = self.original_auth
        from mlflow.tracking import MlflowClient

        tracking_client = MlflowClient(tracking_uri=self.tracking_uri)
        tracking_client._tracking_client.store._dispose_engine()
        for active_patch in reversed(self.patches):
            active_patch.stop()
        self.directory_context.__exit__(None, None, None)

    def test_drift_rejected_modality_approved_and_events_listed(self):
        evidences = iter([
            _drift_evidence(["retrain_candidate"]),
            _modality_evidence(["retrain_candidate"]),
            _drift_evidence(["retrain_candidate"]),
        ])
        mock_explainer = MagicMock()
        mock_explainer.invoke.return_value = DiagnosisExplanation(
            explanation="Rule-based diagnosis verified from tool telemetry."
        )

        with (
            patch("app.workflow.context_collector", side_effect=lambda _: next(evidences)),
            patch("app.workflow.explanation_chain", mock_explainer),
            patch("app.workflow.execute_allowlisted_action") as execute_action,
        ):
            execute_action.return_value = ExecutionResult(status="resolved")

            drift_response = self.client.post(
                "/webhook/alertmanager",
                headers=self.webhook_headers,
                json={
                    "alerts": [{
                        "status": "firing",
                        "labels": {
                            "alertname": "synthetic_data_drift",
                            "model_id": "flowers",
                        },
                        "annotations": {
                            "description": "RAW_INJECTION_DO_NOT_SEND_TO_LLM"
                        },
                    }]
                },
            )
            self.assertEqual(drift_response.status_code, 200)
            drift_id = drift_response.json()["incident_ids"][0]
            drift_incident = api.incident_store.get(drift_id)
            self.assertEqual(drift_incident["status"], "awaiting_approval")
            self.assertEqual(drift_incident["state"]["decision_source"], "rules")
            self.assertEqual(drift_incident["state"]["incident_type"], "data_drift")
            self.assertEqual(drift_incident["state"]["remediation_plan"], "retrain_candidate")
            execute_action.assert_not_called()
            rejected = self.client.post(
                f"/webhook/reject/{drift_id}",
                headers=self.headers,
            )
            self.assertEqual(rejected.status_code, 200)
            self.assertEqual(api.incident_store.get(drift_id)["status"], "rejected")

            modality_response = self.client.post(
                "/webhook/alertmanager",
                headers=self.webhook_headers,
                json={
                    "alerts": [{
                        "status": "firing",
                        "labels": {
                            "alertname": "synthetic_modality_mismatch",
                            "model_id": "flowers",
                        },
                        "annotations": {
                            "description": "Text input sent to image model"
                        },
                    }]
                },
            )
            modality_id = modality_response.json()["incident_ids"][0]
            self.assertEqual(
                api.incident_store.get(modality_id)["status"],
                "awaiting_approval",
            )
            self.assertEqual(
                api.incident_store.get(modality_id)["state"]["incident_type"],
                "modality_mismatch",
            )
            self.assertEqual(
                api.incident_store.get(modality_id)["state"]["remediation_plan"],
                "manual",
            )
            execute_action.assert_not_called()
            approved = self.client.post(
                f"/webhook/approve/{modality_id}",
                headers=self.headers,
            )
            self.assertEqual(approved.status_code, 200)
            self.assertEqual(
                api.incident_store.get(modality_id)["status"],
                "manual_action_required",
            )

            approved_drift_response = self.client.post(
                "/webhook/alertmanager",
                headers=self.webhook_headers,
                json={
                    "alerts": [{
                        "status": "firing",
                        "labels": {
                            "alertname": "approved_data_drift",
                            "model_id": "flowers",
                        },
                    }]
                },
            )
            approved_drift_id = approved_drift_response.json()["incident_ids"][0]
            self.assertEqual(
                api.incident_store.get(approved_drift_id)["status"],
                "awaiting_approval",
            )
            execute_action.assert_not_called()
            approved_drift = self.client.post(
                f"/webhook/approve/{approved_drift_id}",
                headers=self.headers,
            )
            self.assertEqual(approved_drift.status_code, 200)
            execute_action.assert_called_once()
            self.assertEqual(execute_action.call_args.args[0], "retrain_candidate")
            self.assertEqual(execute_action.call_args.args[2].id, "flowers")
            self.assertEqual(
                api.incident_store.get(approved_drift_id)["status"],
                "resolved",
            )

            # Verify no LLM call ever received raw alert text
            for call in mock_explainer.invoke.call_args_list:
                payload_text = str(call.args[0])
                self.assertNotIn("RAW_INJECTION_DO_NOT_SEND_TO_LLM", payload_text)
                self.assertNotIn("Text input sent to image model", payload_text)

        runs_response = self.client.get("/mlflow/runs", headers=self.headers)
        self.assertEqual(runs_response.status_code, 200)
        runs = runs_response.json()["runs"]
        event_by_incident = {
            run["tags"].get("incident_id"): run["tags"].get("event_type")
            for run in runs
        }
        self.assertEqual(event_by_incident[drift_id], "incident_rejected")
        self.assertEqual(event_by_incident[modality_id], "incident_approved")
        self.assertEqual(event_by_incident[approved_drift_id], "incident_approved")
        self.assertTrue(all(run["tags"].get("model_id") == "flowers" for run in runs))

    def test_e2e_rules_decision_and_approval_work_when_ollama_is_down(self):
        down_explainer = MagicMock()
        down_explainer.invoke.side_effect = ConnectionError("Ollama unavailable")

        with (
            patch(
                "app.workflow.context_collector",
                return_value=_drift_evidence(["retrain_candidate"]),
            ),
            patch("app.workflow.explanation_chain", down_explainer),
            patch(
                "app.workflow.execute_allowlisted_action",
                return_value=ExecutionResult(status="resolved"),
            ) as execute_action,
        ):
            response = self.client.post(
                "/webhook/alertmanager",
                headers=self.webhook_headers,
                json={
                    "alerts": [{
                        "status": "firing",
                        "labels": {"alertname": "drift_ollama_down", "model_id": "flowers"},
                        "annotations": {"summary": "INJECTED_TEXT_MUST_NOT_LEAK"},
                    }]
                },
            )
            self.assertEqual(response.status_code, 200)
            incident_id = response.json()["incident_ids"][0]
            incident = api.incident_store.get(incident_id)
            self.assertEqual(incident["status"], "awaiting_approval")
            self.assertEqual(incident["state"]["decision_source"], "rules")
            self.assertEqual(incident["state"]["incident_type"], "data_drift")
            self.assertEqual(incident["state"]["remediation_plan"], "retrain_candidate")
            self.assertIsNone(incident["state"]["explanation"])
            self.assertEqual(incident["state"]["explanation_status"], "unavailable")
            self.assertNotIn(
                "INJECTED_TEXT_MUST_NOT_LEAK",
                str(down_explainer.invoke.call_args.args[0]),
            )

            approved = self.client.post(
                f"/webhook/approve/{incident_id}",
                headers=self.headers,
            )
            self.assertEqual(approved.status_code, 200)
            execute_action.assert_called_once()
            self.assertEqual(
                api.incident_store.get(incident_id)["status"],
                "resolved",
            )


if __name__ == "__main__":
    unittest.main()
