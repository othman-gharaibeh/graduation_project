import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.api as api
import app.mlflow_events as mlflow_events
from app.config import BASE_MODEL_PATH
from app.incidents import IncidentStore
from app.workflow import (
    MonitoringExtraction,
    RemediationPlan,
    RootCauseExtraction,
    create_mlops_graph,
)
from tests.test_support import isolated_directory


class IncidentLifecycleE2ETests(unittest.TestCase):
    def setUp(self):
        self.directory_context = isolated_directory()
        root = self.directory_context.__enter__()
        self.original_store = api.incident_store
        self.original_graph = api.mlops_graph
        api.incident_store = IncidentStore(root / "incidents.db")
        api.mlops_graph = create_mlops_graph(root / "checkpoints.db")
        self.token_patch = patch.object(api, "APPROVAL_API_TOKEN", "e2e-token")
        self.tracking_uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
        self.tracking_patch = patch.object(
            mlflow_events,
            "MLFLOW_TRACKING_URI",
            self.tracking_uri,
        )
        self.token_patch.start()
        self.tracking_patch.start()
        self.client = TestClient(api.app)
        self.client.__enter__()
        self.headers = {"X-API-Token": "e2e-token"}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        api.incident_store = self.original_store
        api.mlops_graph = self.original_graph
        self.token_patch.stop()
        from mlflow.tracking import MlflowClient

        tracking_client = MlflowClient(tracking_uri=self.tracking_uri)
        tracking_client._tracking_client.store._dispose_engine()
        self.tracking_patch.stop()
        self.directory_context.__exit__(None, None, None)

    def test_drift_rejected_modality_approved_and_events_listed(self):
        def monitoring_result(inputs):
            incident_type = (
                "modality_mismatch"
                if "modality_mismatch" in inputs["payload"]
                else "data_drift"
            )
            return MonitoringExtraction(
                incident_type=incident_type,
                severity="warning",
            )

        with (
            patch("app.workflow.monitoring_chain") as monitoring_chain,
            patch("app.workflow.rca_chain") as rca_chain,
            patch("app.workflow.remediation_chain") as remediation_chain,
            patch("app.workflow.execute_allowlisted_command") as execute_command,
        ):
            monitoring_chain.invoke.side_effect = monitoring_result
            rca_chain.invoke.return_value = RootCauseExtraction(
                root_cause_summary="Synthetic test incident",
                recommended_action="Manual review",
            )
            remediation_chain.invoke.return_value = RemediationPlan(
                action_name="training_candidate",
                execution_command=(
                    "python lora_finetune.py --model "
                    f"{BASE_MODEL_PATH.name} --incident e2e-test"
                ),
            )
            drift_response = self.client.post(
                "/webhook/alertmanager",
                json={
                    "alerts": [{
                        "status": "firing",
                        "labels": {"alertname": "synthetic_data_drift"},
                    }]
                },
            )
            self.assertEqual(drift_response.status_code, 200)
            drift_id = drift_response.json()["incident_ids"][0]
            self.assertEqual(
                api.incident_store.get(drift_id)["status"],
                "awaiting_approval",
            )
            rejected = self.client.post(
                f"/webhook/reject/{drift_id}",
                headers=self.headers,
            )
            self.assertEqual(rejected.status_code, 200)
            self.assertEqual(api.incident_store.get(drift_id)["status"], "rejected")

            modality_response = self.client.post(
                "/webhook/alertmanager",
                json={
                    "alerts": [{
                        "status": "firing",
                        "labels": {"alertname": "synthetic_modality_mismatch"},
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
            approved = self.client.post(
                f"/webhook/approve/{modality_id}",
                headers=self.headers,
            )
            self.assertEqual(approved.status_code, 200)
            self.assertEqual(
                api.incident_store.get(modality_id)["status"],
                "manual_action_required",
            )

        runs_response = self.client.get("/mlflow/runs", headers=self.headers)
        self.assertEqual(runs_response.status_code, 200)
        runs = runs_response.json()["runs"]
        event_by_incident = {
            run["tags"].get("incident_id"): run["tags"].get("event_type")
            for run in runs
        }
        self.assertEqual(event_by_incident[drift_id], "incident_rejected")
        self.assertEqual(event_by_incident[modality_id], "incident_approved")
        execute_command.assert_not_called()


if __name__ == "__main__":
    unittest.main()
