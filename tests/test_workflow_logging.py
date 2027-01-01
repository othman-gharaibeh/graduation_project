import unittest
from unittest.mock import patch

from app.workflow import (
    IncidentState,
    MonitoringExtraction,
    RemediationPlan,
    monitoring_agent,
    remediation_agent,
)


class WorkflowLoggingTests(unittest.TestCase):
    def test_monitoring_logs_ollama_request_and_structured_response(self):
        state: IncidentState = {
            "incident_id": "incident-log-test",
            "alert_payload": {"alertname": "latency"},
            "incident_type": None,
            "severity": "unknown",
            "root_cause": None,
            "remediation_plan": None,
            "deployment_approved": False,
            "current_status": "ingested",
        }
        result = MonitoringExtraction(
            incident_type="latency_spike",
            severity="warning",
        )

        with patch("app.workflow.monitoring_chain") as chain:
            chain.invoke.return_value = result
            with self.assertLogs("app.workflow", level="INFO") as captured:
                monitoring_agent(state)

        output = "\n".join(captured.output)
        self.assertIn("Ollama request: monitoring analysis", output)
        self.assertIn("Ollama response: monitoring analysis", output)
        self.assertIn("latency_spike", output)

    def test_modality_mismatch_never_runs_retraining_even_if_llm_proposes_it(self):
        state: IncidentState = {
            "incident_id": "incident-modality-test",
            "model_id": "flowers",
            "alert_payload": {
                "labels": {
                    "alertname": "modality_mismatch",
                    "model_id": "flowers",
                }
            },
            "incident_type": "modality_mismatch",
            "severity": "warning",
            "root_cause": "Text routed to image classifier",
            "remediation_plan": "Review routing",
            "deployment_approved": True,
            "current_status": "diagnosis_complete",
        }

        with (
            patch("app.workflow.remediation_chain") as chain,
            patch("app.workflow.execute_allowlisted_action") as execute_action,
        ):
            chain.invoke.return_value = RemediationPlan(
                action_name="retrain_candidate"
            )
            update = remediation_agent(state)

        execute_action.assert_not_called()
        self.assertEqual(update["current_status"], "manual_action_required")


if __name__ == "__main__":
    unittest.main()
