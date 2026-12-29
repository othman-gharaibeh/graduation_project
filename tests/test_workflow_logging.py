import unittest
from unittest.mock import patch

from app.workflow import IncidentState, MonitoringExtraction, monitoring_agent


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


if __name__ == "__main__":
    unittest.main()
