import unittest

import app.api as api
from app.workflow import create_mlops_graph
from tests.test_support import isolated_directory


class CheckpointPersistenceTests(unittest.TestCase):
    def test_graph_state_survives_recreating_graph(self):
        with isolated_directory() as directory:
            checkpoint_path = directory / "checkpoints.db"
            first_graph = create_mlops_graph(checkpoint_path)
            config = {"configurable": {"thread_id": "persistent-incident"}}
            incident_state = {
                "incident_id": "persistent-incident",
                "alert_payload": {"alertname": "latency"},
                "incident_type": "latency_spike",
                "severity": "warning",
                "root_cause": "test",
                "remediation_plan": "manual",
                "deployment_approved": False,
                "current_status": "diagnosis_complete",
            }
            first_graph.update_state(config, incident_state, as_node="root_cause")

            second_graph = create_mlops_graph(checkpoint_path)
            try:
                self.assertEqual(
                    second_graph.get_state(config).values["incident_id"],
                    "persistent-incident",
                )
            finally:
                first_graph.checkpointer.conn.close()
                second_graph.checkpointer.conn.close()

    def test_legacy_checkpoint_defaults_missing_model_id_to_fracture(self):
        with isolated_directory() as directory:
            graph = create_mlops_graph(directory / "checkpoints.db")
            try:
                config = {"configurable": {"thread_id": "legacy-incident"}}
                graph.update_state(
                    config,
                    {
                        "incident_id": "legacy-incident",
                        "alert_payload": {"labels": {"alertname": "old-alert"}},
                        "incident_type": "data_drift",
                        "severity": "warning",
                        "root_cause": "legacy state",
                        "remediation_plan": "legacy action",
                        "deployment_approved": False,
                        "current_status": "diagnosis_complete",
                    },
                    as_node="root_cause",
                )

                state = graph.get_state(config).values
                self.assertNotIn("model_id", state)
                self.assertEqual(
                    api.ensure_checkpoint_model_id(
                        "legacy-incident",
                        state,
                        graph=graph,
                    ),
                    "fracture",
                )
                resumed_state = graph.get_state(config)
                self.assertEqual(resumed_state.values["model_id"], "fracture")
                self.assertEqual(resumed_state.next, ("remediation",))
            finally:
                graph.checkpointer.conn.close()


if __name__ == "__main__":
    unittest.main()
