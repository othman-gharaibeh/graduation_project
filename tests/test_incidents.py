import json
import sqlite3
import unittest

from app.incidents import IncidentStore
from tests.test_support import isolated_directory


class IncidentStoreTests(unittest.TestCase):
    def test_groups_low_confidence_by_model_and_hour(self):
        with isolated_directory() as directory:
            store = IncidentStore(directory / "incidents.db")
            payload = {
                "labels": {
                    "model_id": "flowers",
                    "alertname": "low_image_confidence",
                }
            }
            store.create(
                "low-flowers",
                payload,
                model_id="flowers",
            )
            found = store.get_low_confidence_for_window(
                "flowers",
                "2020-01-01T00:00:00+00:00",
            )
            self.assertIsNotNone(found)
            self.assertEqual(found["incident_id"], "low-flowers")

            not_found = store.get_low_confidence_for_window(
                "fracture",
                "2020-01-01T00:00:00+00:00",
            )
            self.assertIsNone(not_found)
    def test_create_get_update_and_list(self):
        with isolated_directory() as directory:
            store = IncidentStore(directory / "incidents.db")
            store.create("incident-1", {"labels": {"severity": "warning"}})

            created = store.get("incident-1")
            self.assertEqual(created["status"], "processing")
            self.assertEqual(created["alert_payload"]["labels"]["severity"], "warning")

            updated = store.update(
                "incident-1",
                "awaiting_approval",
                {"incident_type": "latency_spike"},
            )
            self.assertTrue(updated)
            self.assertTrue(store.claim_approval("incident-1"))
            self.assertFalse(store.claim_approval("incident-1"))

            incident = store.get("incident-1")
            self.assertEqual(incident["status"], "approved")
            self.assertEqual(incident["state"]["incident_type"], "latency_spike")
            self.assertEqual(len(store.list_all()), 1)
            self.assertEqual(incident["model_id"], "fracture")
            self.assertEqual(incident["state"]["model_id"], "fracture")
            self.assertEqual(
                incident["alert_payload"]["labels"]["model_id"],
                "fracture",
            )

    def test_migrates_legacy_incidents_without_losing_state(self):
        with isolated_directory() as directory:
            database_path = directory / "legacy.db"
            connection = sqlite3.connect(database_path)
            connection.execute(
                """
                CREATE TABLE incidents (
                    incident_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    alert_payload TEXT NOT NULL,
                    state TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    "legacy-incident",
                    "awaiting_approval",
                    json.dumps({"labels": {"alertname": "old-alert"}}),
                    json.dumps({"incident_type": "data_drift"}),
                    "2025-01-01T00:00:00+00:00",
                    "2025-01-01T00:00:00+00:00",
                ),
            )
            connection.commit()
            connection.close()

            store = IncidentStore(database_path)
            incident = store.get("legacy-incident")

            self.assertEqual(incident["status"], "awaiting_approval")
            self.assertEqual(incident["model_id"], "fracture")
            self.assertEqual(incident["state"]["incident_type"], "data_drift")
            self.assertEqual(incident["state"]["model_id"], "fracture")
            self.assertEqual(
                incident["alert_payload"]["labels"]["model_id"],
                "fracture",
            )
            self.assertEqual(len(store.list_all()), 1)

            connection = sqlite3.connect(database_path)
            migrated_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(incidents)")
            }
            connection.close()
            self.assertIn("model_id", migrated_columns)

    def test_update_missing_incident_returns_false(self):
        with isolated_directory() as directory:
            store = IncidentStore(directory / "incidents.db")
            self.assertFalse(store.update("missing", "resolved"))

    def test_rejection_is_terminal_and_only_allowed_when_awaiting_approval(self):
        with isolated_directory() as directory:
            store = IncidentStore(directory / "incidents.db")
            store.create("incident-1", {})
            self.assertFalse(store.claim_rejection("incident-1"))
            store.update("incident-1", "awaiting_approval")

            self.assertTrue(store.claim_rejection("incident-1"))
            self.assertEqual(store.get("incident-1")["status"], "rejected")
            self.assertFalse(store.claim_rejection("incident-1"))
            self.assertFalse(store.claim_approval("incident-1"))


if __name__ == "__main__":
    unittest.main()
