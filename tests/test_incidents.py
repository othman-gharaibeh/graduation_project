import unittest

from app.incidents import IncidentStore
from tests.test_support import isolated_directory


class IncidentStoreTests(unittest.TestCase):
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
