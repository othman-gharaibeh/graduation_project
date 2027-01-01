import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.api as api
import app.mlflow_events as mlflow_events
from app.auth import AuthStore, hash_password, verify_password
from app.diagnosis_agent import DiagnosisExplanation
from app.feedback import FeedbackStore
from app.incidents import IncidentStore
from app.workflow import create_mlops_graph
from scripts import e2e_demo
from tests.test_support import isolated_directory


class PasswordAndAuthStoreTests(unittest.TestCase):
    def test_password_hashes_are_salted_and_never_store_plaintext(self):
        secret = "correct-horse-battery-staple"
        first_hash = hash_password(secret)
        second_hash = hash_password(secret)

        self.assertTrue(first_hash.startswith("scrypt$"))
        self.assertNotEqual(first_hash, second_hash)
        self.assertNotIn(secret, first_hash)
        self.assertTrue(verify_password(secret, first_hash))
        self.assertFalse(verify_password("wrong-password", first_hash))

        with isolated_directory() as root:
            db_path = root / "auth.db"
            store = AuthStore(db_path)
            store.create_user("alice", secret, "operator")

            conn = sqlite3.connect(db_path)
            try:
                stored_pw = conn.execute(
                    "SELECT password_hash FROM users WHERE username = 'alice'"
                ).fetchone()[0]
            finally:
                conn.close()
            self.assertNotIn(secret, stored_pw)
            self.assertTrue(stored_pw.startswith("scrypt$"))

            session = store.authenticate_user("alice", secret)
            self.assertIsNotNone(session)
            self.assertEqual(session["role"], "operator")

            conn = sqlite3.connect(db_path)
            try:
                stored_token_hash = conn.execute(
                    "SELECT token_hash FROM sessions"
                ).fetchone()[0]
            finally:
                conn.close()
            self.assertNotEqual(stored_token_hash, session["access_token"])
            self.assertIsNotNone(store.verify_session(session["access_token"]))
            self.assertIsNone(store.authenticate_user("alice", "wrong-password"))


class Stage5ApiSecurityTests(unittest.TestCase):
    def setUp(self):
        self.directory_context = isolated_directory()
        self.root = self.directory_context.__enter__()
        self.original_store = api.incident_store
        self.original_graph = api.mlops_graph
        self.original_auth = api.auth_store
        self.original_feedback = api.feedback_store

        api.incident_store = IncidentStore(self.root / "incidents.db")
        api.mlops_graph = create_mlops_graph(self.root / "checkpoints.db")
        api.auth_store = AuthStore(self.root / "auth.db")
        api.feedback_store = FeedbackStore(
            self.root / "feedback.db",
            self.root / "flagged_images",
        )
        api.auth_store.create_user("op_user", "operator-pass-123", "operator")
        api.auth_store.create_user("view_user", "viewer-pass-123", "viewer")

        self.tracking_uri = f"sqlite:///{(self.root / 'mlflow.db').as_posix()}"
        self.patches = [
            patch.object(api, "APPROVAL_API_TOKEN", "approval-token-secret"),
            patch.object(api, "WEBHOOK_API_TOKEN", "webhook-token-secret"),
            patch.object(mlflow_events, "MLFLOW_TRACKING_URI", self.tracking_uri),
        ]
        for active_patch in self.patches:
            active_patch.start()

        self.client = TestClient(api.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        api.incident_store = self.original_store
        api.mlops_graph = self.original_graph
        api.auth_store = self.original_auth
        api.feedback_store = self.original_feedback
        from mlflow.tracking import MlflowClient

        tracking_client = MlflowClient(tracking_uri=self.tracking_uri)
        tracking_client._tracking_client.store._dispose_engine()
        for active_patch in reversed(self.patches):
            active_patch.stop()
        self.directory_context.__exit__(None, None, None)

    def _login(self, username: str, password: str) -> dict[str, str]:
        response = self.client.post(
            "/auth/login",
            json={"username": username, "password": password},
        )
        self.assertEqual(response.status_code, 200)
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def test_webhook_returns_503_when_token_unset(self):
        with patch.object(api, "WEBHOOK_API_TOKEN", None):
            response = self.client.post(
                "/webhook/alertmanager",
                json={"alerts": [{"status": "firing", "labels": {"model_id": "flowers"}}]},
            )
        self.assertEqual(response.status_code, 503)

    def test_separate_webhook_token_and_alert_deduplication(self):
        payload = {
            "alerts": [{
                "status": "firing",
                "fingerprint": "fp-flowers-drift-1",
                "startsAt": "2027-01-01T10:00:00Z",
                "labels": {"alertname": "embedding_drift", "model_id": "flowers"},
            }]
        }
        # Missing token and wrong/API token must both fail
        self.assertEqual(
            self.client.post("/webhook/alertmanager", json=payload).status_code,
            401,
        )
        self.assertEqual(
            self.client.post(
                "/webhook/alertmanager",
                headers={"Authorization": "Bearer approval-token-secret"},
                json=payload,
            ).status_code,
            401,
        )

        with (
            patch(
                "app.workflow.context_collector",
                return_value={
                    "prediction_stats": {"window_count": 5},
                    "model_history": {"allowed_actions": ["retrain_candidate"]},
                    "reference_comparison": {"consecutive_drift_windows": 0},
                    "past_incidents": [],
                },
            ),
            patch("app.workflow.explanation_chain") as explainer,
        ):
            explainer.invoke.return_value = DiagnosisExplanation(
                explanation="Insufficient sample window; marked unknown."
            )

            first = self.client.post(
                "/webhook/alertmanager",
                headers={"Authorization": "Bearer webhook-token-secret"},
                json=payload,
            )
            second = self.client.post(
                "/webhook/alertmanager",
                headers={"X-Webhook-Token": "webhook-token-secret"},
                json=payload,
            )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        first_id = first.json()["incident_ids"][0]
        self.assertEqual(second.json()["incident_ids"], [first_id])
        self.assertEqual(second.json()["deduplicated_incident_ids"], [first_id])
        self.assertEqual(len(api.incident_store.list_all()), 1)

    def test_shared_api_token_cannot_approve_reject_or_label(self):
        api.incident_store.create(
            "inc-shared-token",
            {"labels": {"alertname": "drift", "model_id": "flowers"}},
            {"incident_type": "data_drift"},
            model_id="flowers",
        )
        api.incident_store.update("inc-shared-token", "awaiting_approval")
        shared_headers = {"X-API-Token": "approval-token-secret"}

        # Shared token is read-only viewer
        self.assertEqual(
            self.client.get("/incidents", headers=shared_headers).status_code,
            200,
        )
        self.assertEqual(
            self.client.post(
                "/webhook/approve/inc-shared-token",
                headers=shared_headers,
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                "/webhook/reject/inc-shared-token",
                headers=shared_headers,
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                "/feedback/cases/any-case/label",
                headers=shared_headers,
                json={"label": "daisy"},
            ).status_code,
            403,
        )

    def test_roles_and_approval_audit_log(self):
        viewer_headers = self._login("view_user", "viewer-pass-123")
        operator_headers = self._login("op_user", "operator-pass-123")

        api.incident_store.create(
            "inc-role-1",
            {"labels": {"alertname": "drift", "model_id": "flowers"}},
            {"incident_type": "data_drift"},
            model_id="flowers",
        )
        api.incident_store.update("inc-role-1", "awaiting_approval")

        # Viewer can read incidents and audit logs
        self.assertEqual(
            self.client.get("/incidents", headers=viewer_headers).status_code,
            200,
        )
        self.assertEqual(
            self.client.get("/audit/logs", headers=viewer_headers).status_code,
            200,
        )
        # Viewer cannot approve or reject
        self.assertEqual(
            self.client.post(
                "/webhook/reject/inc-role-1",
                headers=viewer_headers,
            ).status_code,
            403,
        )
        self.assertEqual(
            api.incident_store.get("inc-role-1")["status"],
            "awaiting_approval",
        )

        # Operator can reject and decision is recorded in audit log
        rejected = self.client.post(
            "/webhook/reject/inc-role-1",
            headers=operator_headers,
        )
        self.assertEqual(rejected.status_code, 200)
        audit = self.client.get("/audit/logs", headers=viewer_headers)
        self.assertEqual(audit.status_code, 200)
        events = audit.json()["events"]
        self.assertTrue(
            any(
                e["incident_id"] == "inc-role-1"
                and e["actor"] == "op_user"
                and e["role"] == "operator"
                and e["action"] == "reject"
                and e["outcome"] == "rejected"
                for e in events
            )
        )

    def test_operator_session_can_approve_and_label_with_audit_entries(self):
        operator_headers = self._login("op_user", "operator-pass-123")
        api.incident_store.create(
            "inc-op-approve",
            {"labels": {"alertname": "drift", "model_id": "flowers"}},
            {"incident_type": "data_drift", "remediation_plan": "manual"},
            model_id="flowers",
        )
        api.incident_store.update("inc-op-approve", "awaiting_approval")
        case = api.feedback_store.create_case(
            incident_id="inc-op-approve",
            model_id="flowers",
            model_version="v1",
            embedding=[0.1, 0.2],
            labelable=True,
            image_bytes=b"flower-bytes",
        )

        with patch("app.api.resume_langgraph"):
            approved = self.client.post(
                "/webhook/approve/inc-op-approve",
                headers=operator_headers,
            )
        self.assertEqual(approved.status_code, 200)

        labelled = self.client.post(
            f"/feedback/cases/{case['case_id']}/label",
            headers=operator_headers,
            json={"label": "roses"},
        )
        self.assertEqual(labelled.status_code, 200)
        self.assertEqual(labelled.json()["label"], "roses")
        self.assertTrue(labelled.json()["image_deleted"])

        events = self.client.get("/audit/logs", headers=operator_headers).json()["events"]
        self.assertTrue(
            any(
                e["incident_id"] == "inc-op-approve"
                and e["actor"] == "op_user"
                and e["action"] == "approve"
                and e["outcome"] == "approved"
                for e in events
            )
        )
        self.assertTrue(
            any(
                e["incident_id"] == "inc-op-approve"
                and e["actor"] == "op_user"
                and e["action"] == "label_feedback_case"
                and e["outcome"] == "labelled"
                for e in events
            )
        )

    def test_e2e_demo_signs_in_as_operator_and_uses_bearer_webhook_token(self):
        fake_login = unittest.mock.Mock(
            json=lambda: {"access_token": "op-sess-tok", "role": "operator"}
        )
        fake_login.raise_for_status = lambda: None
        with patch.object(e2e_demo.requests, "post", return_value=fake_login) as post:
            headers = e2e_demo.sign_in_operator(
                base_url="http://example.test",
                username="admin",
                password="secret-password",
            )
        self.assertEqual(headers, {"Authorization": "Bearer op-sess-tok"})
        self.assertEqual(post.call_args.args[0], "http://example.test/auth/login")

        viewer_login = unittest.mock.Mock(
            json=lambda: {"access_token": "view-tok", "role": "viewer"}
        )
        viewer_login.raise_for_status = lambda: None
        with patch.object(e2e_demo.requests, "post", return_value=viewer_login):
            with self.assertRaises(SystemExit):
                e2e_demo.sign_in_operator(
                    base_url="http://example.test",
                    username="viewer",
                    password="secret-password",
                )

        fake_alert = unittest.mock.Mock(json=lambda: {"incident_ids": ["inc-1"]})
        fake_alert.raise_for_status = lambda: None
        with patch.object(e2e_demo.requests, "post", return_value=fake_alert) as post:
            incident_id = e2e_demo.send_alert(
                {"status": "firing", "labels": {"model_id": "flowers"}},
                webhook_token="wh-tok",
            )
        self.assertEqual(incident_id, "inc-1")
        self.assertEqual(
            post.call_args.kwargs["headers"],
            {"Authorization": "Bearer wh-tok"},
        )

    def test_dockerignore_and_gitignore_exclude_secrets_dbs_models_images(self):
        project_root = Path(__file__).resolve().parent.parent
        dockerignore = (project_root / ".dockerignore").read_text(encoding="utf-8")
        gitignore = (project_root / ".gitignore").read_text(encoding="utf-8")
        ci_workflow = (project_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        for pattern in (".env", "*.db", "models/", "data/"):
            self.assertIn(pattern, dockerignore)
        for pattern in (".env", "*.db", "mlflow.db", "*.jpg", "*.png"):
            self.assertIn(pattern, gitignore)
        self.assertIn("models/test/*", ci_workflow)
        self.assertIn("docker-smoke:", ci_workflow)
        self.assertIn("/health/live", ci_workflow)


if __name__ == "__main__":
    unittest.main()
