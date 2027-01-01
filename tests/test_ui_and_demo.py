import io
import unittest
from pathlib import Path
from unittest.mock import patch

import mlflow
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
from PIL import Image

import app.api as api
import app.mlflow_events as mlflow_events
from app.auth import AuthStore
from app.demo_mode import get_demo_paths, prepare_demo_model_copy, reset_demo_data
from app.ui_helpers import (
    build_incident_timeline,
    build_promotion_comparison_rows,
    format_status_badge,
    list_flower_sample_images,
    transform_image_bytes,
)
from tests.test_support import isolated_directory


def _sample_jpeg_bytes(color=(180, 140, 100)) -> bytes:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class DemoModeSafetyTests(unittest.TestCase):
    def test_reset_refuses_outside_demo_mode(self):
        with isolated_directory() as root:
            demo_root = root / "demo_runtime"
            demo_root.mkdir()
            (demo_root / "incidents.db").write_bytes(b"demo-db")

            with self.assertRaisesRegex(RuntimeError, "disabled outside demo mode"):
                reset_demo_data(demo_root, root, demo_mode=False)

            self.assertTrue((demo_root / "incidents.db").is_file())

    def test_reset_refuses_non_demo_folder_or_outside_project(self):
        with isolated_directory() as root:
            real_dir = root / "real_data"
            real_dir.mkdir()
            (real_dir / "keep.txt").write_text("real", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "must be 'demo_runtime'"):
                reset_demo_data(real_dir, root, demo_mode=True)

            with self.assertRaisesRegex(ValueError, "Refusing to reset project root"):
                reset_demo_data(root, root, demo_mode=True)

            with isolated_directory() as other_root:
                outside_demo = other_root / "demo_runtime"
                outside_demo.mkdir()
                with self.assertRaisesRegex(ValueError, "must reside inside"):
                    reset_demo_data(outside_demo, root, demo_mode=True)

            self.assertTrue((real_dir / "keep.txt").is_file())

    def test_reset_deletes_only_demo_data_and_preserves_real_data(self):
        with isolated_directory() as root:
            # Real files
            real_incidents = root / "incidents.db"
            real_auth = root / "auth.db"
            real_mlflow = root / "mlflow.db"
            real_models = root / "models"
            real_models.mkdir()
            real_model = real_models / "flower_efficientnetb0.keras"
            real_incidents.write_bytes(b"REAL-INCIDENTS")
            real_auth.write_bytes(b"REAL-AUTH")
            real_mlflow.write_bytes(b"REAL-MLFLOW")
            real_model.write_bytes(b"REAL-MODEL")

            # Demo files + copied model
            demo_paths = get_demo_paths(root)
            demo_paths.root.mkdir(parents=True, exist_ok=True)
            demo_paths.incident_database.write_bytes(b"DEMO-INCIDENTS")
            demo_paths.flagged_image_directory.mkdir(parents=True, exist_ok=True)
            (demo_paths.flagged_image_directory / "temp.jpg").write_bytes(b"DEMO-IMG")
            demo_model = prepare_demo_model_copy(real_model, demo_paths, demo_mode=True)
            self.assertTrue(demo_model.is_file())
            self.assertEqual(demo_model.parent, demo_paths.models_directory)

            # Reset demo data
            result = reset_demo_data(demo_paths.root, root, demo_mode=True)
            self.assertTrue(result["reset"])
            self.assertTrue(demo_paths.root.is_dir())
            self.assertEqual(list(demo_paths.root.iterdir()), [])

            # Real data must be completely untouched
            self.assertEqual(real_incidents.read_bytes(), b"REAL-INCIDENTS")
            self.assertEqual(real_auth.read_bytes(), b"REAL-AUTH")
            self.assertEqual(real_mlflow.read_bytes(), b"REAL-MLFLOW")
            self.assertEqual(real_model.read_bytes(), b"REAL-MODEL")


class ReadOnlyUiEndpointsTests(unittest.TestCase):
    def setUp(self):
        self.directory_context = isolated_directory()
        self.root = self.directory_context.__enter__()
        self.original_auth = api.auth_store
        api.auth_store = AuthStore(self.root / "auth.db")
        api.auth_store.create_user("viewer", "viewer-pass-123", "viewer")

        self.tracking_uri = f"sqlite:///{(self.root / 'mlflow.db').as_posix()}"
        self.original_tracking_uri = mlflow.get_tracking_uri()
        self.experiment_name = "test_ui_promotion_status"
        self.client_mlflow = MlflowClient(tracking_uri=self.tracking_uri)
        self.client_mlflow.create_experiment(
            self.experiment_name,
            artifact_location=(self.root / "mlartifacts").resolve().as_uri(),
        )
        self.patches = [
            patch.object(api, "APPROVAL_API_TOKEN", "ui-shared-token"),
            patch.object(api, "MLFLOW_TRACKING_URI", self.tracking_uri),
            patch.object(api, "MLFLOW_EXPERIMENT_NAME", self.experiment_name),
            patch.object(mlflow_events, "MLFLOW_TRACKING_URI", self.tracking_uri),
            patch.object(mlflow_events, "MLFLOW_EXPERIMENT_NAME", self.experiment_name),
        ]
        for active_patch in self.patches:
            active_patch.start()
        self.client = TestClient(api.app)
        self.client.__enter__()
        login = self.client.post(
            "/auth/login",
            json={"username": "viewer", "password": "viewer-pass-123"},
        )
        self.viewer_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        for active_patch in reversed(self.patches):
            active_patch.stop()
        mlflow.set_tracking_uri(self.original_tracking_uri)
        for subclient in (
            self.client_mlflow._tracking_client,
            self.client_mlflow._get_registry_client(),
        ):
            store = getattr(subclient, "store", None)
            dispose = getattr(store, "_dispose_engine", None)
            if callable(dispose):
                dispose()
        api.auth_store = self.original_auth
        self.directory_context.__exit__(None, None, None)

    def test_new_read_only_endpoints_require_sign_in(self):
        self.assertEqual(
            self.client.get("/models/flowers/promotion-status").status_code,
            401,
        )
        self.assertEqual(
            self.client.get("/results/summary").status_code,
            401,
        )

    def test_results_summary_reads_fixed_docs_files_only(self):
        response = self.client.get("/results/summary", headers=self.viewer_headers)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("drift_markdown", body)
        self.assertIn("rules_vs_llm_markdown", body)
        self.assertIn("lora_vs_head_json", body)
        self.assertIn("holdout_json", body)
        self.assertIsNotNone(body["lora_vs_head_json"])
        self.assertIsNotNone(body["holdout_json"])

        # Attempting to inject a path query parameter has no effect
        injected = self.client.get(
            "/results/summary?path=../../.env",
            headers=self.viewer_headers,
        )
        self.assertEqual(injected.status_code, 200)
        self.assertNotIn("MLOPS_API_TOKEN=", str(injected.json()))

    def test_promotion_status_reports_manual_for_fracture_and_gate_for_flowers(self):
        unknown = self.client.get(
            "/models/../../etc/passwd/promotion-status",
            headers=self.viewer_headers,
        )
        self.assertIn(unknown.status_code, (404, 422))

        fracture = self.client.get(
            "/models/fracture/promotion-status",
            headers=self.viewer_headers,
        )
        self.assertEqual(fracture.status_code, 200)
        self.assertFalse(fracture.json()["promotion_enabled"])
        self.assertEqual(fracture.json()["status"], "manual")

        # Log a promotion run with a regressed class recall -> gate_failed
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        with mlflow.start_run(run_name="flowers_manual_promotion"):
            mlflow.log_metrics({
                "current_accuracy": 0.90,
                "candidate_accuracy": 0.92,
                "current_recall_daisy": 0.90,
                "candidate_recall_daisy": 0.92,
                "current_recall_dandelion": 0.90,
                "candidate_recall_dandelion": 0.92,
                "current_recall_roses": 0.90,
                "candidate_recall_roses": 0.85,
                "current_recall_sunflowers": 0.90,
                "candidate_recall_sunflowers": 0.92,
                "current_recall_tulips": 0.90,
                "candidate_recall_tulips": 0.92,
            })

        flowers = self.client.get(
            "/models/flowers/promotion-status",
            headers=self.viewer_headers,
        )
        self.assertEqual(flowers.status_code, 200)
        payload = flowers.json()
        self.assertEqual(payload["status"], "gate_failed")
        self.assertFalse(payload["promotion_allowed"])
        self.assertEqual(payload["worse_classes"], ["roses"])
        rows = build_promotion_comparison_rows(payload)
        roses_row = next(r for r in rows if r["class"] == "roses")
        self.assertEqual(roses_row["status"], "REGRESSED")


class UiHelpersTests(unittest.TestCase):
    def test_sample_loader_allows_flowers_and_refuses_models_or_xrays(self):
        with isolated_directory() as root:
            flowers_dir = root / "flower_photos"
            (flowers_dir / "daisy").mkdir(parents=True)
            (flowers_dir / "daisy" / "d1.jpg").write_bytes(_sample_jpeg_bytes())
            samples = list_flower_sample_images(flowers_dir)
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0]["class_name"], "daisy")

            xray_dir = root / "models" / "test"
            xray_dir.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "flower photos only"):
                list_flower_sample_images(xray_dir)

    def test_drift_simulation_transforms_and_badges(self):
        clean_bytes = _sample_jpeg_bytes()
        blurred, b_name, b_mime = transform_image_bytes(clean_bytes, "blur")
        darkened, d_name, d_mime = transform_image_bytes(clean_bytes, "darken")
        wrong, w_name, w_mime = transform_image_bytes(clean_bytes, "wrong_type")
        self.assertEqual(b_mime, "image/jpeg")
        self.assertEqual(d_mime, "image/jpeg")
        self.assertEqual(w_mime, "text/plain")
        self.assertNotEqual(blurred, clean_bytes)
        self.assertNotEqual(darkened, clean_bytes)
        self.assertIn("simulated", b_name)
        self.assertIn("simulated", d_name)
        self.assertIn("simulated", w_name)
        self.assertTrue(len(wrong) > 0)

        with self.assertRaises(ValueError):
            transform_image_bytes(clean_bytes, "unknown_mode")

        label, fg, bg = format_status_badge("awaiting_approval")
        self.assertEqual(label, "[AWAITING APPROVAL]")
        self.assertTrue(fg and bg)

    def test_incident_timeline_separates_rules_and_llm_status(self):
        incident = {
            "incident_id": "inc-12345678",
            "model_id": "flowers",
            "status": "awaiting_approval",
            "created_at": "2027-01-01T10:00:00Z",
            "updated_at": "2027-01-01T10:00:05Z",
            "alert_payload": {"labels": {"alertname": "embedding_drift"}},
            "state": {
                "decision_source": "rules",
                "incident_type": "data_drift",
                "remediation_plan": "retrain_candidate",
                "evidence": ["embedding_auc=0.83"],
                "explanation": None,
                "explanation_status": "unavailable",
            },
        }
        steps = build_incident_timeline(incident)
        self.assertEqual(len(steps), 5)
        self.assertIn("Source=rules", steps[1]["detail"])
        self.assertEqual(steps[2]["status"], "unavailable")
        self.assertEqual(steps[3]["status"], "awaiting_approval")


if __name__ == "__main__":
    unittest.main()
