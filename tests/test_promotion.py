import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import mlflow
from mlflow.tracking import MlflowClient

import scripts.promote_flowers as promote_flowers
import scripts.rollback_flowers as rollback_flowers
from scripts.promote_flowers import promotion_gate
from tests.test_support import isolated_directory


CLASS_NAMES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")


def _metrics(accuracy: float, recall_overrides: dict | None = None) -> dict:
    recall = {name: accuracy for name in CLASS_NAMES}
    if recall_overrides:
        recall.update(recall_overrides)
    return {
        "accuracy": accuracy,
        "per_class_recall": recall,
        "frozen_test_samples": 100,
    }


class PromotionGateTests(unittest.TestCase):
    def test_gate_requires_accuracy_gain_and_no_recall_loss(self):
        current_recall = {name: 0.80 for name in CLASS_NAMES}
        candidate_recall = {name: 0.81 for name in CLASS_NAMES}
        candidate_recall["roses"] = 0.79

        allowed, worse = promotion_gate(
            {"accuracy": 0.80, "per_class_recall": current_recall},
            {"accuracy": 0.81, "per_class_recall": candidate_recall},
        )

        self.assertFalse(allowed)
        self.assertEqual(worse, ["roses"])

    def test_gate_passes_only_when_both_rules_hold(self):
        current_recall = {name: 0.80 for name in CLASS_NAMES}
        candidate_recall = {name: 0.81 for name in CLASS_NAMES}
        allowed, worse = promotion_gate(
            {"accuracy": 0.80, "per_class_recall": current_recall},
            {"accuracy": 0.82, "per_class_recall": candidate_recall},
        )
        self.assertTrue(allowed)
        self.assertEqual(worse, [])

    def test_gate_rejects_lower_or_equal_accuracy(self):
        allowed_lower, worse_lower = promotion_gate(
            _metrics(0.85),
            _metrics(0.84, {name: 0.85 for name in CLASS_NAMES}),
        )
        allowed_equal, worse_equal = promotion_gate(
            _metrics(0.85),
            _metrics(0.85),
        )
        self.assertFalse(allowed_lower)
        self.assertEqual(worse_lower, [])
        self.assertFalse(allowed_equal)
        self.assertEqual(worse_equal, [])


class PromotionAndRollbackWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory_context = isolated_directory()
        self.root = self.directory_context.__enter__()
        self.original_tracking_uri = mlflow.get_tracking_uri()

        self.tracking_uri = f"sqlite:///{(self.root / 'mlflow.db').as_posix()}"
        self.artifact_location = (self.root / "mlartifacts").resolve().as_uri()
        self.experiment_name = "test_flowers_promotion"
        self.client = MlflowClient(tracking_uri=self.tracking_uri)
        self.client.create_experiment(
            self.experiment_name,
            artifact_location=self.artifact_location,
        )

        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(
            json.dumps({"source": str(self.root), "images": []}),
            encoding="utf-8",
        )
        self.serving_path = self.root / "serving" / "flower_efficientnetb0.keras"
        self.serving_path.parent.mkdir(parents=True, exist_ok=True)
        self.serving_path.write_bytes(b"champion-v0")

        self.candidate_v1 = self.root / "candidates" / "cand_v1.keras"
        self.candidate_v1.parent.mkdir(parents=True, exist_ok=True)
        self.candidate_v1.write_bytes(b"champion-v1")

        self.candidate_worse = self.root / "candidates" / "cand_worse.keras"
        self.candidate_worse.write_bytes(b"worse-model")

        self.candidate_recall_drop = self.root / "candidates" / "cand_recall_drop.keras"
        self.candidate_recall_drop.write_bytes(b"recall-drop-model")

        self.candidate_v2 = self.root / "candidates" / "cand_v2.keras"
        self.candidate_v2.write_bytes(b"champion-v2")

        self.fake_config = SimpleNamespace(
            id="flowers",
            model_path=self.serving_path,
            candidate_model_path=self.candidate_v1,
        )
        self.fake_registry = SimpleNamespace(get=lambda model_id: self.fake_config)
        self.scores = {
            self.serving_path: _metrics(0.80),
            self.candidate_v1: _metrics(0.90),
            self.candidate_worse: _metrics(0.85),
            self.candidate_recall_drop: _metrics(0.93, {"roses": 0.89}),
            self.candidate_v2: _metrics(0.94),
        }

        self.patches = [
            patch.object(promote_flowers, "MLFLOW_TRACKING_URI", self.tracking_uri),
            patch.object(promote_flowers, "MLFLOW_EXPERIMENT_NAME", self.experiment_name),
            patch.object(promote_flowers, "MANIFEST_PATH", self.manifest_path),
            patch.object(promote_flowers, "model_registry", self.fake_registry),
            patch.object(
                promote_flowers,
                "evaluate",
                side_effect=lambda path, manifest: self.scores[path],
            ),
            patch.object(rollback_flowers, "MLFLOW_TRACKING_URI", self.tracking_uri),
            patch.object(rollback_flowers, "model_registry", self.fake_registry),
        ]
        for active_patch in self.patches:
            active_patch.start()

    def tearDown(self):
        for active_patch in reversed(self.patches):
            active_patch.stop()
        mlflow.set_tracking_uri(self.original_tracking_uri)
        for subclient in (
            self.client._tracking_client,
            self.client._get_registry_client(),
        ):
            store = getattr(subclient, "store", None)
            dispose = getattr(store, "_dispose_engine", None)
            engine = getattr(store, "engine", None)
            if callable(dispose):
                dispose()
            elif engine is not None:
                engine.dispose()
        self.directory_context.__exit__(None, None, None)

    def _run_promote(self, candidate_path, promote: bool = True) -> tuple[int, dict]:
        argv = ["promote_flowers.py", "--candidate", str(candidate_path)]
        if promote:
            argv.append("--promote")
        output = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(output):
            exit_code = promote_flowers.main()
        return exit_code, json.loads(output.getvalue())

    def _run_rollback(self, version: str | int) -> tuple[int, dict]:
        argv = ["rollback_flowers.py", "--version", str(version)]
        output = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(output):
            exit_code = rollback_flowers.main()
        return exit_code, json.loads(output.getvalue())

    def test_promote_accepts_better_candidate_and_updates_aliases(self):
        exit_code, report = self._run_promote(self.candidate_v1, promote=True)

        self.assertEqual(exit_code, 0)
        self.assertTrue(report["beats_current"])
        self.assertTrue(report["promotion_allowed"])
        self.assertTrue(report["promoted"])
        self.assertEqual(report["worse_classes"], [])
        self.assertEqual(self.serving_path.read_bytes(), b"champion-v1")

        current_version = self.client.get_model_version_by_alias(
            promote_flowers.REGISTERED_MODEL_NAME,
            "current",
        )
        candidate_version = self.client.get_model_version_by_alias(
            promote_flowers.REGISTERED_MODEL_NAME,
            "candidate",
        )
        self.assertEqual(current_version.version, report["model_version"])
        self.assertEqual(candidate_version.version, report["model_version"])

    def test_promote_rejects_worse_candidate_without_touching_champion(self):
        first_code, first_report = self._run_promote(self.candidate_v1, promote=True)
        self.assertEqual(first_code, 0)
        self.scores[self.serving_path] = _metrics(0.90)

        exit_code, report = self._run_promote(self.candidate_worse, promote=True)

        self.assertEqual(exit_code, 2)
        self.assertFalse(report["beats_current"])
        self.assertFalse(report["promotion_allowed"])
        self.assertFalse(report["promoted"])
        self.assertEqual(self.serving_path.read_bytes(), b"champion-v1")
        current_version = self.client.get_model_version_by_alias(
            promote_flowers.REGISTERED_MODEL_NAME,
            "current",
        )
        self.assertEqual(current_version.version, first_report["model_version"])
        versions = self.client.search_model_versions(
            f"name='{promote_flowers.REGISTERED_MODEL_NAME}'"
        )
        self.assertEqual(len(versions), 1)

    def test_promote_rejects_candidate_that_loses_recall_on_any_class(self):
        first_code, first_report = self._run_promote(self.candidate_v1, promote=True)
        self.assertEqual(first_code, 0)
        self.scores[self.serving_path] = _metrics(0.90)

        exit_code, report = self._run_promote(self.candidate_recall_drop, promote=True)

        self.assertEqual(exit_code, 2)
        self.assertTrue(report["beats_current"])
        self.assertFalse(report["promotion_allowed"])
        self.assertFalse(report["promoted"])
        self.assertEqual(report["worse_classes"], ["roses"])
        self.assertEqual(self.serving_path.read_bytes(), b"champion-v1")
        current_version = self.client.get_model_version_by_alias(
            promote_flowers.REGISTERED_MODEL_NAME,
            "current",
        )
        self.assertEqual(current_version.version, first_report["model_version"])

    def test_rollback_restores_previous_champion_alias_and_model_file(self):
        first_code, first_report = self._run_promote(self.candidate_v1, promote=True)
        self.assertEqual(first_code, 0)
        self.scores[self.serving_path] = _metrics(0.90)

        second_code, second_report = self._run_promote(self.candidate_v2, promote=True)
        self.assertEqual(second_code, 0)
        self.assertEqual(self.serving_path.read_bytes(), b"champion-v2")
        self.assertNotEqual(first_report["model_version"], second_report["model_version"])

        rollback_code, rollback_report = self._run_rollback(first_report["model_version"])

        self.assertEqual(rollback_code, 0)
        self.assertEqual(rollback_report["version"], first_report["model_version"])
        self.assertEqual(self.serving_path.read_bytes(), b"champion-v1")
        current_version = self.client.get_model_version_by_alias(
            promote_flowers.REGISTERED_MODEL_NAME,
            "current",
        )
        self.assertEqual(current_version.version, first_report["model_version"])


if __name__ == "__main__":
    unittest.main()
