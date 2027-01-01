import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.model_config import model_registry
from app.remediation import execute_allowlisted_action
from tests.test_support import isolated_directory


class RemediationTests(unittest.TestCase):
    def test_fracture_retraining_is_disabled(self):
        with isolated_directory() as directory:
            script = directory / "configured_script.py"
            with patch(
                "app.remediation.subprocess.run",
                return_value=SimpleNamespace(
                    returncode=0,
                    stdout="candidate saved",
                    stderr="",
                ),
            ) as run:
                result = execute_allowlisted_action(
                    "retrain_candidate",
                    "incident-123",
                    model_registry.get("fracture"),
                    script,
                )

        self.assertEqual(result.status, "manual_action_required")
        run.assert_not_called()

    def test_flowers_retrain_action_runs_configured_feedback_script(self):
        with patch(
            "app.remediation.subprocess.run",
            return_value=SimpleNamespace(
                returncode=0,
                stdout="candidate",
                stderr="",
            ),
        ) as run:
            result = execute_allowlisted_action(
                "retrain_candidate",
                "incident-123",
                model_registry.get("flowers"),
            )

        self.assertEqual(result.status, "resolved")
        self.assertEqual(
            run.call_args.args[0][0:4],
            [sys.executable, "-m", "scripts.train_flowers_feedback", "--incident"],
        )

    def test_unknown_action_does_not_execute_a_command(self):
        with patch("app.remediation.subprocess.run") as run:
            result = execute_allowlisted_action(
                "python shutdown",
                "incident-123",
                model_registry.get("fracture"),
            )

        self.assertEqual(result.status, "manual_action_required")
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
