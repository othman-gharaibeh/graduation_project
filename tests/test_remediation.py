import unittest

from app.remediation import execute_allowlisted_command
from tests.test_support import isolated_directory


class RemediationTests(unittest.TestCase):
    def test_rejects_extra_arguments_and_shell_prefixes(self):
        with isolated_directory() as directory:
            script = directory / "lora_finetune.py"
            script.write_text("", encoding="utf-8")

            self.assertEqual(
                execute_allowlisted_command(
                    "python lora_finetune.py --model demo --incident 123 && shutdown",
                    script,
                ).status,
                "manual_action_required",
            )

    def test_rejects_wrong_command(self):
        with isolated_directory() as directory:
            script = directory / "lora_finetune.py"

            self.assertEqual(
                execute_allowlisted_command(
                    "python other_script.py --model demo --incident 123",
                    script,
                ).status,
                "manual_action_required",
            )


if __name__ == "__main__":
    unittest.main()
