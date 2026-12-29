import json
import unittest

from app.model_metadata import build_model_context
from tests.test_support import isolated_directory


class ModelMetadataTests(unittest.TestCase):
    def test_missing_directory_returns_structured_error(self):
        with isolated_directory() as directory:
            result = json.loads(
                build_model_context(
                    {"annotations": {"summary": "latency"}},
                    directory / "missing",
                )
            )

        self.assertIn("error", result)


if __name__ == "__main__":
    unittest.main()
