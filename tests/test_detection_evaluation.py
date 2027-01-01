import unittest
from pathlib import Path

from scripts.evaluate_detection import _cross_source_for_model


class DetectionEvaluationTests(unittest.TestCase):
    def test_cross_domain_sources_are_model_specific(self):
        self.assertEqual(
            _cross_source_for_model("fracture"),
            Path("data") / "flower_photos",
        )
        self.assertEqual(
            _cross_source_for_model("flowers"),
            Path("models") / "test",
        )

    def test_unknown_model_has_no_cross_domain_source(self):
        with self.assertRaisesRegex(ValueError, "Unknown model id"):
            _cross_source_for_model("unknown")


if __name__ == "__main__":
    unittest.main()
