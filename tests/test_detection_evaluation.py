import unittest

from scripts.evaluate_detection import _cross_source_for_model


class DetectionEvaluationTests(unittest.TestCase):
    def test_cross_domain_sources_are_model_specific(self):
        self.assertEqual(
            str(_cross_source_for_model("fracture")),
            "data\\flower_photos",
        )
        self.assertEqual(
            str(_cross_source_for_model("flowers")),
            "models\\test",
        )

    def test_unknown_model_has_no_cross_domain_source(self):
        with self.assertRaisesRegex(ValueError, "Unknown model id"):
            _cross_source_for_model("unknown")


if __name__ == "__main__":
    unittest.main()
