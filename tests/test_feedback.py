import unittest
from pathlib import Path

from app.feedback import FeedbackStore
from tests.test_support import isolated_directory


class FeedbackStoreTests(unittest.TestCase):
    def test_flower_case_is_labelled_and_server_image_is_deleted(self):
        with isolated_directory() as directory:
            store = FeedbackStore(
                directory / "feedback.db",
                directory / "flagged",
            )
            case = store.create_case(
                "incident-1",
                "flowers",
                "flowers-v1",
                [0.1, 0.2, 0.3],
                True,
                b"server-generated-image-content",
            )
            case_id = case["case_id"]
            case_path = directory / "flagged" / case_id
            self.assertTrue(case["labelable"])
            self.assertTrue(case_path.is_file())

            labelled = store.label_case(case_id, "sunflowers")

            self.assertEqual(labelled["label"], "sunflowers")
            self.assertTrue(labelled["image_deleted"])
            self.assertFalse(case_path.exists())
            self.assertEqual(
                store.get_case(case_id)["embedding"],
                [0.1, 0.2, 0.3],
            )

    def test_fracture_case_is_not_labelable_when_storage_is_off(self):
        with isolated_directory() as directory:
            store = FeedbackStore(
                directory / "feedback.db",
                directory / "flagged",
            )
            case = store.create_case(
                "incident-2",
                "fracture",
                "fracture-v1",
                [0.4, 0.5],
                False,
                None,
            )
            self.assertFalse(case["labelable"])
            self.assertIsNone(case["label"])
            with self.assertRaisesRegex(ValueError, "not labelable"):
                store.label_case(case["case_id"], "Fractured")


if __name__ == "__main__":
    unittest.main()
