import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import scripts.train_flowers_feedback as feedback_training
from app.feedback import FeedbackStore
from app.model_config import model_registry
from tests.test_support import isolated_directory


class FlowersFeedbackTrainingTests(unittest.TestCase):
    def test_load_labelled_features_filters_to_labelled_flowers_cases(self):
        with isolated_directory() as root:
            db_path = root / "feedback.db"
            store = FeedbackStore(db_path, root / "flagged_images")

            labelled_flower = store.create_case(
                incident_id="inc-1",
                model_id="flowers",
                model_version="v1",
                embedding=[0.1, 0.2, 0.3],
                labelable=True,
                image_bytes=b"img-1",
            )
            store.label_case(labelled_flower["case_id"], "roses")

            store.create_case(
                incident_id="inc-2",
                model_id="flowers",
                model_version="v1",
                embedding=[0.4, 0.5, 0.6],
                labelable=True,
                image_bytes=b"img-2",
            )
            store.create_case(
                incident_id="inc-3",
                model_id="fracture",
                model_version="v1",
                embedding=[0.7, 0.8, 0.9],
                labelable=False,
            )

            with patch.object(feedback_training, "FEEDBACK_DATABASE", db_path):
                features, labels = feedback_training.load_labelled_features()

        self.assertEqual(features, [[0.1, 0.2, 0.3]])
        self.assertEqual(labels, [feedback_training.CLASS_NAMES.index("roses")])

    def test_load_labelled_features_rejects_unknown_class(self):
        with isolated_directory() as root:
            db_path = root / "feedback.db"
            store = FeedbackStore(db_path, root / "flagged_images")
            case = store.create_case(
                incident_id="inc-1",
                model_id="flowers",
                model_version="v1",
                embedding=[0.1, 0.2],
                labelable=True,
                image_bytes=b"img-1",
            )
            store.label_case(case["case_id"], "orchid")

            with patch.object(feedback_training, "FEEDBACK_DATABASE", db_path):
                with self.assertRaisesRegex(ValueError, "Unknown labelled class"):
                    feedback_training.load_labelled_features()

    def test_load_original_training_features_uses_training_split_only(self):
        with isolated_directory() as root:
            for name in ("train.jpg", "val.jpg", "frozen.jpg"):
                (root / name).write_bytes(name.encode("utf-8"))
            candidate_path = root / "candidate.keras"
            candidate_path.write_bytes(b"placeholder")
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "source": str(root),
                        "images": [
                            {"split": "training", "path": "train.jpg", "class": "daisy"},
                            {"split": "validation", "path": "val.jpg", "class": "roses"},
                            {"split": "frozen_test", "path": "frozen.jpg", "class": "tulips"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            seen_bytes = []

            def fake_preprocess(raw: bytes) -> bytes:
                seen_bytes.append(raw)
                return raw

            fake_adapter = SimpleNamespace(
                preprocess=fake_preprocess,
                embed=lambda preprocessed: [float(len(preprocessed))],
            )
            base_config = model_registry.get("flowers")
            flowers_config = replace(base_config, candidate_model_path=candidate_path)
            with (
                patch.object(feedback_training, "MANIFEST_PATH", manifest_path),
                patch.object(
                    feedback_training,
                    "model_registry",
                    SimpleNamespace(get=lambda model_id: flowers_config),
                ),
                patch.object(
                    feedback_training,
                    "create_model_adapter",
                    return_value=fake_adapter,
                ),
            ):
                features, labels = feedback_training.load_original_training_features()

        self.assertEqual(seen_bytes, [b"train.jpg"])
        self.assertEqual(features, [[float(len(b"train.jpg"))]])
        self.assertEqual(labels, [feedback_training.CLASS_NAMES.index("daisy")])

    def test_train_candidate_head_validates_and_returns_expected_shapes(self):
        with self.assertRaisesRegex(ValueError, "Not enough"):
            feedback_training.train_candidate_head(
                [[0.0, 0.0]],
                [0],
                [[1.0, 1.0]],
                [1],
            )

        with self.assertRaisesRegex(ValueError, "all five classes"):
            feedback_training.train_candidate_head(
                [[float(i), 0.0] for i in range(10)],
                [i % 4 for i in range(10)],
                [],
                [],
            )

        rng = np.random.default_rng(42)
        features = []
        labels = []
        for class_index in range(5):
            center = np.zeros(6, dtype=np.float32)
            center[class_index] = 3.0
            for _ in range(3):
                features.append((center + rng.normal(0, 0.1, size=6)).tolist())
                labels.append(class_index)

        weights, intercept = feedback_training.train_candidate_head(
            features[:10],
            labels[:10],
            features[10:],
            labels[10:],
        )
        self.assertEqual(weights.shape, (5, 6))
        self.assertEqual(intercept.shape, (5,))
        self.assertEqual(weights.dtype, np.float32)
        self.assertEqual(intercept.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
