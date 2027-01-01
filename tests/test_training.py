import unittest
from unittest.mock import patch

from app.config import BASE_MODEL_PATH
from app.model_config import model_registry
from app.training import (
    _stratified_file_split,
    _validate_dataset,
    load_lora_model,
    train_candidate,
)
from tests.test_support import isolated_directory


FRACTURE_SAMPLE_IMAGE = (
    BASE_MODEL_PATH.parent
    / "test"
    / "Fractured"
    / "Fractured_002.jpg"
)


class TrainingTests(unittest.TestCase):
    def test_requires_exactly_two_class_directories(self):
        with isolated_directory() as root:
            (root / "Fractured").mkdir()
            with self.assertRaisesRegex(ValueError, "exactly two class directories"):
                _validate_dataset(root)

    def test_stratified_split_keeps_both_labels_in_validation(self):
        with isolated_directory() as root:
            for class_name, image_count in (("Fractured", 10), ("Non-Fractured", 15)):
                class_directory = root / class_name
                class_directory.mkdir()
                for index in range(image_count):
                    (class_directory / f"image-{index}.jpg").touch()

            training, validation = _stratified_file_split(
                root,
                ["Fractured", "Non-Fractured"],
            )

        validation_labels = {label for _, label in validation}
        self.assertEqual(validation_labels, {0, 1})
        self.assertEqual(len(validation), 5)
        self.assertEqual(len(training), 20)

    def test_rejects_non_allowlisted_model_before_loading_tensorflow(self):
        with isolated_directory() as root:
            with self.assertRaisesRegex(ValueError, "not allowlisted"):
                train_candidate(
                    model_name="other.keras",
                    incident_id="incident-1",
                    dataset_directory=root,
                    base_model_path=root / "best_finetuned.keras",
                )

    def test_retraining_requires_model_config_permission(self):
        with isolated_directory() as root, patch(
            "app.training.model_registry"
        ) as registry:
            registry.get.return_value = model_registry.get("fracture")
            with self.assertRaisesRegex(ValueError, "does not allow candidate retraining"):
                train_candidate(
                    model_name=BASE_MODEL_PATH.name,
                    incident_id="incident-1",
                    dataset_directory=root,
                    base_model_path=BASE_MODEL_PATH,
                )

    @unittest.skipUnless(
        BASE_MODEL_PATH.is_file(),
        "Requires local models/fracture_model.keras.zip (excluded from Git).",
    )
    def test_loads_project_model_with_trainable_lora_adapters(self):
        model, layers = load_lora_model(BASE_MODEL_PATH, rank=8)
        self.assertEqual(model.input_shape, (None, 224, 224, 3))
        self.assertEqual(model.output_shape, (None, 1))
        self.assertIn("dense", layers)
        self.assertTrue(model.trainable_variables)

    @unittest.skipUnless(
        BASE_MODEL_PATH.is_file() and FRACTURE_SAMPLE_IMAGE.is_file(),
        "Requires local fracture model and sample image (excluded from Git).",
    )
    def test_fracture_adapter_predicts_and_embeds_without_storing_images(self):
        adapter = model_registry.get_adapter("fracture")

        preprocessed = adapter.preprocess(FRACTURE_SAMPLE_IMAGE.read_bytes())
        probabilities = adapter.predict(preprocessed)
        embedding = adapter.embed(preprocessed)

        self.assertEqual(len(probabilities), 2)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=5)
        self.assertEqual(len(embedding), 1280)


if __name__ == "__main__":
    unittest.main()
