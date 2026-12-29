import unittest

from app.config import BASE_MODEL_PATH
from app.training import (
    _stratified_file_split,
    _validate_dataset,
    load_lora_model,
    train_candidate,
)
from tests.test_support import isolated_directory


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

    def test_loads_project_model_with_trainable_lora_adapters(self):
        model, layers = load_lora_model(BASE_MODEL_PATH, rank=8)
        self.assertEqual(model.input_shape, (None, 224, 224, 3))
        self.assertEqual(model.output_shape, (None, 1))
        self.assertIn("dense", layers)
        self.assertTrue(model.trainable_variables)


if __name__ == "__main__":
    unittest.main()
