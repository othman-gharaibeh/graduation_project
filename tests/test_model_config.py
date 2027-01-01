import unittest

from app.model_config import UnknownModelError, model_registry


class ModelConfigTests(unittest.TestCase):
    def test_loads_model_specific_classes_adapters_and_permissions(self):
        fracture = model_registry.get("fracture")
        flowers = model_registry.get("flowers")

        self.assertEqual(fracture.class_names, ("Fractured", "Non-Fractured"))
        self.assertEqual(fracture.adapter, "fracture_mobilenet")
        self.assertEqual(fracture.allowed_actions, frozenset())
        self.assertEqual(fracture.retraining_method, "manual")
        self.assertFalse(fracture.keep_flagged_images)

        self.assertEqual(
            flowers.class_names,
            ("daisy", "dandelion", "roses", "sunflowers", "tulips"),
        )
        self.assertEqual(flowers.adapter, "efficientnet_b0")
        self.assertEqual(flowers.model_path.name, "flower_efficientnetb0.keras")
        self.assertEqual(
            flowers.candidate_model_path.name,
            "flower_efficientnetb0_clean_split.keras",
        )
        self.assertIn("retrain_candidate", flowers.allowed_actions)
        self.assertEqual(flowers.retraining_method, "keras_dense_head")
        self.assertTrue(flowers.keep_flagged_images)

    def test_unknown_model_id_is_not_resolved_as_a_path(self):
        with self.assertRaises(UnknownModelError):
            model_registry.get("../models/fracture_model.keras.zip")


if __name__ == "__main__":
    unittest.main()
