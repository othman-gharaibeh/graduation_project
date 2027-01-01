import json
import random
from pathlib import Path

import mlflow
import tensorflow as tf
from mlflow.tracking import MlflowClient

from app.config import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI
from app.model_config import model_registry


MANIFEST_PATH = Path("data/flower_photos_split_manifest.json")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def verify_split() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    seen: dict[str, str] = {}
    for item in manifest["images"]:
        image_hash = item["sha256"]
        split = item["split"]
        if split not in ("training", "validation", "frozen_test"):
            raise ValueError(f"Invalid split '{split}'")
        if image_hash in seen and seen[image_hash] != split:
            raise ValueError(
                f"Frozen-test/training hash overlap: {image_hash}"
            )
        seen[image_hash] = split
    return manifest


def load_samples(manifest: dict, split: str) -> list[tuple[str, int]]:
    root = Path(manifest["source"])
    class_names = tuple(
        item["class"]
        for item in manifest["images"]
        if item["split"] == split
    )
    class_indexes = {
        class_name: index
        for index, class_name in enumerate(
            ("daisy", "dandelion", "roses", "sunflowers", "tulips")
        )
    }
    samples = []
    for item in manifest["images"]:
        if item["split"] != split:
            continue
        path = root / item["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing split image: {path}")
        samples.append((str(path), class_indexes[item["class"]]))
    rng = random.Random(manifest["seed"])
    rng.shuffle(samples)
    return samples


def make_dataset(samples: list[tuple[str, int]], batch_size: int, shuffle: bool):
    paths, labels = zip(*samples)
    dataset = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if shuffle:
        dataset = dataset.shuffle(len(samples), seed=42, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.io.decode_image(
            tf.io.read_file(path),
            channels=3,
            expand_animations=False,
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (224, 224))
        image = tf.keras.applications.efficientnet.preprocess_input(image)
        return image, tf.one_hot(label, 5)

    return dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(
        batch_size
    ).prefetch(tf.data.AUTOTUNE)


def main() -> int:
    manifest = verify_split()
    train_samples = load_samples(manifest, "training")
    validation_samples = load_samples(manifest, "validation")
    test_samples = load_samples(manifest, "frozen_test")
    if not train_samples or not validation_samples or not test_samples:
        raise SystemExit("All three splits must contain images")

    base_config = model_registry.get("flowers")
    if base_config.candidate_model_path is None:
        raise SystemExit("Flowers candidate path is missing")
    candidate_path = (
        base_config.candidate_model_path.parent
        / "flower_efficientnetb0_clean_split.keras"
        if base_config.candidate_model_path is not None
        else None
    )

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )
    backbone.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    features = backbone(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name="flower_pool")(features)
    features = tf.keras.layers.Dropout(0.2, name="flower_dropout")(features)
    outputs = tf.keras.layers.Dense(
        5,
        activation="softmax",
        name="flower_classifier",
    )(features)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    train_dataset = make_dataset(train_samples, 32, True)
    validation_dataset = make_dataset(validation_samples, 32, False)
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    if candidate_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing champion candidate: {candidate_path}"
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        client.create_experiment(MLFLOW_EXPERIMENT_NAME)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    class MlflowMetrics(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            for name, value in (logs or {}).items():
                mlflow.log_metric(name, float(value), step=epoch + 1)

    with mlflow.start_run(
        run_name="flowers_clean_split_fresh_head",
        tags={
            "model_id": "flowers",
            "training_source": "70-10-20_manifest",
            "fresh_classifier_head": "true",
            "frozen_test_used_for_training": "false",
        },
    ):
        mlflow.log_params({
            "training_samples": len(train_samples),
            "validation_samples": len(validation_samples),
            "frozen_test_samples": len(test_samples),
            "training_split": "70%",
            "validation_split": "10%",
            "frozen_test_split": "20%",
            "manifest": str(MANIFEST_PATH),
            "fresh_head": True,
            "base_weights": "imagenet",
        })
        model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=3,
            callbacks=[MlflowMetrics()],
        )
        model.save(candidate_path)
        mlflow.log_artifact(str(candidate_path))
        mlflow.log_artifact(str(MANIFEST_PATH))

    print(
        f"Fresh Flowers head saved for promotion review: {candidate_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
