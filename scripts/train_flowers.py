import hashlib
import logging
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

import mlflow
import tensorflow as tf
from mlflow.tracking import MlflowClient

from app.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
)
from app.model_config import model_registry


logger = logging.getLogger(__name__)
FLOWER_DATASET_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "example_images/flower_photos.tgz"
)
FLOWER_CLASSES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")
TRAINING_EPOCHS = 3
TRAINING_BATCH_SIZE = 32


def _download_and_extract_dataset(dataset_directory: Path) -> None:
    dataset_directory.mkdir(parents=True, exist_ok=True)
    license_path = dataset_directory / "LICENSE.txt"
    class_directories = [dataset_directory / name for name in FLOWER_CLASSES]
    if all(path.is_dir() for path in class_directories) and license_path.is_file():
        return
    if any(path.exists() for path in class_directories) or license_path.exists():
        raise RuntimeError(
            f"Flowers dataset at {dataset_directory} is incomplete; inspect it before retrying"
        )

    archive_path = dataset_directory / "flower_photos.tgz"
    if not archive_path.is_file():
        partial_path = archive_path.with_suffix(".tgz.part")
        with urlopen(FLOWER_DATASET_URL, timeout=120) as response:
            with partial_path.open("wb") as archive_file:
                shutil.copyfileobj(response, archive_file)
        partial_path.replace(archive_path)

    digest = hashlib.sha256()
    with archive_path.open("rb") as archive_file:
        for chunk in iter(lambda: archive_file.read(1024 * 1024), b""):
            digest.update(chunk)
    archive_digest = digest.hexdigest()
    extraction_directory = dataset_directory / "extracted"
    extraction_directory.mkdir(exist_ok=False)
    extraction_root = extraction_directory.resolve()
    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported dataset archive entry: {member.name}")
            member_path = (extraction_directory / member.name).resolve()
            try:
                member_path.relative_to(extraction_root)
            except ValueError as exc:
                raise ValueError(
                    f"Dataset archive contains an unsafe path: {member.name}"
                ) from exc
        archive.extractall(extraction_directory, members=members)

    extracted_dataset = extraction_directory / "flower_photos"
    extracted_license = extracted_dataset / "LICENSE.txt"
    if not extracted_license.is_file():
        raise FileNotFoundError(
            f"Dataset archive did not contain LICENSE.txt: {archive_path}"
        )
    for class_name in FLOWER_CLASSES:
        source = extracted_dataset / class_name
        if not source.is_dir():
            raise FileNotFoundError(
                f"Dataset archive is missing the '{class_name}' class directory"
            )
        shutil.move(str(source), str(dataset_directory / class_name))
    shutil.copy2(extracted_license, license_path)
    shutil.rmtree(extraction_directory)
    logger.info(
        "Downloaded flower_photos archive (sha256=%s); retained %s",
        archive_digest,
        license_path,
    )


def _configure_mlflow() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        client.create_experiment(MLFLOW_EXPERIMENT_NAME)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def train_flowers() -> Path:
    model_config = model_registry.get("flowers")
    if model_config.retraining_method != "keras_dense_head":
        raise ValueError("Flowers config must use the keras_dense_head method")
    if model_config.allowed_actions:
        raise ValueError(
            "Flowers incident retraining must remain disabled during manual handling"
        )
    if model_config.model_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite the existing model: {model_config.model_path}"
        )
    candidate_path = model_config.candidate_model_path
    if candidate_path is None:
        raise ValueError("Flowers config must define candidate_model_path")
    if candidate_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite the existing candidate: {candidate_path}"
        )

    _download_and_extract_dataset(model_config.reference_set)
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        model_config.reference_set,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=model_config.input_size,
        batch_size=TRAINING_BATCH_SIZE,
        label_mode="int",
    )
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        model_config.reference_set,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=model_config.input_size,
        batch_size=TRAINING_BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )
    if tuple(train_dataset.class_names) != model_config.class_names:
        raise ValueError(
            f"Dataset classes {train_dataset.class_names} do not match configured "
            f"classes {model_config.class_names}"
        )

    autotune = tf.data.AUTOTUNE
    train_dataset = train_dataset.prefetch(autotune)
    validation_dataset = validation_dataset.prefetch(autotune)

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(*model_config.input_size, 3),
    )
    backbone.trainable = False
    inputs = tf.keras.Input(shape=(*model_config.input_size, 3))
    features = backbone(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name="flower_pool")(features)
    features = tf.keras.layers.Dropout(0.2, name="flower_dropout")(features)
    outputs = tf.keras.layers.Dense(
        len(model_config.class_names),
        activation="softmax",
        name=model_config.embedding_layer,
    )(features)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    _configure_mlflow()

    class MlflowMetrics(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            for name, value in (logs or {}).items():
                mlflow.log_metric(name, float(value), step=epoch + 1)

    with mlflow.start_run(
        run_name="flowers_efficientnetb0_head",
        tags={
            "model_id": model_config.id,
            "retraining_method": model_config.retraining_method,
            "candidate_only": "true",
        },
    ):
        mlflow.log_params({
            "model_id": model_config.id,
            "base_model": "EfficientNetB0",
            "pretrained_weights": "ImageNet",
            "dataset": "TensorFlow flower_photos",
            "dataset_license": "Retained from the upstream archive in LICENSE.txt",
            "class_names": ",".join(model_config.class_names),
            "input_size": f"{model_config.input_size[0]}x{model_config.input_size[1]}",
            "epochs": TRAINING_EPOCHS,
            "batch_size": TRAINING_BATCH_SIZE,
            "candidate_only": True,
        })
        model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=TRAINING_EPOCHS,
            callbacks=[MlflowMetrics()],
        )
        model.save(candidate_path)
        mlflow.log_artifact(str(candidate_path))

    return candidate_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    output_path = train_flowers()
    print(f"Flowers candidate saved for manual review: {output_path}")
