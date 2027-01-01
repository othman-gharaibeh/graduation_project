import random
import re
from pathlib import Path
from typing import Any
from zipfile import is_zipfile

import h5py
import mlflow
from mlflow.tracking import MlflowClient

from app.config import (
    CANDIDATE_MODEL_DIRECTORY,
    DEFAULT_MODEL_ID,
    LORA_RANK,
    MLFLOW_ARTIFACT_DIRECTORY,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    TRAINING_BATCH_SIZE,
    TRAINING_EPOCHS,
)
from app.model_config import model_registry

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def _validate_dataset(dataset_directory: Path) -> list[str]:
    if not dataset_directory.is_dir():
        raise FileNotFoundError(f"Training dataset directory not found: {dataset_directory}")
    class_names = sorted(path.name for path in dataset_directory.iterdir() if path.is_dir())
    if len(class_names) != 2:
        raise ValueError(
            f"Expected exactly two class directories in {dataset_directory}, found {class_names}"
        )
    return class_names


def _stratified_file_split(
    dataset_directory: Path,
    class_names: list[str],
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    rng = random.Random(seed)
    training: list[tuple[str, int]] = []
    validation: list[tuple[str, int]] = []
    for label, class_name in enumerate(class_names):
        image_paths = sorted(
            path
            for path in (dataset_directory / class_name).rglob("*")
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        )
        if len(image_paths) < 2:
            raise ValueError(
                f"Class '{class_name}' needs at least two images for a train/validation split"
            )
        rng.shuffle(image_paths)
        validation_count = max(1, round(len(image_paths) * validation_fraction))
        if validation_count >= len(image_paths):
            validation_count = len(image_paths) - 1
        validation.extend((str(path), label) for path in image_paths[:validation_count])
        training.extend((str(path), label) for path in image_paths[validation_count:])
    rng.shuffle(training)
    rng.shuffle(validation)
    return training, validation


def _make_image_dataset(
    tf: Any,
    samples: list[tuple[str, int]],
    input_size: tuple[int, int],
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
) -> Any:
    paths, labels = zip(*samples)
    dataset = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if shuffle:
        dataset = dataset.shuffle(len(samples), seed=seed, reshuffle_each_iteration=True)

    def load_image(path: Any, label: Any) -> tuple[Any, Any]:
        image = tf.io.decode_image(
            tf.io.read_file(path),
            channels=3,
            expand_animations=False,
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, input_size)
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return image, tf.reshape(tf.cast(label, tf.float32), (1,))

    return dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _configure_local_mlflow_experiment() -> str:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        MLFLOW_ARTIFACT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        experiment_id = client.create_experiment(
            MLFLOW_EXPERIMENT_NAME,
            artifact_location=MLFLOW_ARTIFACT_DIRECTORY.resolve().as_uri(),
        )
        return experiment_id
    if not experiment.artifact_location.startswith("file:"):
        raise RuntimeError(
            f"MLflow experiment '{MLFLOW_EXPERIMENT_NAME}' has non-local artifact "
            f"location '{experiment.artifact_location}'. Choose a new experiment name "
            "or configure an HTTP MLflow tracking server."
        )
    return experiment.experiment_id


def _model_input_size(model: Any) -> tuple[int, int]:
    shape = model.input_shape
    if isinstance(shape, list):
        raise ValueError("Multi-input models are not supported for this training job")
    height, width = shape[1], shape[2]
    if not isinstance(height, int) or not isinstance(width, int):
        raise ValueError(f"Model input must have fixed image dimensions, got {shape}")
    return height, width


def load_lora_model(base_model_path: Path, rank: int) -> tuple[Any, list[str]]:
    import tensorflow as tf

    if is_zipfile(base_model_path) and base_model_path.suffix != ".keras":
        from keras.src.saving import saving_lib

        with base_model_path.open("rb") as archive:
            model = saving_lib.load_model(archive, compile=False)
    else:
        if h5py.is_hdf5(base_model_path):
            raise ValueError(
                f"{base_model_path} is a legacy HDF5 model with an unsupported Keras config; "
                "use a compatible .keras archive such as fracture_model.keras.zip"
            )
        model = tf.keras.models.load_model(base_model_path, compile=False)

    output_shape = model.output_shape
    if isinstance(output_shape, list) or output_shape[-1] != 1:
        raise ValueError(f"Expected a single-output binary classifier, got {output_shape}")
    model.get_layer("mobilenetv2_1.00_224").trainable = False

    lora_layers = []
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            if not hasattr(layer, "enable_lora"):
                raise RuntimeError(
                    "Installed TensorFlow/Keras does not support Dense.enable_lora; "
                    "install the configured TensorFlow version."
                )
            layer.enable_lora(rank)
            lora_layers.append(layer.name)
    if not lora_layers or not model.trainable_variables:
        raise ValueError("No trainable LoRA weights were found in the selected model")
    return model, lora_layers


def train_candidate(
    model_name: str,
    incident_id: str,
    dataset_directory: Path,
    base_model_path: Path,
) -> Path:
    if model_name != base_model_path.name:
        raise ValueError(
            f"Model '{model_name}' is not allowlisted; expected '{base_model_path.name}'"
        )
    model_config = model_registry.get(DEFAULT_MODEL_ID)
    if "retrain_candidate" not in model_config.allowed_actions:
        raise ValueError(
            f"Model '{DEFAULT_MODEL_ID}' does not allow candidate retraining"
        )
    if model_config.retraining_method != "keras_dense_lora":
        raise ValueError(
            f"Unsupported configured retraining method "
            f"'{model_config.retraining_method}'"
        )
    if model_config.model_path.resolve() != base_model_path.resolve():
        raise ValueError("Base model path does not match the server model config")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", incident_id):
        raise ValueError("Incident ID contains unsupported characters")
    if not base_model_path.is_file():
        raise FileNotFoundError(f"Base model not found: {base_model_path}")
    class_names = _validate_dataset(dataset_directory)

    import tensorflow as tf

    model, lora_layers = load_lora_model(base_model_path, LORA_RANK)
    input_size = _model_input_size(model)

    training_samples, validation_samples = _stratified_file_split(
        dataset_directory,
        class_names,
    )
    train_dataset = _make_image_dataset(
        tf,
        training_samples,
        input_size,
        TRAINING_BATCH_SIZE,
        shuffle=True,
    )
    validation_dataset = _make_image_dataset(
        tf,
        validation_samples,
        input_size,
        TRAINING_BATCH_SIZE,
        shuffle=False,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    CANDIDATE_MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    candidate_path = CANDIDATE_MODEL_DIRECTORY / f"{incident_id}.keras"

    class MlflowMetrics(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            for name, value in (logs or {}).items():
                mlflow.log_metric(name, float(value), step=epoch + 1)

    experiment_id = _configure_local_mlflow_experiment()
    mlflow.set_experiment(experiment_id=experiment_id)
    with mlflow.start_run(
        run_name=f"auto_fix_{incident_id[:8]}",
        tags={"model_id": DEFAULT_MODEL_ID},
    ):
        mlflow.log_params({
            "incident_id": incident_id,
            "model_id": DEFAULT_MODEL_ID,
            "base_model": str(base_model_path),
            "dataset_directory": str(dataset_directory),
            "class_names": ",".join(class_names),
            "strategy": "Keras Dense LoRA",
            "lora_rank": LORA_RANK,
            "lora_layers": ",".join(lora_layers),
            "epochs": TRAINING_EPOCHS,
            "batch_size": TRAINING_BATCH_SIZE,
            "candidate_only": True,
            "dataset_warning": (
                "Dataset path is named test; the stratified validation split is not "
                "an independent test set."
            ),
        })
        model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=TRAINING_EPOCHS,
            callbacks=[MlflowMetrics()],
        )
        model.save(candidate_path)
        mlflow.log_artifact(str(candidate_path))
    print(f"Candidate model saved for review: {candidate_path}")
    return candidate_path
