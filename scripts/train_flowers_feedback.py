import argparse
import json
import re
import sqlite3
from pathlib import Path

import mlflow
import numpy as np
from mlflow.tracking import MlflowClient

from app.config import (
    FEEDBACK_DATABASE,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
)
from app.model_adapters import create_model_adapter
from app.model_config import model_registry


MANIFEST_PATH = Path("data/flower_photos_split_manifest.json")
CLASS_NAMES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")


def load_labelled_features() -> tuple[list[list[float]], list[int]]:
    embeddings = []
    labels = []
    connection = sqlite3.connect(FEEDBACK_DATABASE)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT embedding_json, label
            FROM feedback_cases
            WHERE model_id = 'flowers'
              AND label IS NOT NULL
              AND labelable = 1
            """,
        ).fetchall()
    finally:
        connection.close()
    class_indexes = {name: index for index, name in enumerate(CLASS_NAMES)}
    for row in rows:
        if row["label"] not in class_indexes:
            raise ValueError(
                f"Unknown labelled class '{row['label']}'"
            )
        embedding = json.loads(row["embedding_json"])
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Labelled case has no valid embedding")
        embeddings.append([float(value) for value in embedding])
        labels.append(class_indexes[row["label"]])
    return embeddings, labels


def load_original_training_features() -> tuple[list[list[float]], list[int]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    config = model_registry.get("flowers")
    candidate_path = config.candidate_model_path
    if candidate_path is None or not candidate_path.is_file():
        raise FileNotFoundError(
            f"Flowers candidate model not found: {candidate_path}"
        )
    candidate_config = __import__(
        "dataclasses",
        fromlist=["replace"],
    ).replace(config, model_path=candidate_path)
    adapter = create_model_adapter(candidate_config)
    source = Path(manifest["source"])
    class_indexes = {name: index for index, name in enumerate(CLASS_NAMES)}
    embeddings = []
    labels = []
    for item in manifest["images"]:
        if item["split"] != "training":
            continue
        path = source / item["path"]
        preprocessed = adapter.preprocess(path.read_bytes())
        embeddings.append(adapter.embed(preprocessed))
        labels.append(class_indexes[item["class"]])
    return embeddings, labels


def train_candidate_head(
    original_features: list[list[float]],
    original_labels: list[int],
    labelled_features: list[list[float]],
    labelled_labels: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.linear_model import LogisticRegression

    features = np.asarray(
        original_features + labelled_features,
        dtype=np.float32,
    )
    labels = np.asarray(original_labels + labelled_labels, dtype=int)
    if len(features) < 10:
        raise ValueError("Not enough original plus labelled features")
    if len(set(labels.tolist())) != len(CLASS_NAMES):
        raise ValueError(
            "Feedback retraining requires features covering all five classes"
        )
    classifier = LogisticRegression(
        max_iter=2000,
        random_state=42,
    )
    classifier.fit(features, labels)
    return classifier.coef_.astype(np.float32), classifier.intercept_.astype(np.float32)


def save_candidate_with_new_head(
    weights: np.ndarray,
    intercept: np.ndarray,
    incident_id: str,
) -> Path:
    import tensorflow as tf

    config = model_registry.get("flowers")
    base_candidate = config.candidate_model_path
    if base_candidate is None or not base_candidate.is_file():
        raise FileNotFoundError(
            f"Flowers candidate model not found: {base_candidate}"
        )
    model = tf.keras.models.load_model(base_candidate, compile=False)
    head = model.get_layer("flower_classifier")
    head.set_weights(
        [
            weights.T,
            intercept,
        ]
    )
    candidate_directory = base_candidate.parent / "feedback"
    candidate_directory.mkdir(parents=True, exist_ok=True)
    candidate_path = candidate_directory / f"{incident_id}.keras"
    model.save(candidate_path)
    return candidate_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Retrain the Flowers classifier head from original and labelled features."
    )
    parser.add_argument("--incident", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", args.incident):
        raise SystemExit("Invalid incident ID")

    labelled_features, labelled_labels = load_labelled_features()
    original_features, original_labels = load_original_training_features()
    weights, intercept = train_candidate_head(
        original_features,
        original_labels,
        labelled_features,
        labelled_labels,
    )
    candidate_path = save_candidate_with_new_head(
        weights,
        intercept,
        args.incident,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        client.create_experiment(MLFLOW_EXPERIMENT_NAME)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run(
        run_name=f"flowers_feedback_head_{args.incident[:8]}",
        tags={
            "model_id": "flowers",
            "strategy": "labelled_feature_classifier_head",
            "candidate_only": "true",
        },
    ):
        mlflow.log_params({
            "incident_id": args.incident,
            "original_training_features": len(original_features),
            "labelled_features": len(labelled_features),
            "class_names": ",".join(CLASS_NAMES),
            "candidate_only": True,
            "frozen_test_used": False,
        })
        mlflow.log_artifact(str(candidate_path))
    print(f"Flowers feedback candidate saved: {candidate_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
