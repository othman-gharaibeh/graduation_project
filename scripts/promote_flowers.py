import argparse
import json
import shutil
from pathlib import Path

import mlflow
import numpy as np
import tensorflow as tf
from mlflow.tracking import MlflowClient

from app.config import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI
from app.model_config import model_registry


MANIFEST_PATH = Path("data/flower_photos_split_manifest.json")
CLASS_NAMES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")
REGISTERED_MODEL_NAME = "flowers_classifier"


def promotion_gate(current: dict, candidate: dict) -> tuple[bool, list[str]]:
    worse_classes = [
        class_name
        for class_name in CLASS_NAMES
        if candidate["per_class_recall"][class_name]
        < current["per_class_recall"][class_name]
    ]
    beats_current = candidate["accuracy"] > current["accuracy"]
    return beats_current and not worse_classes, worse_classes


def evaluate(model_path: Path, manifest: dict) -> dict:
    model = tf.keras.models.load_model(model_path, compile=False)
    source = Path(manifest["source"])
    correct = [0] * len(CLASS_NAMES)
    totals = [0] * len(CLASS_NAMES)
    for item in manifest["images"]:
        if item["split"] != "frozen_test":
            continue
        image = tf.io.decode_image(
            (source / item["path"]).read_bytes(),
            channels=3,
            expand_animations=False,
        )
        image = tf.image.resize(image, (224, 224))
        image = tf.keras.applications.efficientnet.preprocess_input(image)
        probabilities = model(
            tf.expand_dims(image, 0),
            training=False,
        ).numpy()[0]
        predicted = int(np.argmax(probabilities))
        actual = CLASS_NAMES.index(item["class"])
        totals[actual] += 1
        if predicted == actual:
            correct[actual] += 1
    recall = {
        class_name: (
            correct[index] / totals[index]
            if totals[index]
            else 0.0
        )
        for index, class_name in enumerate(CLASS_NAMES)
    }
    accuracy = sum(correct) / sum(totals)
    return {
        "accuracy": accuracy,
        "per_class_recall": recall,
        "frozen_test_samples": sum(totals),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate and manually promote a Flowers candidate."
    )
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    if not args.candidate.is_file():
        raise SystemExit(f"Candidate model not found: {args.candidate}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    config = model_registry.get("flowers")
    current_path = config.model_path
    if not current_path.is_file():
        current_path = config.candidate_model_path
    if current_path is None or not current_path.is_file():
        raise SystemExit("No current Flowers model is available for comparison")

    current = evaluate(current_path, manifest)
    candidate = evaluate(args.candidate, manifest)
    beats_current = candidate["accuracy"] > current["accuracy"]
    promotion_allowed, worse_classes = promotion_gate(current, candidate)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        client.create_experiment(MLFLOW_EXPERIMENT_NAME)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    report = {
        "current": current,
        "candidate": candidate,
        "beats_current": beats_current,
        "worse_classes": worse_classes,
        "promotion_allowed": promotion_allowed,
        "promoted": False,
    }
    if args.promote:
        if not promotion_allowed:
            print(json.dumps(report, indent=2, sort_keys=True))
            return 2
        with mlflow.start_run(run_name="flowers_manual_promotion") as run:
            mlflow.log_metrics({
                "current_accuracy": current["accuracy"],
                "candidate_accuracy": candidate["accuracy"],
                **{
                    f"current_recall_{name}": current["per_class_recall"][name]
                    for name in CLASS_NAMES
                },
                **{
                    f"candidate_recall_{name}": candidate["per_class_recall"][name]
                    for name in CLASS_NAMES
                },
            })
            mlflow.log_artifact(str(args.candidate))

        try:
            client.get_registered_model(REGISTERED_MODEL_NAME)
        except Exception:
            client.create_registered_model(REGISTERED_MODEL_NAME)
        model_version = client.create_model_version(
            name=REGISTERED_MODEL_NAME,
            source=args.candidate.resolve().as_uri(),
            run_id=run.info.run_id,
        )
        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME,
            "candidate",
            model_version.version,
        )
        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME,
            "current",
            model_version.version,
        )
        config.model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.candidate, config.model_path)
        report["promoted"] = True
        report["model_version"] = model_version.version

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
