"""Compare plain head retraining vs Dense LoRA on Flowers (train/val only).

Never reads frozen_test images, never modifies MLflow aliases, and never
touches the serving model or existing candidate checkpoint.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from app.config import LORA_RANK
from app.model_config import model_registry


MANIFEST_PATH = Path("data/flower_photos_split_manifest.json")
RESULTS_JSON_PATH = Path("docs/stage3_lora_vs_head_results.json")
CLASS_NAMES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")
SEEDS = (42, 43, 44)
EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
DROPOUT_RATE = 0.2


def verify_manifest_no_overlap(manifest: dict) -> None:
    seen: dict[str, str] = {}
    for item in manifest["images"]:
        image_hash = item["sha256"]
        split = item["split"]
        if split not in ("training", "validation", "frozen_test"):
            raise ValueError(f"Invalid split '{split}'")
        if image_hash in seen and seen[image_hash] != split:
            raise ValueError(f"Hash overlap across splits: {image_hash}")
        seen[image_hash] = split


def extract_split_features(
    feature_extractor: tf.keras.Model,
    manifest: dict,
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    if split not in ("training", "validation"):
        raise ValueError(f"Refusing to read disallowed split '{split}'")
    source = Path(manifest["source"])
    class_indexes = {name: index for index, name in enumerate(CLASS_NAMES)}
    paths: list[str] = []
    labels: list[int] = []
    for item in manifest["images"]:
        if item["split"] != split:
            continue
        image_path = source / item["path"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image: {image_path}")
        paths.append(str(image_path))
        labels.append(class_indexes[item["class"]])

    dataset = tf.data.Dataset.from_tensor_slices(paths)

    def load_image(path: tf.Tensor) -> tf.Tensor:
        image = tf.io.decode_image(
            tf.io.read_file(path),
            channels=3,
            expand_animations=False,
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (224, 224))
        return tf.keras.applications.efficientnet.preprocess_input(image)

    batched = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE)
    features = feature_extractor.predict(batched, verbose=0).astype(np.float32)
    return features, np.asarray(labels, dtype=np.int32)


def evaluate_predictions(probabilities: np.ndarray, y_true: np.ndarray) -> dict:
    predicted = np.argmax(probabilities, axis=1)
    accuracy = float(np.mean(predicted == y_true))
    per_class_recall: dict[str, float] = {}
    for index, class_name in enumerate(CLASS_NAMES):
        mask = y_true == index
        total = int(np.sum(mask))
        per_class_recall[class_name] = (
            float(np.mean(predicted[mask] == index)) if total > 0 else 0.0
        )
    return {
        "accuracy": accuracy,
        "per_class_recall": per_class_recall,
    }


def build_head_model(
    input_dim: int,
    starting_weights: list[np.ndarray],
    method: str,
) -> tuple[tf.keras.Model, int]:
    inputs = tf.keras.Input(shape=(input_dim,), name="cached_embedding")
    dropped = tf.keras.layers.Dropout(DROPOUT_RATE, name="flower_dropout")(inputs)
    head = tf.keras.layers.Dense(
        len(CLASS_NAMES),
        activation="softmax",
        name="flower_classifier",
    )
    outputs = head(dropped)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    head.set_weights([arr.copy() for arr in starting_weights])

    if method == "lora":
        head.enable_lora(LORA_RANK)
    elif method != "plain_head":
        raise ValueError(f"Unknown method '{method}'")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    trainable_params = int(sum(np.prod(v.shape) for v in model.trainable_variables))
    return model, trainable_params


def run_single(
    method: str,
    seed: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    starting_weights: list[np.ndarray],
) -> dict:
    tf.keras.utils.set_random_seed(seed)
    model, trainable_params = build_head_model(
        x_train.shape[1],
        starting_weights,
        method,
    )
    y_train_oh = tf.one_hot(y_train, len(CLASS_NAMES))
    y_val_oh = tf.one_hot(y_val, len(CLASS_NAMES))
    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train_oh))
        .shuffle(len(x_train), seed=seed, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val_oh)).batch(BATCH_SIZE)

    start = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        verbose=0,
    )
    elapsed_seconds = time.perf_counter() - start

    val_probs = model.predict(x_val, batch_size=BATCH_SIZE, verbose=0)
    metrics = evaluate_predictions(val_probs, y_val)
    return {
        "method": method,
        "seed": seed,
        "trainable_params": trainable_params,
        "training_time_seconds": round(elapsed_seconds, 4),
        "val_accuracy": metrics["accuracy"],
        "per_class_recall": metrics["per_class_recall"],
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
    }


def summarize(runs: list[dict]) -> dict:
    accuracies = [r["val_accuracy"] for r in runs]
    times = [r["training_time_seconds"] for r in runs]
    mean_recall = {
        name: float(np.mean([r["per_class_recall"][name] for r in runs]))
        for name in CLASS_NAMES
    }
    return {
        "trainable_params": runs[0]["trainable_params"],
        "mean_val_accuracy": float(np.mean(accuracies)),
        "std_val_accuracy": float(np.std(accuracies, ddof=0)),
        "mean_training_time_seconds": float(np.mean(times)),
        "std_training_time_seconds": float(np.std(times, ddof=0)),
        "mean_per_class_recall": mean_recall,
    }


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    verify_manifest_no_overlap(manifest)

    config = model_registry.get("flowers")
    candidate_path = config.candidate_model_path
    if candidate_path is None or not candidate_path.is_file():
        raise SystemExit(f"Flowers candidate model not found: {candidate_path}")

    full_model = tf.keras.models.load_model(candidate_path, compile=False)
    starting_weights = full_model.get_layer("flower_classifier").get_weights()
    feature_extractor = tf.keras.Model(
        inputs=full_model.inputs,
        outputs=full_model.get_layer("flower_pool").output,
    )

    extract_start = time.perf_counter()
    x_train, y_train = extract_split_features(feature_extractor, manifest, "training")
    x_val, y_val = extract_split_features(feature_extractor, manifest, "validation")
    extract_seconds = time.perf_counter() - extract_start

    # Baseline starting head evaluation on validation split only
    baseline_model, _ = build_head_model(x_train.shape[1], starting_weights, "plain_head")
    baseline_probs = baseline_model.predict(x_val, batch_size=BATCH_SIZE, verbose=0)
    baseline_metrics = evaluate_predictions(baseline_probs, y_val)

    all_runs: list[dict] = []
    for method in ("plain_head", "lora"):
        for seed in SEEDS:
            result = run_single(
                method,
                seed,
                x_train,
                y_train,
                x_val,
                y_val,
                starting_weights,
            )
            all_runs.append(result)
            print(
                f"{method:10s} seed={seed} "
                f"params={result['trainable_params']} "
                f"val_acc={result['val_accuracy']:.4f} "
                f"time={result['training_time_seconds']:.3f}s"
            )

    plain_runs = [r for r in all_runs if r["method"] == "plain_head"]
    lora_runs = [r for r in all_runs if r["method"] == "lora"]
    plain_summary = summarize(plain_runs)
    lora_summary = summarize(lora_runs)

    diff_pp = (
        lora_summary["mean_val_accuracy"] - plain_summary["mean_val_accuracy"]
    ) * 100.0
    if abs(diff_pp) < 2.0:
        selected_method = "plain_head"
        selection_reason = (
            f"Mean validation accuracy differs by {diff_pp:+.2f} pp (< 2.00 pp); "
            "selecting plain head retraining because it is simpler."
        )
    elif diff_pp > 0:
        selected_method = "lora"
        selection_reason = (
            f"LoRA exceeds plain head by {diff_pp:+.2f} pp (>= 2.00 pp)."
        )
    else:
        selected_method = "plain_head"
        selection_reason = (
            f"Plain head exceeds LoRA by {-diff_pp:+.2f} pp (>= 2.00 pp)."
        )

    report = {
        "starting_model": str(candidate_path),
        "manifest": str(MANIFEST_PATH),
        "splits_used": {
            "training": int(len(x_train)),
            "validation": int(len(x_val)),
            "frozen_test_used": False,
        },
        "mlflow_aliases_modified": False,
        "serving_model_modified": False,
        "settings": {
            "seeds": list(SEEDS),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "loss": "CategoricalCrossentropy",
            "dropout_rate": DROPOUT_RATE,
            "lora_rank": LORA_RANK,
        },
        "feature_extraction_seconds": round(extract_seconds, 3),
        "baseline_starting_head_validation": baseline_metrics,
        "runs": all_runs,
        "summary": {
            "plain_head": plain_summary,
            "lora": lora_summary,
        },
        "mean_accuracy_diff_percentage_points_lora_minus_plain": round(diff_pp, 4),
        "selected_method": selected_method,
        "selection_reason": selection_reason,
    }

    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
