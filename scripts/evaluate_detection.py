import argparse
import hashlib
import json
import random
from pathlib import Path

import tensorflow as tf
from dataclasses import replace

from app.image_quality import measure_image_quality
from app.model_adapters import create_model_adapter
from app.model_config import model_registry
from app.monitoring import PredictionMonitor


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def _cross_source_for_model(model_id: str) -> Path:
    if model_id == "fracture":
        return Path("data/flower_photos")
    if model_id == "flowers":
        return Path("models/test")
    raise ValueError(f"Unknown model id '{model_id}'")


def _partition_images(
    reference_set: Path,
    reference_count: int = 200,
    threshold_count: int = 200,
) -> tuple[list[Path], list[Path], list[Path]]:
    if not reference_set.is_dir():
        raise FileNotFoundError(
            f"Reference set directory not found: {reference_set}"
        )
    images = sorted(
        path
        for path in reference_set.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    )
    random.Random(42).shuffle(images)
    minimum = reference_count + threshold_count + 100
    if len(images) < minimum:
        raise ValueError(
            f"Need at least {minimum} clean images; found {len(images)}"
        )
    return (
        images[:reference_count],
        images[reference_count:reference_count + threshold_count],
        images[reference_count + threshold_count:],
    )


def _transform_image(
    path: Path,
    condition: str,
    strength: str,
) -> bytes:
    image = tf.io.decode_image(
        path.read_bytes(),
        channels=3,
        expand_animations=False,
    )
    image = tf.cast(image, tf.float32)
    if condition == "darkened":
        factors = {"mild": 0.80, "medium": 0.55, "strong": 0.25}
        image = tf.clip_by_value(image * factors[strength], 0, 255)
    elif condition == "blurred":
        kernels = {"mild": 3, "medium": 7, "strong": 15}
        kernel_size = kernels[strength]
        kernel = tf.ones(
            (kernel_size, kernel_size, 1, 1),
            dtype=tf.float32,
        ) / float(kernel_size * kernel_size)
        grayscale = tf.image.rgb_to_grayscale(tf.expand_dims(image, 0))
        grayscale = tf.nn.conv2d(
            grayscale,
            kernel,
            strides=[1, 1, 1, 1],
            padding="SAME",
        )[0, ..., 0]
        rgb = tf.stack((grayscale, grayscale, grayscale), axis=-1)
        image = rgb
    elif condition == "wrong_type":
        return b"not-an-image-file"
    elif condition == "clean":
        return path.read_bytes()
    else:
        raise ValueError(f"Unknown condition '{condition}'")
    return tf.image.encode_jpeg(tf.cast(image, tf.uint8)).numpy()


def _window_quality(
    paths: list[Path],
    condition: str,
    strength: str,
    window_size: int,
    trial_index: int,
) -> dict[str, float | bool]:
    rng = random.Random(
        int(
            hashlib.sha256(
                f"{condition}:{strength}:{len(paths)}:{trial_index}".encode()
            ).hexdigest()[:8],
            16,
        )
    )
    chosen = rng.choices(paths, k=window_size)
    brightness = []
    sharpness = []
    wrong_type = 0
    for path in chosen:
        content = _transform_image(path, condition, strength)
        quality = measure_image_quality(content)
        if quality["brightness"] == 0.0 and quality["sharpness"] == 0.0:
            wrong_type += 1
            quality = {"brightness": 0.0, "sharpness": 0.0}
        brightness.append(quality["brightness"])
        sharpness.append(quality["sharpness"])
    return {
        "brightness": sum(brightness) / len(brightness),
        "sharpness": sum(sharpness) / len(sharpness),
        "wrong_type": wrong_type / len(chosen),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage 2 detection with three corruption strengths."
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()

    if args.window_size < 2:
        raise SystemExit("--window-size must be at least 2")
    if args.trials < 100:
        raise SystemExit("--trials must be at least 100")

    config = model_registry.get(args.model_id)
    target_config = config
    if (
        config.id == "flowers"
        and config.candidate_model_path is not None
        and config.candidate_model_path.is_file()
    ):
        target_config = replace(config, model_path=config.candidate_model_path)
    target_adapter = create_model_adapter(target_config)
    reference, threshold, test = _partition_images(
        config.reference_set,
    )

    reference_brightness = []
    reference_sharpness = []
    for path in reference:
        quality = measure_image_quality(path.read_bytes())
        reference_brightness.append(quality["brightness"])
        reference_sharpness.append(quality["sharpness"])
    brightness_mean = sum(reference_brightness) / len(reference_brightness)
    sharpness_mean = sum(reference_sharpness) / len(reference_sharpness)
    brightness_std = (
        sum(
            (value - brightness_mean) ** 2
            for value in reference_brightness
        ) / len(reference_brightness)
    ) ** 0.5
    sharpness_std = (
        sum(
            (value - sharpness_mean) ** 2
            for value in reference_sharpness
        ) / len(reference_sharpness)
    ) ** 0.5
    brightness_std = max(brightness_std, 1e-6)
    sharpness_std = max(sharpness_std, 1e-6)

    threshold_windows = []
    for trial in range(args.trials):
        window = _window_quality(
            threshold,
            "clean",
            "medium",
            args.window_size,
            trial,
        )
        threshold_windows.append(window)

    brightness_sorted = sorted(
        float(window["brightness"]) for window in threshold_windows
    )
    sharpness_sorted = sorted(
        float(window["sharpness"]) for window in threshold_windows
    )
    low_tail_index = max(
        0,
        int(len(threshold_windows) * 0.005) - 1,
    )
    threshold_brightness = brightness_sorted[low_tail_index]
    threshold_sharpness = sharpness_sorted[low_tail_index]

    reference_embeddings = []
    for path in reference:
        preprocessed = target_adapter.preprocess(path.read_bytes())
        reference_embeddings.append(target_adapter.embed(preprocessed))
    clean_threshold = PredictionMonitor._clean_vs_clean_auc_threshold(
        reference_embeddings
    )

    selected_margin = 1.0
    false_alarm = 1.0
    for margin in (0.9, 0.8, 0.7, 0.6):
        brightness_limit = threshold_brightness * margin
        sharpness_limit = threshold_sharpness * margin

        def margin_trigger(window: dict[str, float | bool]) -> bool:
            return bool(
                float(window["wrong_type"]) > 0
                or float(window["brightness"]) <= brightness_limit
                or float(window["sharpness"]) <= sharpness_limit
            )

        rate = sum(
            margin_trigger(window)
            for window in threshold_windows
        ) / len(threshold_windows)
        selected_margin = margin
        false_alarm = rate
        if rate <= 0.05:
            break

    brightness_limit = threshold_brightness * selected_margin
    sharpness_limit = threshold_sharpness * selected_margin

    def window_trigger(window: dict[str, float | bool]) -> bool:
        return bool(
            float(window["wrong_type"]) > 0
            or float(window["brightness"]) <= brightness_limit
            or float(window["sharpness"]) <= sharpness_limit
        )

    def evaluate_condition(
        condition: str,
        strength: str,
    ) -> dict[str, float]:
        detections_without_rule = 0
        detections_with_rule = 0
        streak = 0
        for trial in range(args.trials):
            window = _window_quality(
                test,
                condition,
                strength,
                args.window_size,
                trial,
            )
            triggered = window_trigger(window)
            if triggered:
                detections_without_rule += 1
            streak = streak + 1 if triggered else 0
            if streak >= 2:
                detections_with_rule += 1
        return {
            "without_consecutive_rule": (
                detections_without_rule / args.trials
            ),
            "with_consecutive_rule": (
                detections_with_rule / args.trials
            ),
        }

    cross_source = _cross_source_for_model(args.model_id)
    cross_images = [
        path
        for path in cross_source.rglob("*")
        if path.is_file()
        and path.suffix.casefold() in IMAGE_EXTENSIONS
    ]
    if len(cross_images) < args.window_size:
        raise SystemExit(
            f"Cross-domain source has only {len(cross_images)} images"
        )

    def evaluate_valid_cross_domain() -> dict[str, float]:
        detections_without_rule = 0
        detections_with_rule = 0
        streak = 0
        for trial in range(args.trials):
            rng = random.Random(
                int(
                    hashlib.sha256(
                        f"cross:{args.model_id}:{trial}".encode()
                    ).hexdigest()[:8],
                    16,
                )
            )
            window_paths = rng.choices(
                cross_images,
                k=args.window_size,
            )
            recent_embeddings = []
            for path in window_paths:
                preprocessed = target_adapter.preprocess(path.read_bytes())
                recent_embeddings.append(target_adapter.embed(preprocessed))
            drift_auc = PredictionMonitor._reference_vs_recent_auc(
                reference_embeddings,
                recent_embeddings,
            )
            triggered = drift_auc >= clean_threshold
            if triggered:
                detections_without_rule += 1
            streak = streak + 1 if triggered else 0
            if streak >= 2:
                detections_with_rule += 1
        return {
            "without_consecutive_rule": (
                detections_without_rule / args.trials
            ),
            "with_consecutive_rule": (
                detections_with_rule / args.trials
            ),
            "clean_vs_clean_auc_threshold": clean_threshold,
        }

    def evaluate_invalid_bytes() -> dict[str, float]:
        detections_without_rule = 0
        detections_with_rule = 0
        streak = 0
        for trial in range(args.trials):
            window = _window_quality(
                test,
                "wrong_type",
                "strong",
                args.window_size,
                trial,
            )
            triggered = window_trigger(window)
            if triggered:
                detections_without_rule += 1
            streak = streak + 1 if triggered else 0
            if streak >= 2:
                detections_with_rule += 1
        return {
            "without_consecutive_rule": (
                detections_without_rule / args.trials
            ),
            "with_consecutive_rule": (
                detections_with_rule / args.trials
            ),
        }

    report = {
        "model_id": args.model_id,
        "window_size": args.window_size,
        "trials_per_condition": args.trials,
        "set_counts": {
            "reference": len(reference),
            "threshold_tuning": len(threshold),
            "final_test": len(test),
        },
        "brightness_threshold": threshold_brightness,
        "sharpness_threshold": threshold_sharpness,
        "threshold_margin": selected_margin,
        "threshold_set_false_alarm_rate": false_alarm,
        "conditions": {},
        "corruption": {
            "blurred": {"mild": "3x3", "medium": "7x7", "strong": "15x15"},
            "darkened": {"mild": "80%", "medium": "55%", "strong": "25%"},
        },
        "valid_cross_domain_wrong_type": {},
        "invalid_bytes_input_validation": {},
        "corruption_applied_before_preprocessing": True,
        "temperature_calibration": "off",
    }
    for condition in ("blurred", "darkened"):
        strengths = ("mild", "medium", "strong")
        report["conditions"][condition] = {}
        for strength in strengths:
            report["conditions"][condition][strength] = evaluate_condition(
                condition,
                strength,
            )
    cross_label = (
        "flower_photos_to_fracture"
        if args.model_id == "fracture"
        else "fracture_xrays_to_flowers"
    )
    report["valid_cross_domain_wrong_type"][cross_label] = (
        evaluate_valid_cross_domain()
    )
    report["invalid_bytes_input_validation"] = evaluate_invalid_bytes()

    clean_test = sum(
        window_trigger(
            _window_quality(
                test,
                "clean",
                "medium",
                args.window_size,
                trial,
            ),
        )
        for trial in range(args.trials)
    ) / args.trials
    report["final_test_clean_false_alarm_rate"] = clean_test
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
