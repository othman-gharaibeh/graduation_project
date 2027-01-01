import argparse
import json
from pathlib import Path

import tensorflow as tf

from app.model_config import model_registry


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def _sample_images(reference_set: Path, limit: int) -> list[Path]:
    images = [
        path
        for path in reference_set.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    ]
    return sorted(images)[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate blurred, darkened, and wrong-type image detection."
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    config = model_registry.get(args.model_id)
    adapter = model_registry.get_adapter(args.model_id)
    clean_images = _sample_images(config.reference_set, args.limit)
    if not clean_images:
        raise SystemExit(
            f"No clean images found in reference set: {config.reference_set}"
        )

    def transformed_images(kind: str) -> list[bytes]:
        output = []
        for path in clean_images:
            image = tf.io.decode_image(
                path.read_bytes(),
                channels=3,
                expand_animations=False,
            )
            if kind == "blurred":
                image = tf.nn.avg_pool2d(
                    tf.expand_dims(tf.cast(image, tf.float32), 0),
                    ksize=7,
                    strides=1,
                    padding="SAME",
                )[0]
                content = tf.image.encode_jpeg(tf.cast(image, tf.uint8)).numpy()
            elif kind == "darkened":
                darkened = tf.clip_by_value(tf.cast(image, tf.float32) * 0.25, 0, 255)
                content = tf.image.encode_jpeg(tf.cast(darkened, tf.uint8)).numpy()
            else:
                content = b"not-an-image-file"
            output.append(content)
        return output

    detected_by_kind = {}
    confidence_threshold = config.thresholds["confidence"]
    for kind in ("blurred", "darkened", "wrong_type"):
        detected = 0
        for content in transformed_images(kind):
            try:
                preprocessed = adapter.preprocess(content)
                probabilities = adapter.predict(preprocessed)
            except ValueError:
                detected += 1
                continue
            confidence = max(probabilities)
            if confidence < confidence_threshold:
                detected += 1
        detected_by_kind[kind] = detected / len(clean_images)

    clean_false_alarms = 0
    for path in clean_images:
        try:
            preprocessed = adapter.preprocess(path.read_bytes())
            probabilities = adapter.predict(preprocessed)
        except ValueError:
            clean_false_alarms += 1
            continue
        if max(probabilities) < confidence_threshold:
            clean_false_alarms += 1

    report = {
        "model_id": args.model_id,
        "clean_samples": len(clean_images),
        "detection_rates": detected_by_kind,
        "false_alarm_rate": clean_false_alarms / len(clean_images),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
