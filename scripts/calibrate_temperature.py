import argparse
import random
from pathlib import Path

import yaml

from app.calibration import TemperatureCalibration
from app.model_config import model_registry
from app.config import BASE_DIR


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fit temperature scaling on a model validation set."
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--validation-set", type=Path)
    args = parser.parse_args()

    config = model_registry.get(args.model_id)
    validation_set = args.validation_set or config.reference_set
    if not validation_set.is_dir():
        raise SystemExit(
            f"Validation set directory not found: {validation_set}"
        )

    adapter = model_registry.get_adapter(args.model_id)
    logits = []
    labels = []
    rng = random.Random(42)
    class_indexes = {name: index for index, name in enumerate(config.class_names)}
    for class_name, class_index in class_indexes.items():
        class_directory = validation_set / class_name
        if not class_directory.is_dir():
            continue
        images = [
            path
            for path in class_directory.rglob("*")
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        ]
        rng.shuffle(images)
        for image_path in images:
            preprocessed = adapter.preprocess(image_path.read_bytes())
            probabilities = adapter.predict(preprocessed)
            logits.append(
                [
                    max(probability, 1e-12)
                    for probability in probabilities
                ]
            )
            labels.append(class_index)

    calibration = TemperatureCalibration.fit(
        [
            [__import__("math").log(value) for value in row]
            for row in logits
        ],
        labels,
    )
    print(
        f"{args.model_id} temperature={calibration.temperature:.6f} "
        f"validation_samples={len(labels)}"
    )
    config_path = BASE_DIR / "config" / "models" / f"{args.model_id}.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["temperature"] = calibration.temperature
    config_path.write_text(
        yaml.safe_dump(raw, sort_keys=False),
        encoding="utf-8",
    )
    print(f"Updated {config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
