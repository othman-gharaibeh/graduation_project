import argparse
import random
from pathlib import Path

from app.model_config import model_registry
from app.monitoring import PredictionMonitor
from app.config import INCIDENT_DATABASE


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def _sample_reference_images(reference_set: Path, limit: int) -> list[Path]:
    if not reference_set.is_dir():
        raise FileNotFoundError(
            f"Approved reference set directory not found: {reference_set}"
        )
    images = [
        path
        for path in reference_set.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    ]
    random.Random(42).shuffle(images)
    return images[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build an approved embedding reference set for a model."
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    if args.limit < 20:
        raise SystemExit("--limit must be at least 20")
    config = model_registry.get(args.model_id)
    adapter = model_registry.get_adapter(args.model_id)
    images = _sample_reference_images(config.reference_set, args.limit)
    if len(images) < 20:
        raise SystemExit(
            f"Reference set has only {len(images)} images; at least 20 are required"
        )

    embeddings = []
    for image_path in images:
        preprocessed = adapter.preprocess(image_path.read_bytes())
        embeddings.append(adapter.embed(preprocessed))

    monitor = PredictionMonitor(INCIDENT_DATABASE)
    result = monitor.set_reference_embeddings(
        args.model_id,
        config.model_path.name,
        embeddings,
    )
    print(
        "Approved reference embeddings: "
        f"{result['reference_embedding_count']} images, "
        f"dimension={result['embedding_dimension']}, "
        f"clean_auc_threshold={result['clean_auc_threshold']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
