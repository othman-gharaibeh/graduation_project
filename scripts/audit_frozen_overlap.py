import hashlib
import json
import random
from pathlib import Path

import numpy as np

from app.model_config import model_registry
from app.model_adapters import create_model_adapter


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def main() -> int:
    fracture = model_registry.get("fracture")
    adapter = create_model_adapter(fracture)
    rng = random.Random(42)
    training = []
    test = []
    for label, class_name in enumerate(fracture.class_names):
        class_directory = fracture.reference_set / class_name
        if not class_directory.is_dir():
            raise SystemExit(f"Missing fracture class directory: {class_directory}")
        images = sorted(
            path
            for path in class_directory.rglob("*")
            if path.is_file() and path.suffix.casefold() in {
                ".jpg", ".jpeg", ".png", ".bmp", ".gif"
            }
        )
        rng.shuffle(images)
        test_count = max(1, round(len(images) * 0.20))
        test.extend((str(path), label) for path in images[:test_count])
        training.extend((str(path), label) for path in images[test_count:])

    training_hashes = {sha256(Path(path)) for path, _ in training}
    test_hashes = {sha256(Path(path)) for path, _ in test}
    overlap = sorted(training_hashes & test_hashes)

    train_embeddings = []
    for path, _ in training:
        preprocessed = adapter.preprocess(Path(path).read_bytes())
        train_embeddings.append(
            np.asarray(adapter.embed(preprocessed), dtype=np.float32)
        )
    train_matrix = np.vstack(train_embeddings)

    closest = []
    for path, _ in test:
        preprocessed = adapter.preprocess(Path(path).read_bytes())
        test_embedding = np.asarray(
            adapter.embed(preprocessed),
            dtype=np.float32,
        )
        normalized_train = train_matrix / np.maximum(
            np.linalg.norm(train_matrix, axis=1, keepdims=True),
            1e-12,
        )
        normalized_test = test_embedding / max(
            np.linalg.norm(test_embedding),
            1e-12,
        )
        similarities = normalized_train @ normalized_test
        index = int(np.argmax(similarities))
        closest.append((float(similarities[index]), path, training[index][0]))
    closest.sort(reverse=True)

    report = {
        "model_id": "fracture",
        "source": str(fracture.reference_set),
        "existing_status": (
            "models/test is used by the LoRA training code as both "
            "training and validation source; no independent frozen test set exists"
        ),
        "audit_split": {"training": len(training), "test": len(test)},
        "hash_overlap_count": len(overlap),
        "closest_train_test_pairs": [
            {
                "cosine_similarity": round(score, 6),
                "test": Path(test_path).name,
                "train": Path(train_path).name,
            }
            for score, test_path, train_path in closest[:5]
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
