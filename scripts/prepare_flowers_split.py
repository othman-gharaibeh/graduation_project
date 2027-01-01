import hashlib
import json
import random
from pathlib import Path

import numpy as np

from app.model_config import model_registry
from app.model_adapters import create_model_adapter


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
FLOWER_CLASSES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")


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
    config = model_registry.get("flowers")
    candidate_path = config.candidate_model_path
    if candidate_path is None or not candidate_path.is_file():
        raise SystemExit("The approved Flowers candidate model is required for near-copy detection")

    candidate_config = __import__(
        "dataclasses",
        fromlist=["replace"],
    ).replace(config, model_path=candidate_path)
    adapter = create_model_adapter(candidate_config)

    exact_by_hash: dict[str, list[tuple[Path, str]]] = {}
    for class_name in FLOWER_CLASSES:
        class_directory = config.reference_set / class_name
        if not class_directory.is_dir():
            raise SystemExit(f"Missing Flower class directory: {class_directory}")
        for path in sorted(class_directory.rglob("*")):
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS:
                exact_by_hash.setdefault(sha256(path), []).append((path, class_name))

    kept: list[tuple[Path, str, str, str]] = []
    excluded_exact: list[dict[str, str]] = []
    duplicate_groups: dict[str, list[tuple[Path, str]]] = {}
    for file_hash, occurrences in exact_by_hash.items():
        labels = {label for _, label in occurrences}
        if len(occurrences) == 1:
            path, label = occurrences[0]
            kept.append((path, label, file_hash, "single"))
            duplicate_groups[file_hash] = [(path, label)]
        elif len(labels) > 1:
            for path, label in occurrences:
                excluded_exact.append({
                    "path": str(path.relative_to(config.reference_set)),
                    "hash": file_hash,
                    "label": label,
                    "reason": "cross_class_duplicate",
                })
        else:
            label = next(iter(labels))
            first = sorted(occurrences, key=lambda item: str(item[0]))[0]
            kept.append((first[0], label, file_hash, "same_class_duplicate_kept"))
            duplicate_groups[file_hash] = [(first[0], label)]

    embeddings: dict[str, np.ndarray] = {}
    for path, label, file_hash, status in kept:
        preprocessed = adapter.preprocess(path.read_bytes())
        embeddings[str(path)] = np.asarray(
            adapter.embed(preprocessed),
            dtype=np.float32,
        )

    near_parent = list(range(len(kept)))

    def find(index: int) -> int:
        while near_parent[index] != index:
            near_parent[index] = near_parent[near_parent[index]]
            index = near_parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            near_parent[right_root] = left_root

    near_threshold = 0.995
    for class_name in FLOWER_CLASSES:
        class_indices = [
            index
            for index, (_, label, _, _) in enumerate(kept)
            if label == class_name
        ]
        matrix = np.vstack(
            [
                embeddings[str(kept[index][0])]
                for index in class_indices
            ]
        ).astype(np.float64)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        normalized = matrix / np.maximum(norms, 1e-12)
        for start in range(0, len(class_indices), 64):
            end = min(start + 64, len(class_indices))
            similarities = normalized[start:end] @ normalized.T
            rows, columns = np.where(
                similarities >= near_threshold
            )
            for row, column in zip(rows.tolist(), columns.tolist()):
                if column > start + row:
                    union(
                        class_indices[start + row],
                        class_indices[column],
                    )

    near_groups: dict[int, list[int]] = {}
    for index in range(len(kept)):
        near_groups.setdefault(find(index), []).append(index)

    rng = random.Random(42)
    split_by_index: dict[int, str] = {}
    for class_name in FLOWER_CLASSES:
        class_groups = [
            group
            for group in near_groups.values()
            if kept[group[0]][1] == class_name
        ]
        rng.shuffle(class_groups)
        total = len(class_groups)
        train_end = int(total * 0.70)
        validation_end = train_end + int(total * 0.10)
        for group_index, group in enumerate(class_groups):
            split = (
                "training"
                if group_index < train_end
                else "validation"
                if group_index < validation_end
                else "frozen_test"
            )
            for index in group:
                split_by_index[index] = split

    manifest = {
        "seed": 42,
        "source": str(config.reference_set),
        "model_id": "flowers",
        "splits": {"training": 0.70, "validation": 0.10, "frozen_test": 0.20},
        "near_copy_threshold": near_threshold,
        "excluded_exact_cross_class_duplicates": excluded_exact,
        "images": [],
    }
    for index, (path, label, file_hash, status) in enumerate(kept):
        manifest["images"].append({
            "path": str(path.relative_to(config.reference_set)),
            "sha256": file_hash,
            "class": label,
            "split": split_by_index[index],
            "exact_duplicate_status": status,
            "near_copy_group": str(find(index)),
        })

    manifest_path = Path("data/flower_photos_split_manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(
        f"Wrote {manifest_path}: {len(kept)} kept images, "
        f"{len(excluded_exact)} cross-class duplicate files excluded"
    )
    counts = {
        split: sum(
            1
            for item in manifest["images"]
            if item["split"] == split
        )
        for split in ("training", "validation", "frozen_test")
    }
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
