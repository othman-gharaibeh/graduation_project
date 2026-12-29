import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable
from zipfile import ZipFile, is_zipfile

import h5py


def _read_model_config(model_path: Path) -> tuple[dict[str, Any], str]:
    if is_zipfile(model_path):
        with ZipFile(model_path) as archive:
            model_config = json.loads(archive.read("config.json"))
        return model_config, "Keras archive"

    with h5py.File(model_path, "r") as model_file:
        raw_config = model_file.attrs.get("model_config")
    if raw_config is None:
        raise ValueError(f"No Keras model_config found in {model_path}")
    if isinstance(raw_config, bytes):
        raw_config = raw_config.decode("utf-8")
    return json.loads(raw_config), "Keras HDF5"


def get_model_metadata(model_directory: Path) -> list[Dict[str, Any]]:
    if not model_directory.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_directory}")

    artifacts = []
    for model_path in sorted(model_directory.iterdir()):
        if not model_path.is_file():
            continue
        if not model_path.name.lower().endswith((".keras", ".keras.zip")):
            continue

        model_config, model_format = _read_model_config(model_path)
        model = model_config.get("config", {})
        layers = model.get("layers", [])
        layer_types = Counter(layer.get("class_name", "Unknown") for layer in layers)
        input_layers = [
            {
                "name": layer.get("config", {}).get("name"),
                "shape": (
                    layer.get("config", {}).get("batch_shape")
                    or layer.get("config", {}).get("batch_input_shape")
                    or layer.get("config", {}).get("input_shape")
                ),
            }
            for layer in layers
            if layer.get("class_name") == "InputLayer"
        ]
        artifacts.append({
            "file": model_path.name,
            "format": model_format,
            "size_bytes": model_path.stat().st_size,
            "model_class": model_config.get("class_name", "Unknown"),
            "layer_count": len(layers),
            "layer_types": dict(sorted(layer_types.items())),
            "inputs": input_layers,
            "outputs": model.get("output_layers", []),
        })
    return artifacts


def build_model_context(alert_payload: Dict[str, Any], model_directory: Path) -> str:
    try:
        artifacts = get_model_metadata(model_directory)
    except (FileNotFoundError, ValueError):
        return json.dumps({"error": f"Unable to read model metadata from {model_directory}"})

    alert_text = json.dumps(alert_payload).casefold()
    text_input_indicated = any(
        marker in alert_text
        for marker in ("input text", "text input", "text inputs", "arabic text", "levantine")
    )

    labels = alert_payload.get("labels")
    if not isinstance(labels, dict):
        labels = {}
    model_identifier = labels.get("model") or labels.get("model_name")
    candidates: Iterable[Dict[str, Any]] = artifacts
    if isinstance(model_identifier, str):
        model_name = Path(model_identifier).name.casefold()
        selected = [
            artifact for artifact in artifacts
            if artifact["file"].casefold() == model_name
        ]
        candidates = selected or artifacts

    context: Dict[str, Any] = {"artifacts": artifacts}
    if text_input_indicated:
        image_models = [
            artifact["file"]
            for artifact in candidates
            if any(
                input_spec["shape"]
                and len(input_spec["shape"]) == 4
                and input_spec["shape"][-1] in (1, 3, 4)
                for input_spec in artifact["inputs"]
            )
        ]
        if image_models:
            context["compatibility_warning"] = (
                "The alert describes text input, but these candidate model artifacts have "
                f"image-shaped inputs: {', '.join(image_models)}. Verify the served model and "
                "preprocessing before attributing low confidence to data drift or model weights."
            )

    return json.dumps(context, indent=2)

