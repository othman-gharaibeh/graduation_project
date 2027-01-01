from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from threading import Lock
from typing import TYPE_CHECKING, Any

import yaml

from app.config import (
    BASE_DIR,
    BASE_MODEL_PATH,
    DEFAULT_MODEL_ID,
    MODEL_CONFIG_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

if TYPE_CHECKING:
    from app.model_adapters import ModelAdapter


class UnknownModelError(ValueError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    id: str
    model_path: Path
    candidate_model_path: Path | None
    class_names: tuple[str, ...]
    input_size: tuple[int, int]
    thresholds: dict[str, float]
    reference_set: Path
    allowed_actions: frozenset[str]
    retraining_method: str
    keep_flagged_images: bool
    adapter: str
    embedding_layer: str
    temperature: float


class ModelRegistry:
    def __init__(
        self,
        config_directory: Path = MODEL_CONFIG_DIRECTORY,
        project_root: Path = BASE_DIR,
    ):
        self._configs: dict[str, ModelConfig] = {}
        self._adapters: dict[str, ModelAdapter] = {}
        self._adapter_lock = Lock()
        config_paths = sorted(config_directory.glob("*.yaml"))
        config_paths.extend(sorted(config_directory.glob("*.yml")))
        for path in config_paths:
            config = self._load_config(path, project_root)
            if config.id in self._configs:
                raise ValueError(f"Duplicate model id '{config.id}' in {path}")
            self._configs[config.id] = config
        if DEFAULT_MODEL_ID not in self._configs:
            raise ValueError(
                f"Default model id '{DEFAULT_MODEL_ID}' is not configured in "
                f"{config_directory}"
            )

    @staticmethod
    def _load_config(path: Path, project_root: Path) -> ModelConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Model config must contain a YAML mapping: {path}")

        model_id = raw.get("id")
        if not isinstance(model_id, str) or not re.fullmatch(
            r"[a-z0-9][a-z0-9_-]{0,63}", model_id
        ):
            raise ValueError(f"Invalid model id in {path}")

        model_path = ModelRegistry._resolve_path(
            raw.get("model_path"), path, project_root, "model_path"
        )
        reference_set = ModelRegistry._resolve_path(
            raw.get("reference_set"), path, project_root, "reference_set"
        )
        candidate_model_path = (
            ModelRegistry._resolve_path(
                raw["candidate_model_path"],
                path,
                project_root,
                "candidate_model_path",
            )
            if raw.get("candidate_model_path") is not None
            else None
        )
        if model_id == DEFAULT_MODEL_ID and (
            os.getenv("MLOPS_BASE_MODEL") or os.getenv("MLOPS_MODEL_DIRECTORY")
        ):
            model_path = BASE_MODEL_PATH.resolve()
        if model_id == DEFAULT_MODEL_ID and os.getenv(
            "MLOPS_TRAINING_DATA_DIRECTORY"
        ):
            reference_set = TRAINING_DATA_DIRECTORY.resolve()

        class_names = raw.get("class_names")
        if (
            not isinstance(class_names, list)
            or len(class_names) < 2
            or not all(isinstance(name, str) and name for name in class_names)
            or len(set(class_names)) != len(class_names)
        ):
            raise ValueError(f"Invalid class_names in {path}")

        input_size = raw.get("input_size")
        if (
            not isinstance(input_size, list)
            or len(input_size) != 2
            or not all(type(dimension) is int and dimension > 0 for dimension in input_size)
        ):
            raise ValueError(f"input_size must be two positive integers in {path}")

        thresholds = raw.get("thresholds")
        if not isinstance(thresholds, dict) or "confidence" not in thresholds:
            raise ValueError(f"thresholds must include confidence in {path}")
        validated_thresholds: dict[str, float] = {}
        for name, value in thresholds.items():
            if (
                not isinstance(name, str)
                or type(value) not in (int, float)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"Invalid threshold '{name}' in {path}")
            validated_thresholds[name] = float(value)
        environment_thresholds = {
            "confidence": "MLOPS_CONFIDENCE_THRESHOLD",
            "class_distribution_distance": (
                "MLOPS_MONITORING_CLASS_DISTRIBUTION_THRESHOLD"
            ),
            "confidence_drop": "MLOPS_MONITORING_CONFIDENCE_DROP_THRESHOLD",
        }
        if model_id == DEFAULT_MODEL_ID:
            for name, environment_name in environment_thresholds.items():
                value = os.getenv(environment_name)
                if value is not None:
                    parsed_value = float(value)
                    if not 0 <= parsed_value <= 1:
                        raise ValueError(
                            f"{environment_name} must be between 0 and 1"
                        )
                    validated_thresholds[name] = parsed_value

        allowed_actions = raw.get("allowed_actions")
        if (
            not isinstance(allowed_actions, list)
            or not all(isinstance(action, str) and action for action in allowed_actions)
        ):
            raise ValueError(f"allowed_actions must be a list of names in {path}")

        for field_name in ("retraining_method", "adapter", "embedding_layer"):
            if not isinstance(raw.get(field_name), str) or not raw[field_name]:
                raise ValueError(f"{field_name} must be a non-empty string in {path}")
        if raw["adapter"] not in {"fracture_mobilenet", "efficientnet_b0"}:
            raise ValueError(f"Unsupported adapter '{raw['adapter']}' in {path}")
        if raw["retraining_method"] not in {
            "keras_dense_lora",
            "keras_dense_head",
            "manual",
        }:
            raise ValueError(
                f"Unsupported retraining_method '{raw['retraining_method']}' in {path}"
            )
        if any(action != "retrain_candidate" for action in allowed_actions):
            raise ValueError(f"Unknown allowlisted action in {path}")
        if (
            "retrain_candidate" in allowed_actions
            and raw["retraining_method"] not in {
                "keras_dense_lora",
                "keras_dense_head",
            }
        ):
            raise ValueError(
                f"retrain_candidate requires a supported retraining method in {path}"
            )

        keep_flagged_images = raw.get("keep_flagged_images", False)
        if not isinstance(keep_flagged_images, bool):
            raise ValueError(f"keep_flagged_images must be boolean in {path}")
        temperature = raw.get("temperature", 1.0)
        if (
            type(temperature) not in (int, float)
            or temperature <= 0
            or not 0 < float(temperature) <= 100
        ):
            raise ValueError(f"temperature must be a positive number in {path}")

        return ModelConfig(
            id=model_id,
            model_path=model_path,
            candidate_model_path=candidate_model_path,
            class_names=tuple(class_names),
            input_size=(input_size[0], input_size[1]),
            thresholds=validated_thresholds,
            reference_set=reference_set,
            allowed_actions=frozenset(allowed_actions),
            retraining_method=raw["retraining_method"],
            keep_flagged_images=keep_flagged_images,
            adapter=raw.get("adapter", ""),
            embedding_layer=raw.get("embedding_layer", ""),
            temperature=float(temperature),
        )

    @staticmethod
    def _resolve_path(
        raw_path: Any,
        config_path: Path,
        project_root: Path,
        field_name: str,
    ) -> Path:
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(f"{field_name} must be a non-empty path in {config_path}")
        path = Path(raw_path)
        if not path.is_absolute():
            path = project_root / path
        return path.resolve()

    def get(self, model_id: str) -> ModelConfig:
        if not isinstance(model_id, str):
            raise UnknownModelError("Model id must be a string")
        try:
            return self._configs[model_id]
        except KeyError as exc:
            raise UnknownModelError(f"Unknown model id '{model_id}'") from exc

    def all(self) -> tuple[ModelConfig, ...]:
        return tuple(self._configs.values())

    def get_adapter(self, model_id: str) -> ModelAdapter:
        config = self.get(model_id)
        with self._adapter_lock:
            if model_id not in self._adapters:
                from app.model_adapters import create_model_adapter

                self._adapters[model_id] = create_model_adapter(config)
            return self._adapters[model_id]


model_registry = ModelRegistry()
