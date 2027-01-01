from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol
from zipfile import is_zipfile

from app.model_config import ModelConfig


class ModelAdapter(Protocol):
    def preprocess(self, image_bytes: bytes) -> Any: ...

    def predict(self, preprocessed_image: Any) -> list[float]: ...

    def embed(self, preprocessed_image: Any) -> list[float]: ...


@lru_cache(maxsize=16)
def _load_model(model_path: str) -> Any:
    import tensorflow as tf

    path = Path(model_path)
    if is_zipfile(path) and path.suffix != ".keras":
        from keras.src.saving import saving_lib

        with path.open("rb") as archive:
            model = saving_lib.load_model(archive, compile=False)
    else:
        model = tf.keras.models.load_model(path, compile=False)
    return model


class KerasImageAdapter:
    def __init__(self, config: ModelConfig):
        self.config = config
        self._model = _load_model(str(config.model_path))
        output_shape = self._model.output_shape
        if isinstance(output_shape, list):
            raise ValueError(
                f"Model '{config.id}' must have one output, got {output_shape}"
            )
        output_classes = output_shape[-1]
        if output_classes != len(config.class_names) and not (
            len(config.class_names) == 2 and output_classes == 1
        ):
            raise ValueError(
                f"Model '{config.id}' has {output_classes} outputs for "
                f"{len(config.class_names)} configured classes"
            )

        try:
            embedding_layer = self._model.get_layer(config.embedding_layer)
            embedding_input = embedding_layer.input
            if isinstance(embedding_input, list):
                raise ValueError("Embedding layer must have one input")
            import tensorflow as tf

            self._embedding_model = tf.keras.Model(
                inputs=self._model.inputs,
                outputs=embedding_input,
            )
        except ValueError as exc:
            raise ValueError(
                f"Could not build embeddings for model '{config.id}' at layer "
                f"'{config.embedding_layer}': {exc}"
            ) from exc

    def preprocess(self, image_bytes: bytes) -> Any:
        import tensorflow as tf

        try:
            image = tf.io.decode_image(
                image_bytes,
                channels=3,
                expand_animations=False,
            )
        except Exception as exc:
            raise ValueError("Uploaded file is not a supported image") from exc
        image = tf.image.resize(image, self.config.input_size)
        image = self._preprocess_tensor(image, tf)
        return tf.expand_dims(image, axis=0)

    def _preprocess_tensor(self, image: Any, tf: Any) -> Any:
        raise NotImplementedError

    def predict(self, preprocessed_image: Any) -> list[float]:
        import numpy as np
        import tensorflow as tf

        output = self._model(preprocessed_image, training=False)
        if isinstance(output, (tuple, list)) or len(output.shape) != 2:
            raise ValueError(f"Model '{self.config.id}' must return one class vector")
        values = np.asarray(output.numpy()[0], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Model '{self.config.id}' returned non-finite scores")
        if len(self.config.class_names) == 2 and len(values) == 1:
            positive_probability = float(values[0])
            probabilities = [1.0 - positive_probability, positive_probability]
        elif len(values) == len(self.config.class_names):
            activation = getattr(
                self._model.layers[-1],
                "activation",
                None,
            )
            if (
                getattr(activation, "__name__", "") == "softmax"
                or isinstance(self._model.layers[-1], tf.keras.layers.Softmax)
            ):
                probabilities = values.tolist()
            else:
                probabilities = tf.nn.softmax(values).numpy().tolist()
        else:
            raise ValueError(
                f"Model '{self.config.id}' returned {len(values)} scores for "
                f"{len(self.config.class_names)} classes"
            )
        if any(probability < 0 or probability > 1 for probability in probabilities):
            raise ValueError(f"Model '{self.config.id}' returned invalid probabilities")
        return [float(probability) for probability in probabilities]

    def embed(self, preprocessed_image: Any) -> list[float]:
        import numpy as np

        embedding = self._embedding_model(preprocessed_image, training=False)
        values = np.asarray(embedding.numpy()[0], dtype=float).reshape(-1)
        if not np.isfinite(values).all():
            raise ValueError(f"Model '{self.config.id}' returned non-finite embeddings")
        return values.tolist()


class FractureModelAdapter(KerasImageAdapter):
    def _preprocess_tensor(self, image: Any, tf: Any) -> Any:
        return tf.keras.applications.mobilenet_v2.preprocess_input(image)


class EfficientNetB0Adapter(KerasImageAdapter):
    def _preprocess_tensor(self, image: Any, tf: Any) -> Any:
        return tf.keras.applications.efficientnet.preprocess_input(image)


_ADAPTERS = {
    "fracture_mobilenet": FractureModelAdapter,
    "efficientnet_b0": EfficientNetB0Adapter,
}


def create_model_adapter(config: ModelConfig) -> ModelAdapter:
    try:
        adapter_type = _ADAPTERS[config.adapter]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported adapter '{config.adapter}' for model '{config.id}'"
        ) from exc
    return adapter_type(config)
