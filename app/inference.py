from functools import lru_cache
from pathlib import Path
from zipfile import is_zipfile

from app.config import BASE_MODEL_PATH
from app.model_config import ModelRegistry, model_registry


@lru_cache(maxsize=1)
def load_inference_model(model_path: str = str(BASE_MODEL_PATH)):
    import tensorflow as tf

    path = Path(model_path)
    if is_zipfile(path) and path.suffix != ".keras":
        from keras.src.saving import saving_lib

        with path.open("rb") as archive:
            model = saving_lib.load_model(archive, compile=False)
    else:
        model = tf.keras.models.load_model(path, compile=False)

    output_shape = model.output_shape
    if isinstance(output_shape, list) or output_shape[-1] != 1:
        raise ValueError(f"Expected a single-output binary classifier, got {output_shape}")
    return model


def predict_image(image_bytes: bytes, model_path: str = str(BASE_MODEL_PATH)) -> float:
    import tensorflow as tf

    model = load_inference_model(model_path)
    shape = model.input_shape
    if isinstance(shape, list) or len(shape) != 4:
        raise ValueError(f"Expected a single image input, got {shape}")
    height, width = shape[1], shape[2]
    if not isinstance(height, int) or not isinstance(width, int):
        raise ValueError(f"Model input must have fixed image dimensions, got {shape}")

    try:
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    except Exception as exc:
        raise ValueError("Uploaded file is not a supported image") from exc
    image = tf.image.resize(image, (height, width))
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    prediction = model(tf.expand_dims(image, 0), training=False)
    return float(tf.reshape(prediction, (-1,))[0].numpy())


def predict_image_for_model(
    image_bytes: bytes,
    model_id: str,
    registry: ModelRegistry = model_registry,
) -> dict[str, float]:
    config = registry.get(model_id)
    adapter = registry.get_adapter(model_id)
    preprocessed = adapter.preprocess(image_bytes)
    probabilities = adapter.predict(preprocessed)
    if len(probabilities) != len(config.class_names):
        raise ValueError(
            f"Model '{model_id}' returned a probability vector with the wrong size"
        )
    return dict(zip(config.class_names, probabilities))


def embed_image_for_model(
    image_bytes: bytes,
    model_id: str,
    registry: ModelRegistry = model_registry,
) -> list[float]:
    config = registry.get(model_id)
    adapter = registry.get_adapter(model_id)
    preprocessed = adapter.preprocess(image_bytes)
    return adapter.embed(preprocessed)
