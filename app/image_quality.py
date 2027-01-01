import math
from typing import Any


def measure_image_quality(image_bytes: bytes) -> dict[str, float]:
    import numpy as np
    import tensorflow as tf

    try:
        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False,
        )
    except Exception as exc:
        return {
            "brightness": 0.0,
            "sharpness": 0.0,
        }
    pixels = image.numpy()
    rgb = pixels.astype(np.float32)
    gray = (
        0.299 * rgb[..., 0]
        + 0.587 * rgb[..., 1]
        + 0.114 * rgb[..., 2]
    )
    brightness = float(np.mean(gray))
    tensor = tf.convert_to_tensor(gray[None, ..., None], dtype=tf.float32)
    laplacian_kernel = tf.constant(
        [[[[0.0]], [[1.0]], [[0.0]]],
         [[[1.0]], [[-4.0]], [[1.0]]],
         [[[0.0]], [[1.0]], [[0.0]]]],
        dtype=tf.float32,
    )
    laplacian = tf.nn.conv2d(
        tensor,
        laplacian_kernel,
        strides=[1, 1, 1, 1],
        padding="SAME",
    ).numpy()[0, ..., 0]
    sharpness = float(np.var(laplacian))
    if not math.isfinite(brightness) or not math.isfinite(sharpness):
        raise ValueError("Could not measure finite image-quality values")
    return {
        "brightness": brightness,
        "sharpness": sharpness,
    }
