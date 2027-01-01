import unittest

import tensorflow as tf

from app.image_quality import measure_image_quality


class ImageQualityTests(unittest.TestCase):
    def test_darkening_reduces_brightness_and_blurring_reduces_sharpness(self):
        black = tf.zeros((32, 32, 3), dtype=tf.uint8)
        pattern = tf.concat(
            (
                tf.zeros((32, 16, 3), dtype=tf.uint8),
                tf.ones((32, 16, 3), dtype=tf.uint8) * 255,
            ),
            axis=1,
        )
        pattern_bytes = tf.image.encode_png(pattern).numpy()
        dark_bytes = tf.image.encode_png(
            tf.cast(tf.cast(pattern, tf.float32) * 0.25, tf.uint8)
        ).numpy()
        blurred = tf.nn.avg_pool2d(
            tf.expand_dims(tf.cast(pattern, tf.float32), 0),
            ksize=7,
            strides=1,
            padding="SAME",
        )[0]
        blurred_bytes = tf.image.encode_png(
            tf.cast(blurred, tf.uint8)
        ).numpy()

        clean = measure_image_quality(pattern_bytes)
        dark = measure_image_quality(dark_bytes)
        blur = measure_image_quality(blurred_bytes)

        self.assertLess(dark["brightness"], clean["brightness"])
        self.assertLess(blur["sharpness"], clean["sharpness"])


if __name__ == "__main__":
    unittest.main()
