import unittest

from app.calibration import TemperatureCalibration


class TemperatureCalibrationTests(unittest.TestCase):
    def test_temperature_fit_and_probability_calibration(self):
        logits = [
            [2.0, 0.0],
            [1.5, 0.2],
            [0.1, 1.8],
            [0.0, 2.2],
        ]
        labels = [0, 0, 1, 1]

        calibration = TemperatureCalibration.fit(logits, labels)
        calibrated = calibration.calibrate([0.4, 0.6])

        self.assertGreater(calibration.temperature, 0)
        self.assertLessEqual(calibration.temperature, 100)
        self.assertEqual(len(calibrated), 2)
        self.assertAlmostEqual(sum(calibrated), 1.0, places=6)

    def test_rejects_invalid_validation_data(self):
        with self.assertRaisesRegex(ValueError, "matching rows"):
            TemperatureCalibration.fit([[1.0, 0.0]], [])


if __name__ == "__main__":
    unittest.main()
