import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class TemperatureCalibration:
    temperature: float

    def calibrate(self, probabilities: Iterable[float]) -> list[float]:
        values = [float(value) for value in probabilities]
        if not values or any(value <= 0 or not math.isfinite(value) for value in values):
            raise ValueError("Probabilities must be positive and finite")
        logits = [math.log(value) for value in values]
        scaled = [
            math.exp(logit / self.temperature)
            for logit in logits
        ]
        total = sum(scaled)
        if total <= 0 or not math.isfinite(total):
            raise ValueError("Could not normalize calibrated probabilities")
        return [value / total for value in scaled]

    @classmethod
    def fit(
        cls,
        logits: Iterable[Iterable[float]],
        labels: Iterable[int],
    ) -> "TemperatureCalibration":
        import numpy as np

        logit_rows = np.asarray(list(logits), dtype=float)
        label_rows = np.asarray(list(labels), dtype=int)
        if logit_rows.ndim != 2 or len(logit_rows) != len(label_rows):
            raise ValueError("Logits and labels must have matching rows")
        if len(logit_rows) < 2:
            raise ValueError("Temperature scaling needs at least two validation samples")
        if logit_rows.shape[1] < 2:
            raise ValueError("Temperature scaling needs at least two classes")
        if np.isinf(logit_rows).any() or np.isnan(logit_rows).any():
            raise ValueError("Validation logits must be finite")
        if set(label_rows.tolist()) - set(range(logit_rows.shape[1])):
            raise ValueError("Validation labels do not match class columns")

        def objective(temperature: float) -> float:
            scaled = logit_rows / temperature
            scaled -= scaled.max(axis=1, keepdims=True)
            log_softmax = scaled - np.log(
                np.exp(scaled).sum(axis=1, keepdims=True)
            )
            return float(-log_softmax[np.arange(len(label_rows)), label_rows].mean())

        temperatures = np.geomspace(0.05, 100.0, 80)
        losses = [objective(float(temperature)) for temperature in temperatures]
        best_index = int(np.argmin(losses))
        return cls(temperature=float(temperatures[best_index]))
