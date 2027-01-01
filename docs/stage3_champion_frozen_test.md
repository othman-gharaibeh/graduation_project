# Stage 3: Flowers Champion Frozen Test Score

Scored once via `scripts.promote_flowers.evaluate` on the frozen 741-image test
split from `data/flower_photos_split_manifest.json`. Nothing was changed based
on this score (no weights, thresholds, configs, MLflow aliases, or serving path
updates).

- **Model:** `models/flowers/candidates/flower_efficientnetb0_clean_split.keras`
- **Manifest:** `data/flower_photos_split_manifest.json`
- **Split:** `frozen_test` (`741` images)
- **Accuracy:** `91.63%` (`0.9163292847503374`)

## Per-class recall

| Class | Recall |
|---|---:|
| daisy | 89.06% (`0.890625`) |
| dandelion | 96.13% (`0.9613259668508287`) |
| roses | 89.23% (`0.8923076923076924`) |
| sunflowers | 94.33% (`0.9432624113475178`) |
| tulips | 88.20% (`0.8819875776397516`) |
