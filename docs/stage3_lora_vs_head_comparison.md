# Stage 3: Flowers LoRA vs Plain Head Retraining Comparison

Script: `scripts/compare_flowers_lora_vs_head.py`  
Raw results: `docs/stage3_lora_vs_head_results.json`

## Protocol and safeguards

- **Starting model:** `models/flowers/candidates/flower_efficientnetb0_clean_split.keras`
  (frozen EfficientNetB0 backbone, same starting `flower_classifier` kernel
  `(1280, 5)` and bias `(5,)` copied identically into every run).
- **Splits used:** `training` (`2,562` images) and `validation` (`363` images)
  from `data/flower_photos_split_manifest.json` only.
- **Safeguards verified:**
  - Manifest SHA-256 hashes verified disjoint across splits before extraction.
  - `frozen_test` (`741` images) was never opened, read, or evaluated.
  - No MLflow aliases or runs were modified.
  - Serving model (`models/flowers/flower_efficientnetb0.keras`) and existing
    candidate model were not modified.
- **Shared settings (all 6 runs):**
  - Seeds: `42`, `43`, `44` (3 runs per method, 6 runs total)
  - Epochs: `5`, batch size: `32`, dropout: `0.2`
  - Optimizer: `Adam(learning_rate=1e-4)`
  - Loss: `CategoricalCrossentropy()`
  - LoRA rank: `8` (matching `app.config.LORA_RANK`)
- **Feature extraction time (once, shared across all runs):** `72.092 s`

> **Parameter-count note:** Because `flower_classifier` is `Dense(1280 -> 5)`,
> LoRA at rank `8` introduces `lora_kernel_a (1280, 8)` + `lora_kernel_b (8, 5)`
> + `bias (5,)` = **10,285** trainable parameters (with the base kernel frozen),
> which is more parameters than the full plain head (`kernel (1280, 5)` +
> `bias (5,)` = **6,405** trainable parameters).

## Baseline (starting head, before retraining)

- Validation accuracy: `93.11%` (`0.931129`)
- Per-class recall: daisy `92.06%`, dandelion `96.63%`, roses `90.48%`,
  sunflowers `95.65%`, tulips `89.87%`

## Summary across 3 seeds

| Method | Trainable params | Mean val accuracy | Std | Mean training time | Std | Mean final val loss |
|---|---:|---:|---:|---:|---:|---:|
| Plain head | 6,405 | **93.48%** | 0.13% | **2.394 s** | 0.106 s | 0.2267 |
| Dense LoRA (rank 8) | 10,285 | 93.20% | 0.13% | 2.527 s | 0.079 s | 0.2399 |

### Mean per-class validation recall

| Class | Plain head | Dense LoRA (rank 8) | Difference (LoRA − plain) |
|---|---:|---:|---:|
| daisy | 93.12% | 92.06% | −1.06 pp |
| dandelion | 96.25% | 96.63% | +0.37 pp |
| roses | 92.06% | 91.01% | −1.06 pp |
| sunflowers | 95.65% | 95.65% | 0.00 pp |
| tulips | 89.87% | 89.87% | 0.00 pp |

### Individual runs

| Method | Seed | Val accuracy | Training time | Final val loss | daisy | dandelion | roses | sunflowers | tulips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain_head | 42 | 93.39% | 2.254 s | 0.2265 | 93.65% | 95.51% | 92.06% | 95.65% | 89.87% |
| plain_head | 43 | 93.39% | 2.510 s | 0.2265 | 92.06% | 96.63% | 92.06% | 95.65% | 89.87% |
| plain_head | 44 | 93.66% | 2.417 s | 0.2271 | 93.65% | 96.63% | 92.06% | 95.65% | 89.87% |
| lora | 42 | 93.39% | 2.430 s | 0.2398 | 92.06% | 96.63% | 92.06% | 95.65% | 89.87% |
| lora | 43 | 93.11% | 2.623 s | 0.2400 | 92.06% | 96.63% | 90.48% | 95.65% | 89.87% |
| lora | 44 | 93.11% | 2.527 s | 0.2398 | 92.06% | 96.63% | 90.48% | 95.65% | 89.87% |

## Decision

- Mean validation accuracy difference (LoRA − plain head): **−0.28 percentage points**
  (`-0.2755 pp`), well within the `< 2.00 pp` rule.
- **Selected method: plain head retraining.** It is simpler, has fewer trainable
  parameters (`6,405` vs `10,285`), slightly higher mean validation accuracy
  (`93.48%` vs `93.20%`), slightly faster training (`2.394 s` vs `2.527 s`), and
  equal or better mean recall on 4 of 5 classes.
