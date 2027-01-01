# Stage 2 Detection Evaluation

## Measurement protocol

- Window size: 20 images.
- Trials: 100 windows per condition.
- Corruption is applied before preprocessing:
  - Mild blur: 3x3 average kernel.
  - Medium blur: 7x7 average kernel.
  - Strong blur: 15x15 average kernel.
  - Mild darkening: 80% brightness.
  - Medium darkening: 55% brightness.
  - Strong darkening: 25% brightness.
  - Wrong-type: invalid image bytes.
- Each window uses a trial-specific deterministic random sample.
- Final results use 100 windows per condition and report both direct
  window detection and detection after two consecutive triggered windows.
- Brightness and variance-of-Laplacian sharpness are computed from original
  decoded pixels before model preprocessing and stored as numeric values.
- Wrong-type detection remains embedding/decode-based: invalid bytes do not
  produce embeddings.
- Temperature calibration is kept off (`temperature: 1.0`).

## Separate data sets

Each model uses disjoint, seed-shuffled partitions:

| Model | Reference | Threshold tuning | Final test |
|---|---:|---:|---:|
| Fracture | 200 | 200 | 1,917 |
| Flowers | 200 | 200 | 3,270 |

The threshold and final-test partitions are separate in the evaluator. The
threshold margin is selected only from threshold-tuning windows. Final-test
thresholds are never updated from final-test windows.

## Final results

### Fracture

| Condition | Without consecutive rule | With consecutive rule |
|---|---:|---:|
| Mild blur | 100% | 99% |
| Medium blur | 100% | 99% |
| Strong blur | 100% | 99% |
| Mild darkening | 35% | 14% |
| Medium darkening | 100% | 99% |
| Strong darkening | 100% | 99% |
| Wrong type | 100% | 99% |

- Threshold-tuning false alarms: 0%
- Final-test clean false alarms: 0%
- Strong-corruption target: 99–100%, meeting the 80% target.
- Miss: mild darkening remains below the 80% target.

### Flowers

| Condition | Without consecutive rule | With consecutive rule |
|---|---:|---:|
| Mild blur | 100% | 99% |
| Medium blur | 100% | 99% |
| Strong blur | 100% | 99% |
| Mild darkening | 56% | 30% |
| Medium darkening | 100% | 99% |
| Strong darkening | 100% | 99% |
| Wrong type | 100% | 99% |

- Threshold-tuning false alarms: 0%
- Final-test clean false alarms: 2%
- Strong-corruption target: 99–100%, meeting the 80% target.
- Miss: mild darkening remains below the 80% target.

## Combined-signal conclusion

The clean false-alarm and strong-corruption targets are met. The all-signal
target is not met for mild darkening in either model; this remains a reported
miss. No threshold was tuned or changed from the final-test result.
