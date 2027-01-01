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
  - Wrong-type, valid cross-domain: flower photos sent to the fracture model,
    or fracture X-rays sent to the Flowers model.
  - Invalid bytes: separate input-validation test.
- Each window uses a trial-specific deterministic random sample.
- Final results use 100 windows per condition and report both direct
  window detection and detection after two consecutive triggered windows.
- Brightness and variance-of-Laplacian sharpness are computed from original
  decoded pixels before model preprocessing and stored as numeric values.
- Wrong-type valid-image detection uses embedding drift against the 200-image
  approved reference set. The clean-vs-clean AUC threshold is derived only from
  reference/threshold-tuning data, never from cross-domain windows.
- Invalid bytes are tested separately and do not serve as cross-domain samples.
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
| Valid flower photos sent to fracture | 100% | 99% |
| Invalid bytes, separate input test | 100% | 99% |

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
| Valid fracture X-rays sent to Flowers | 100% | 99% |
| Invalid bytes, separate input test | 100% | 99% |

- Threshold-tuning false alarms: 0%
- Final-test clean false alarms: 2%
- Strong-corruption target: 99–100%, meeting the 80% target.
- Miss: mild darkening remains below the 80% target.

## Medium-level results

| Model | Medium blur, no consecutive | Medium blur, consecutive | Medium darkening, no consecutive | Medium darkening, consecutive |
|---|---:|---:|---:|---:|
| Fracture | 100% | 99% | 100% | 99% |
| Flowers | 100% | 99% | 100% | 99% |

## Combined-signal conclusion

The clean false-alarm and strong-corruption targets are met. The all-signal
target is not met for mild darkening in either model; this remains a reported
miss. No threshold was tuned or changed from the final-test result.

## Known limits

- Mild darkening is not detected reliably: fracture reaches 35%/14% and
  Flowers reaches 56%/30% without/with the consecutive-window rule.
- Temperature scaling is off (`temperature: 1.0`) because no separate
  temperature-validation set was approved for this evaluation.
- Flowers evaluation images overlap the candidate training data. The candidate
  was trained on 2,936 training and 734 validation images from the same
  3,670-image Flower dataset, and the evaluator has no frozen holdout that
  excludes those training images. Flowers results are therefore not evidence
  of independent generalization.

Valid cross-domain wrong-type thresholds were not retuned from flower/X-ray
windows. Fracture used a clean-vs-clean embedding AUC threshold of 0.675474;
Flowers used 0.668812. Invalid bytes use input validation separately and are
not included in the valid cross-domain result.

Fracture accuracy figures and drift false-alarm estimates are invalid or
optimistic: `models/test` has 289 exact hash overlaps across reconstructed
training/test lists. Fracture is no longer evaluated or retrained; it remains
only as a pipeline demonstration.
