# Stage 3 Start

## Reviewer feedback

- Labelling endpoints use `MLOPS_API_TOKEN`, the same token used for approval
  and rejection.
- Flagged-image storage defaults to off.
- Fracture remains `keep_flagged_images: false` and is not labelable.
- Flowers is `keep_flagged_images: true` for Stage 3 loop testing.
- Stored filenames are server-generated UUIDs, without original names or paths.
- Labelled images are deleted immediately; embedding, label, model ID, model
  version, and backbone version remain in SQLite.
- Flagged data and feedback SQLite databases are excluded from Git.

## Frozen Flowers split

The 3,669-image source yielded 3,666 kept files after exact duplicate handling:

- Training: 2,562
- Validation: 363
- Frozen test: 741
- Cross-class duplicate files excluded: 2
- Seed: 42
- Exact and near-copies are kept in the same split.
- `data/flower_photos_split_manifest.json` commits file names and SHA-256
  hashes, not images.
- A test fails if a hash appears in more than one split.

The fresh classifier was trained from an ImageNet EfficientNetB0 backbone and a
new five-class head. It did not load the current Flower candidate weights.
Training metrics:

- Epoch 1 validation accuracy: 90.91%
- Epoch 2 validation accuracy: 92.56%
- Epoch 3 validation accuracy: 93.11%

The new candidate is
`models/flowers/candidates/flower_efficientnetb0_clean_split.keras`. The frozen
741-image test set was not used during training or validation.

## Fracture overlap audit

`models/test` is not a frozen test set. It is used by the existing LoRA
training code as both training and validation source.

An 80/20 seeded audit produced 1,854 training and 463 test files, but found
289 exact file-hash overlaps across those reconstructed split lists. The
nearest embedding pairs include augmented/near-duplicate pairs at cosine
similarity 1.0, for example:

- `Non-Fractured (893)_1.jpg` / `Non-Fractured (893).jpg`
- `Non-Fractured (871)_1.jpg` / `Non-Fractured (871).jpg`
- `Non-Fractured (4201).jpg` / `Non-Fractured (4201)_1.jpg`
- `Non-Fractured (3728)_1.jpg` / `Non-Fractured (3728).jpg`
- `Fractured_2665_aug.jpg` / `Fractured_2665_aug_1.jpg`

Because of these overlaps, no fracture promotion gate has been built.
