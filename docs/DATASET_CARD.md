# Dataset Card: TrashNet Experimental Dataset

## Dataset summary

This project uses a cleaned and reproducibly partitioned version of the TrashNet image dataset for six-class waste classification with MobileNetV2.

- **Task:** single-label image classification
- **Classes:** `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`
- **Original valid images:** 2,527
- **Excluded images:** 3 conflicting exact duplicates
- **Experimental images:** 2,524
- **Image format:** JPEG, RGB
- **Primary experimental response:** validation macro-F1
- **Final evaluation set:** held-out test split, evaluated once

The raw dataset is treated as immutable. Cleaning decisions are represented through manifests and an explicit exclusion file rather than by deleting source images.

## Dataset provenance

TrashNet was selected in Milestone 1 as the dataset for assessing transfer learning with MobileNetV2. The local raw copy is stored under:

```text
data/raw/trashnet/
```

The repository does not version the raw images. Reproducibility is instead supported through file paths, labels, dimensions, formats, SHA-256 hashes, exclusions, fixed split files, and fingerprints.

## Class distribution

### Original valid dataset

| Class | Images |
|---|---:|
| cardboard | 403 |
| glass | 501 |
| metal | 410 |
| paper | 594 |
| plastic | 482 |
| trash | 137 |
| **Total** | **2,527** |

### Clean experimental dataset

| Class | Images |
|---|---:|
| cardboard | 403 |
| glass | 501 |
| metal | 409 |
| paper | 594 |
| plastic | 480 |
| trash | 137 |
| **Total** | **2,524** |

The class distribution is imbalanced. `trash` is the smallest class with 137 images, while `paper` is the largest with 594. For this reason, validation macro-F1 was selected as the primary DoE response instead of accuracy.

## Data validation and cleaning

The validation pipeline checked:

- presence of the six expected class directories;
- image readability and corruption;
- image format, color mode, dimensions, and file size;
- SHA-256 content hashes;
- duplicate paths and exact content duplicates;
- duplicate labels across classes.

Five `.DS_Store` files were identified as non-image metadata and excluded by the validity filter. They were not counted as corrupted images.

### Cross-class exact duplicates

SHA-256 validation detected three exact duplicate pairs assigned to conflicting classes. Visual review showed that the retained copies were consistently labelled as `glass`.

| Retained file | Excluded file | Exclusion reason |
|---|---|---|
| `data/raw/trashnet/glass/glass389.jpg` | `data/raw/trashnet/plastic/plastic332.jpg` | Exact cross-class duplicate with inconsistent label |
| `data/raw/trashnet/glass/glass115.jpg` | `data/raw/trashnet/metal/metal91.jpg` | Exact cross-class duplicate with inconsistent label |
| `data/raw/trashnet/glass/glass176.jpg` | `data/raw/trashnet/plastic/plastic152.jpg` | Exact cross-class duplicate with inconsistent label |

The source files remain in the immutable raw directory. Exclusion decisions are recorded in:

```text
data/dataset_exclusions.csv
```

The cleaned dataset is represented by:

```text
data/dataset_manifest_clean.csv
```

The cleaned manifest contains 2,524 valid images with unique file paths and unique SHA-256 hashes.

## Splitting strategy

A single stratified partition was generated with `random_state=42` and frozen before baseline training or the DoE.

| Split | Images | Observed ratio |
|---|---:|---:|
| Train | 1,766 | 69.97% |
| Validation | 379 | 15.02% |
| Test | 379 | 15.02% |
| **Total** | **2,524** | **100%** |

### Per-class split distribution

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| cardboard | 282 | 61 | 60 | 403 |
| glass | 350 | 75 | 76 | 501 |
| metal | 286 | 62 | 61 | 409 |
| paper | 416 | 89 | 89 | 594 |
| plastic | 336 | 72 | 72 | 480 |
| trash | 96 | 20 | 21 | 137 |
| **Total** | **1,766** | **379** | **379** | **2,524** |

The split-generation notebook verified that paths and SHA-256 hashes are disjoint across train, validation, and test. No excluded image is present in any split.

## Split fingerprints

The frozen split fingerprints are:

| Artifact | SHA-256 |
|---|---|
| `train.csv` | `75ad61f810dc42c99940a8e7250bd1dfab8b8faf329afa1896de9f6d69095ab7` |
| `validation.csv` | `74144b71f6abe94e251313a68f15ff10012ce03946ba5a36b5ea6cb0a09a6af4` |
| `test.csv` | `0d0e1806d00476cb5a364b579c90e5d035ee2c55cd56f13c48c73dd698fbe554` |
| `split_summary.json` | `4d4948175931e203280c676c27db30b03437c90d3268c0bdaab49af8d352e248` |

The final evaluation manifest confirms the same test split fingerprint.

## Intended use

The dataset is intended for:

- academic evaluation of transfer learning with MobileNetV2;
- controlled DoE analysis of learning rate, dropout, and augmentation;
- comparison of validation macro-F1 across repeated training runs;
- one final held-out test evaluation after model selection and confirmation.

## Out-of-scope uses

The dataset and resulting model should not be treated as sufficient evidence for deployment in uncontrolled real-world waste-classification scenarios. It is not intended for safety-critical decisions or autonomous waste handling without additional validation.

## Preprocessing and augmentation

All images are decoded as RGB and resized directly to `224 x 224`. MobileNetV2 `preprocess_input` is then applied.

Augmentation is applied only to the training split. The selected T06 configuration uses the project's predefined `strong` augmentation pipeline. Validation and test images are never augmented.

Direct resizing from the original 4:3 images to a square input introduces geometric distortion. This choice was kept constant across all treatments to preserve internal experimental validity.

## Experimental usage

- The train split was used to fit model weights.
- The validation split was used for early stopping, checkpoint selection, DoE response measurement, treatment selection, and confirmation.
- The test split remained untouched until T06 had been selected and confirmed.
- The test split was evaluated once using final seed `12107`.

## Final test context

The final model was evaluated on 379 test images.

- Test accuracy: `0.828496`
- Test macro-F1: `0.809263`
- Test weighted-F1: `0.827415`

Per-class performance is documented in `results/final/test_classification_report.csv`. The minority `trash` class obtained F1 `0.685714` and recall `0.571429`, showing that class imbalance and visual heterogeneity remain material limitations.

## Known limitations and biases

1. **Class imbalance.** `trash` has substantially fewer images than the other classes.
2. **Controlled imagery.** TrashNet images are largely captured under controlled conditions and may not represent kitchens, streets, recycling points, cluttered scenes, variable illumination, occlusion, or multiple objects.
3. **Single-label formulation.** Real waste images may contain multiple materials, whereas this dataset assigns one class per image.
4. **Taxonomy limitations.** The six classes do not cover many real-world categories such as organic waste, textiles, batteries, electronic waste, composite packaging, or hazardous material.
5. **Small dataset.** The experimental dataset contains only 2,524 images, limiting external validity.
6. **Direct square resize.** Resizing 4:3 images to `224 x 224` can distort object geometry.
7. **Minority-class uncertainty.** Test support for `trash` is only 21 images, so per-class estimates have high uncertainty.
8. **Domain shift.** Strong internal test performance does not establish deployment performance on citizen-submitted images.

## Reproducibility artifacts

```text
data/dataset_manifest.csv
data/dataset_manifest_clean.csv
data/dataset_exclusions.csv
data/dataset_summary.json
data/splits/train.csv
data/splits/validation.csv
data/splits/test.csv
data/splits/split_summary.json
data/splits/SHA256SUMS.json
data/doe/experiment_design.csv
data/doe/experiment_results.csv
data/doe/FINAL_SHA256SUMS.json
data/doe/confirmation_results.csv
data/doe/confirmation_results_SHA256.json
results/final/evaluation_manifest.json
```

The frozen DoE results are associated with Git commit:

```text
52b88f4e58f4b66a38e02d65170358f8e1c38564
```

A later delivery commit should be created after adding the final evaluation artifacts and this Dataset Card.

## Maintenance policy

The raw dataset, clean manifest, exclusion decisions, split files, DoE observations, confirmation observations, and final evaluation artifacts are immutable experimental evidence.

Any future dataset revision must:

1. use a new dataset version identifier;
2. produce new manifests and fingerprints;
3. regenerate splits explicitly;
4. rerun the complete experiment rather than mixing results across dataset versions;
5. preserve the current frozen version for auditability.
