# Model Card: MobileNetV2 TrashNet Classifier

## Model overview

This model is a six-class waste-image classifier developed for Milestone 2 using transfer learning with MobileNetV2 and a controlled Design of Experiments (DoE) process.

- **Architecture:** MobileNetV2
- **Initialization:** ImageNet pretrained weights
- **Backbone:** frozen during the complete experiment
- **Input:** RGB image resized to `224 x 224`
- **Output classes:** `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`
- **Framework:** TensorFlow 2.17 / Keras
- **Final selected treatment:** T06
- **Final random seed:** `12107`
- **Primary model-selection metric:** validation macro-F1

The model is an academic experimental artifact. It is not presented as production-ready for uncontrolled waste-classification environments.

## Intended use

The model is intended for:

- academic evaluation of transfer learning for waste classification;
- controlled comparison of neural-network training hyperparameters through a full factorial experiment;
- analysis of learning-rate, dropout, and augmentation effects and interactions;
- demonstrating a reproducible model-selection and held-out-test procedure.

## Out-of-scope use

The model should not be used as the sole classifier in production waste-management, safety-critical, hazardous-material, or automated sorting applications without additional external validation.

The model has not been validated for:

- citizen-submitted photographs;
- multi-object scenes;
- severe occlusion;
- uncontrolled lighting and backgrounds;
- waste categories outside the six TrashNet classes;
- hazardous, organic, electronic, textile, or composite waste.

## Dataset

The model uses the cleaned TrashNet experimental dataset documented in `docs/DATASET_CARD.md`.

- Original valid images: **2,527**
- Cross-class duplicate copies excluded: **3**
- Experimental images: **2,524**
- Train: **1,766**
- Validation: **379**
- Test: **379**

The dataset is imbalanced. The minority `trash` class contains 137 images in total and 21 images in the held-out test set. This class imbalance motivated the use of macro-F1 as the primary experiment response.

## Preprocessing

The input pipeline is fixed across baseline, pilots, DoE, confirmation, and final training:

1. Decode JPEG as RGB.
2. Resize to `224 x 224` using bilinear interpolation with antialiasing.
3. Apply train-only augmentation when configured.
4. Apply MobileNetV2 `preprocess_input`.
5. Batch with size 16.
6. Prefetch using `tf.data.AUTOTUNE`.

Validation and test images are never augmented.

## Model architecture

The classifier is composed of:

```text
224 x 224 x 3 input
        |
        v
MobileNetV2 backbone
ImageNet weights
frozen
        |
        v
GlobalAveragePooling2D
        |
        v
Dropout
        |
        v
Dense(6, softmax)
```

The backbone remained frozen during the complete DoE. Fine-tuning of MobileNetV2 convolutional blocks was intentionally excluded to keep the experimental design focused and internally consistent.

## Training protocol

Controlled parameters included:

- Optimizer: Adam
- Loss: sparse categorical cross-entropy
- Batch size: 16
- Maximum epochs: 30
- Early stopping: validation loss, patience 5, restore best weights
- Learning-rate reduction: `ReduceLROnPlateau`
- Model checkpoint: minimum validation loss
- Hardware: NVIDIA GeForce GTX 1660 Ti, 6 GB VRAM
- Framework: TensorFlow 2.17

The same frozen train/validation/test partition was used throughout the project.

## Baseline

The baseline used:

- learning rate: `0.001`
- dropout: `0.2`
- augmentation: `light`

It completed 15 epochs, restored epoch 10, and achieved:

- Validation accuracy: **0.8021**
- Validation macro-F1: **0.7519**
- Validation loss: **0.5198**

The baseline validated the end-to-end training, metric, checkpoint, and artifact pipeline. It was not used as evidence that its hyperparameters were optimal.

## Hyperparameter selection methodology

A full factorial `2^3` DoE was used.

### Factor A: learning rate

- Low: `0.0001`
- High: `0.001`

### Factor B: dropout

- Low: `0.2`
- High: `0.5`

### Factor C: augmentation

- Low: `light`
- High: `strong`

The design contained:

- 8 unique treatments;
- 5 repetitions per treatment;
- 40 total experimental runs;
- randomized execution order;
- the same five training seeds symmetrically reused across treatments.

The held-out test set was not used during the DoE.

## Statistical model validation

The full factorial model used validation macro-F1 as response:

```text
Y ~ A * B * C
```

Before interpreting ANOVA, model assumptions were checked.

### Residual normality

- Shapiro-Wilk statistic: **0.989843**
- p-value: **0.972605**

At alpha `0.05`, residual normality was not rejected. The residual Q-Q plot was also inspected graphically.

### Homogeneity of variance

Median-centered Levene test:

- Statistic: **1.003941**
- p-value: **0.446753**

At alpha `0.05`, equality of treatment variances was not rejected using the predefined robust median-centered criterion.

A mean-centered Levene sensitivity check produced a different result (`p = 0.000834`). This discrepancy is retained as a methodological caveat rather than hidden.

## ANOVA findings

The factorial ANOVA identified:

- Learning rate: **significant**, `p = 6.36e-7`
- Dropout: not significant, `p = 0.137402`
- Augmentation main effect: not significant, `p = 0.515127`
- Learning rate x dropout: not significant, `p = 0.691602`
- **Learning rate x augmentation: significant, `p = 0.013547`**
- Dropout x augmentation: not significant, `p = 0.752322`
- Three-factor interaction: not significant, `p = 0.403630`

Because learning rate and augmentation participate in a significant interaction, they are not interpreted independently. The effect of strong augmentation differs depending on learning-rate level.

## Selected configuration: T06

T06 was selected as the final configuration:

- Learning rate: **0.001**
- Dropout: **0.2**
- Augmentation: **strong**

Across the five DoE repetitions, T06 achieved:

- Mean validation macro-F1: **0.781504**
- Standard deviation: **0.003465**
- Minimum: **0.776057**
- Maximum: **0.784950**
- Mean training time: approximately **48.6 minutes**

T06 was selected because it combined the highest mean validation macro-F1 with low observed variability and was consistent with the significant learning-rate x augmentation interaction.

## Confirmation experiment

The selected T06 configuration was repeated with five new random seeds not used in the DoE.

### Confirmation results

- Mean validation macro-F1: **0.774703**
- Standard deviation: **0.016662**
- Minimum: **0.750723**
- Maximum: **0.794216**
- Difference from DoE T06 mean: **-0.006800**
- Welch sensitivity comparison p-value: **0.418313**

The confirmation mean was operationally consistent with the DoE result, although the confirmation seeds showed greater variability. The Welch check is treated as descriptive sensitivity evidence, not proof of statistical equivalence.

No additional hyperparameter selection was performed after confirmation.

## Final model training

Following confirmation, T06 was frozen and a final model was trained with a new predefined seed:

- Final seed: **12107**
- Treatment: T06
- Learning rate: `0.001`
- Dropout: `0.2`
- Augmentation: `strong`
- Maximum epochs: 30
- Epochs executed: **17**
- Best epoch: **12**
- Training time: approximately **48.1 minutes**

The checkpoint was selected using validation loss before the test set was accessed.

## Final held-out test results

The frozen model was evaluated once on the 379-image held-out test set.

- **Accuracy:** `0.828496`
- **Macro-F1:** `0.809263`
- **Weighted-F1:** `0.827415`
- **Macro precision:** `0.8328`
- **Macro recall:** `0.7988`
- **Test loss:** `0.4795`

The final test macro-F1 is a single held-out evaluation, not a mean over multiple final seeds, and should not be interpreted as directly comparable to the five-run validation means without this distinction.

## Per-class test performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 0.914 | 0.883 | 0.898 | 60 |
| glass | 0.812 | 0.737 | 0.772 | 76 |
| metal | 0.720 | 0.885 | 0.794 | 61 |
| paper | 0.900 | 0.910 | 0.905 | 89 |
| plastic | 0.795 | 0.806 | 0.800 | 72 |
| trash | 0.857 | 0.571 | 0.686 | 21 |

The strongest test performance is observed for `paper` and `cardboard`. The main per-class limitation is `trash`: precision is high when the class is predicted, but recall is only about 0.57. Given the support of only 21 test images, this estimate also has substantial sampling uncertainty.

## Evaluation safeguards

Model selection and evaluation were deliberately separated:

1. DoE treatments were evaluated only on validation.
2. T06 was selected from the factorial analysis.
3. Five new-seed confirmation runs used validation only.
4. The final seed and T06 configuration were fixed before test access.
5. The final checkpoint was selected by validation loss.
6. The held-out test set was evaluated once.
7. No hyperparameter changes are permitted in response to test results.

The final evaluation manifest records:

```text
state = completed
test_evaluations = 1
selected_treatment = T06
final_seed = 12107
```

## Limitations

### Dataset and domain shift

TrashNet largely contains controlled single-object imagery. The final test set is drawn from the same dataset distribution. Performance therefore does not establish generalization to citizen photographs, street scenes, kitchens, recycling facilities, variable lighting, occlusion, clutter, or multiple waste objects.

### Class imbalance

The `trash` class is substantially underrepresented. Even with macro-F1 as the primary selection metric, the final test recall for `trash` is materially lower than for most other classes.

### Limited taxonomy

The six-class taxonomy omits many operationally relevant waste categories. Predictions outside these classes are undefined.

### Frozen backbone

The MobileNetV2 backbone was intentionally frozen to preserve the controlled experiment. Fine-tuning upper convolutional layers could potentially improve performance, but was outside the selected DoE and must be evaluated as a new experiment rather than inferred from these results.

### Statistical limitations

There are five repetitions per factorial treatment. This satisfies the Milestone requirement and enables estimation of experimental error, but effect estimates remain based on a relatively small repeated-run sample.

The median-centered Levene test supports variance homogeneity, while a mean-centered sensitivity variant does not. This discrepancy should be disclosed when discussing ANOVA robustness.

### Final test uncertainty

Only one final trained model was evaluated on the held-out test set. The final `0.809263` macro-F1 therefore describes that frozen model and test sample, not a distribution of final-model performance across random seeds.

## Ethical and operational considerations

Incorrect material classification could lead to incorrect disposal recommendations. The model should therefore be treated as decision support rather than authoritative waste-management guidance unless externally validated for the target operating environment.

Performance disparities across classes should be surfaced to downstream users. In particular, lower `trash` recall means the system can miss a meaningful fraction of examples belonging to that category.

## Reproducibility

### Final model

```text
models/final/mobilenetv2_t06.keras
SHA-256:
4b19c2bc8247a5b72aea589bd2f4eb98c92876fd60dacc7be64dc9a56e10cd20
```

### Test split

```text
data/splits/test.csv
SHA-256:
0d0e1806d00476cb5a364b579c90e5d035ee2c55cd56f13c48c73dd698fbe554
```

### Final metrics

```text
results/final/metrics.json
SHA-256:
d6c756a51090be84ab685615739ea8d289cedfc0a473bd4e4e99e600c641a963
```

### Evaluation manifest

```text
results/final/evaluation_manifest.json
SHA-256:
eac197308fa1128e3504bb25af3708ffd12adbf92a68578d1c6bd323c705bf69
```

Additional fingerprints are recorded in:

```text
results/final/FINAL_ARTIFACTS_SHA256.json
```

The frozen 40-run DoE dataset is fingerprinted separately under `data/doe/`.

## Key project artifacts

```text
docs/DATASET_CARD.md
data/dataset_manifest_clean.csv
data/dataset_exclusions.csv
data/splits/
data/doe/experiment_design.csv
data/doe/experiment_results.csv
data/doe/doe_analysis_dataset.csv
data/doe/confirmation_results.csv
results/doe_analysis/
results/confirmation/
results/final/
models/final/mobilenetv2_t06.keras
configs/final_model.yaml
src/final_evaluation.py
```

## Model status

**Status: experimental academic model, evaluation complete and frozen.**

Any future change to architecture, backbone trainability, preprocessing, augmentation, class weighting, dataset, taxonomy, hyperparameters, or test protocol creates a new model version and requires a new validation process. The current held-out test result must not be reused as a model-selection signal.
