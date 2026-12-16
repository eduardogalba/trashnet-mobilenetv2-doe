# Madrid Waste Guide

**Waste classification and recycling guidance for Madrid**
Software Verification & Validation | Universidad Politécnica de Madrid

Madrid Waste Guide is an independent academic project that takes a photo of a waste item, classifies its visual category with a MobileNetV2 model, and provides suggested recycling guidance for Madrid. The repository documents the project's progression from requirements and architecture (Milestone 1), through controlled model selection (Milestone 2), to a Streamlit application deployed with Docker (Milestone 3).

> **Disclaimer:** This is not an official Ayuntamiento de Madrid service and is not affiliated with or endorsed by the municipality. Predictions and disposal suggestions are educational, not authoritative. Check official local guidance when in doubt.

## Quick start: Milestone 3 application

**Requirements:** Docker Engine or Docker Desktop running Linux containers, port **8501** available, and the frozen checkpoint at `models/final/mobilenetv2_t06.keras`.

From the repository root:

```bash
docker build -f Dockerfile.app -t madrid-waste-guide:m3 .
docker run --rm -p 8501:8501 madrid-waste-guide:m3
```

Open **http://localhost:8501**, upload a JPEG or PNG image (maximum **10 MiB**), and click **Identify waste**. The application displays the predicted category, model softmax score, optional six-class scores, and suggested recycling guidance.

**Full deployment instructions, troubleshooting and validation checklist:** [README-M3.md](README-M3.md).

The checkpoint is required at build time. Its expected SHA-256 is:

```text
4b19c2bc8247a5b72aea589bd2f4eb98c92876fd60dacc7be64dc9a56e10cd20
```

Check it with `sha256sum models/final/mobilenetv2_t06.keras`. If the model is absent from a clone, obtain the exact frozen checkpoint before building. No retraining is required.

## Project milestones

### Milestone 1: Requirements and system design

Defined the user-facing problem, functional and non-functional requirements, and a modular architecture separating image acquisition, preprocessing, neural-network classification, application logic and recycling guidance. The application is an independent educational prototype for Madrid.

- [Milestone 1 report](docs/milestones/Milestone%201.pdf)

### Milestone 2: Experimentation and model selection

Studied three training factors in a balanced **2³ full factorial Design of Experiments**:

- Learning rate: `0.0001` or `0.001`
- Dropout: `0.2` or `0.5`
- Augmentation: `light` or `strong`

The design contained **8 treatments × 5 repetitions = 40 training runs**. Validation macro-F1 was the primary response. The Type-II factorial ANOVA identified a significant learning-rate × augmentation interaction. The selected **T06** treatment used learning rate `0.001`, dropout `0.2` and strong augmentation. The frozen final model was evaluated once on a held-out test set, producing **macro-F1 0.8093**. These are experimental results within the tested design, not a claim of universal optimality or production readiness.

- [Milestone 2 report](docs/milestones/Milestone%202.docx)
- [Milestone 2 presentation](docs/milestones/Milestone%202.pptx)
- [Dataset Card](docs/DATASET_CARD.md)
- [Model Card](docs/MODEL_CARD.md)
- [Experiment notebooks](notebooks/)

### Milestone 3: Application and portable deployment

Packages the frozen T06 checkpoint in a **CPU-only Docker** image with a **Streamlit** user interface. The application accepts images, shows the visual classification and softmax scores, and provides a separate, maintainable layer of Madrid-oriented recycling guidance. No model training takes place in the application.

- [Deployment and testing guide](README-M3.md)
- [Application source](app/)
- [Inference tests](tests/test_inference.py)

## Repository map

```text
app/                    Streamlit UI, preprocessing, inference, recycling guidance
.streamlit/             Streamlit server configuration
models/final/           Frozen MobileNetV2 T06 checkpoint
Dockerfile.app          CPU-only application container
requirements-app.txt    Application runtime dependencies
tests/                  Inference-contract tests
configs/                Experiment configuration files
src/                    Scientific training and evaluation pipeline
notebooks/              Experiment execution and statistical analysis
data/doe/               Frozen DoE tables and analysis inputs
data/splits/            Dataset split manifests
docs/milestones/         Milestone 1 and 2 deliverables
docs/                   Dataset and model documentation
scripts/                Experimental artifact utilities
README-M3.md            Detailed deployment guide
```

The raw TrashNet dataset, intermediate model checkpoints, local backups and bulky generated outputs are not needed to build the application and should not be included in the deployment image. The `.dockerignore` deliberately restricts the Docker build context to the app, Streamlit configuration, runtime requirements and final checkpoint.

## Inference and limitations

The classifier uses six classes in this exact order: **cardboard, glass, metal, paper, plastic, trash**. Uploaded images are converted to RGB, resized to **224 × 224**, and passed through MobileNetV2 preprocessing. The UI displays `trash` as **Other waste**.

- A softmax score is **not** a calibrated probability that the classification is correct.
- Material appearance alone does not always determine the correct municipal disposal route. This matters particularly for non-packaging plastic or metal, glass-like objects and the `trash` category.
- The model was evaluated on the TrashNet domain; real-world generalization remains uncertain.
- Recycling guidance is separate from the model and should be checked against [Ayuntamiento de Madrid](https://www.madrid.es/) information.

## Verification and portability

The repository includes basic inference tests in `tests/test_inference.py`. They are distinct from the cross-machine acceptance tests required for Milestone 3. Before submission, build and run the image from a **fresh clone** and record successful execution on the required group and peer-group laptops. Do not report unperformed tests as passed.

See [README-M3.md](README-M3.md) for test commands, model fingerprint checks, known compatibility considerations and the demonstration checklist.

## License

See [LICENSE](LICENSE) for the repository's software license. The TrashNet dataset and external material may have separate terms.
