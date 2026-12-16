# Madrid Waste Guide

**Milestone 3 | Software Verification & Validation | Universidad Politécnica de Madrid**

Madrid Waste Guide is an independent academic application that classifies an uploaded waste image using the frozen **MobileNetV2 T06** model and presents **suggested recycling guidance for Madrid**. It is not an official Ayuntamiento de Madrid service.

The project connects the Milestone 1 requirements (image acquisition, classification, model score, result and recycling guidance) with the model selected in Milestone 2. The recycling guidance is maintained separately from the neural-network inference logic.

## Features

- Upload a **JPEG or PNG** image of one main waste item, up to **10 MiB**.
- Preview the uploaded image and select **Identify waste**.
- Classify one of six visual categories: **cardboard, glass, metal, paper, plastic, trash** (displayed as **Other waste**).
- Show the predicted category, its softmax score, and optional scores for all six classes.
- Show suggested Madrid recycling guidance, including disposal conditions and exceptions.
- Run locally in a **CPU-only Docker container**, without CUDA or NVIDIA drivers.

**Important:** softmax scores are not calibrated probabilities of correctness. A visual material category does not necessarily determine the correct municipal waste fraction, especially for non-packaging plastic or metal, unusual glass items, or the TrashNet `trash` class. Consult official Ayuntamiento de Madrid guidance when in doubt.

## Requirements

- Docker Engine or Docker Desktop configured for **Linux containers**.
- Port **8501** available on the host.
- Sufficient memory for TensorFlow CPU; **4 GB free memory is recommended**, not a measured minimum.
- The frozen model file at `models/final/mobilenetv2_t06.keras` must be present **before building**.

The model is loaded for inference only; the application does **not** retrain it. Its expected SHA-256 is:

```text
4b19c2bc8247a5b72aea589bd2f4eb98c92876fd60dacc7be64dc9a56e10cd20
```

Check the file before building:

```sh
sha256sum models/final/mobilenetv2_t06.keras
```

If the model is not included in the Git repository, obtain the exact frozen artifact through the project's documented distribution method. **Do not substitute another checkpoint.**

## Quick start with Docker

From the repository root:

```sh
docker build -f Dockerfile.app -t madrid-waste-guide:m3 .
docker run --rm --name madrid-waste-guide -p 8501:8501 madrid-waste-guide:m3
```

Open **http://localhost:8501** in a browser. Upload a JPEG/PNG and click **Identify waste**. Stop the container with `Ctrl+C`.

To verify the running service from another terminal:

```sh
docker ps
docker inspect --format='{{.State.Health.Status}}' madrid-waste-guide
curl -f http://localhost:8501/_stcore/health
```

The first prediction may take longer while TensorFlow loads the checkpoint.

## Project structure

```text
app/
  constants.py          # Class order, image dimensions, model path and SHA-256
  inference.py          # Input validation, preprocessing and frozen-model inference
  recycling_guidance.py # Madrid guidance independent of TensorFlow
  streamlit_app.py      # User interface
.streamlit/config.toml  # Streamlit configuration, including upload limit
models/final/
  mobilenetv2_t06.keras # Required frozen checkpoint
Dockerfile.app          # CPU-only deployment image
requirements-app.txt    # Application dependencies
tests/test_inference.py # Basic upload, preprocessing and inference-contract tests
README-M3.md            # This deployment guide
```

Training scripts, DoE results, notebooks, raw TrashNet images and intermediate checkpoints are **not needed** to run the app and are excluded from the Docker build context.

## Inference contract

1. Decode the uploaded JPEG/PNG and convert to RGB.
2. Resize to **224 × 224** using TensorFlow bilinear resizing with antialiasing.
3. Convert to `float32` and apply `tf.keras.applications.mobilenet_v2.preprocess_input`.
4. Run the frozen `.keras` model with `compile=False` and no augmentation.
5. Interpret the six softmax outputs in this exact order: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.

The app also honors EXIF orientation. For strict parity against the original TensorFlow image pipeline, use a reference image without nontrivial EXIF orientation.

## Tests

To run the existing tests in a Python environment compatible with `requirements-app.txt`:

```sh
python -m pip install -r requirements-app.txt pytest
python -m pytest tests/test_inference.py -q
```

These tests cover upload validation, preprocessing shape/range and six-class output mapping. They do **not** by themselves prove parity with the frozen Milestone 2 predictions.

**Recommended parity check:** take a reference image listed in `results/final/test_predictions.csv`, run it through the application adapter and compare the predicted class and, where available, scores with the frozen evaluation record. Do not use the held-out test set to tune the application or model.

## Cross-machine acceptance checklist

The Milestone 3 deployment should be checked on the required laptops, including those of the assigned peer group. Record the actual outcome for each machine; do not mark unperformed tests as passed.

For each machine record:

- Operating system, CPU architecture (`amd64`/`arm64`) and Docker version.
- Successful Docker build and container startup.
- Healthy Streamlit endpoint on port 8501.
- JPEG and PNG upload, image preview and prediction.
- Six finite softmax outputs whose sum is approximately 1.
- Recycling guidance for the predicted class.
- Container stop and restart.

On ARM machines, check image/platform compatibility and build performance before the live demonstration. The application does not require a GPU.

## Troubleshooting

- **Port already in use:** stop the other service or publish a different host port, e.g. `-p 8502:8501`, then open `http://localhost:8502`.
- **`No module named app`:** ensure `Dockerfile.app` sets `PYTHONPATH=/app` and rebuild.
- **`.streamlit` missing during build:** ensure `.dockerignore` allows both `.streamlit/` and `.streamlit/**`.
- **Model not found or SHA-256 mismatch:** verify the exact frozen checkpoint is present at `models/final/mobilenetv2_t06.keras` before building.
- **Container exits or inference fails:** inspect logs with `docker logs madrid-waste-guide` (use a detached container if needed).
- **Build context permission error:** exclude unrelated local files and use the deployment `.dockerignore`; do not include `data/raw/`, `backups/` or intermediate models.

## Scope and attribution

This is an **independent university project**, not affiliated with or endorsed by Ayuntamiento de Madrid. Recycling guidance is educational and should be checked against the [official municipal website](https://www.madrid.es/).

The classifier was evaluated on the TrashNet domain; performance on unfamiliar scenes, multiple objects or different waste streams is not established by this deployment.

See the repository's `LICENSE` for software licensing terms and `docs/MODEL_CARD.md` for model limitations.
