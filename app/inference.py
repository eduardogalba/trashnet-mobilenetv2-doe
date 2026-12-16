"""Pure inference adapter; no training, splits or experimental artifacts required."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import hashlib

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.constants import CLASSES, EXPECTED_MODEL_SHA256, IMAGE_SIZE, MAX_UPLOAD_BYTES


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float
    probabilities: dict[str, float]


def verify_model(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_MODEL_SHA256:
        raise ValueError(f"Model fingerprint mismatch: {digest}")
    return path


def load_model(path: str | Path):
    import tensorflow as tf
    return tf.keras.models.load_model(verify_model(path), compile=False)


def decode_upload(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Upload must be a nonempty image of at most 10 MiB")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Only JPEG and PNG images are supported")
            image.verify()
        with Image.open(BytesIO(data)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a readable JPEG or PNG") from exc


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Match dataset.py: RGB -> tf.image.resize(bilinear, antialias) -> MobileNetV2 preprocess."""
    import tensorflow as tf
    rgb = image.convert("RGB")
    x = tf.convert_to_tensor(np.asarray(rgb), dtype=tf.uint8)
    x = tf.image.resize(x, IMAGE_SIZE, method="bilinear", antialias=True)
    x = tf.cast(x, tf.float32)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    return tf.expand_dims(x, 0).numpy()


def predict(model, image: Image.Image) -> Prediction:
    values = np.asarray(model.predict(preprocess_image(image), verbose=0), dtype=np.float64)
    if values.shape != (1, len(CLASSES)):
        raise ValueError(f"Unexpected model output shape: {values.shape}")
    scores = values[0]
    if not np.isfinite(scores).all() or np.any(scores < 0) or not np.isclose(scores.sum(), 1.0, atol=1e-3):
        raise ValueError("Invalid model probabilities")
    index = int(scores.argmax())
    return Prediction(CLASSES[index], float(scores[index]), dict(zip(CLASSES, map(float, scores))))
