from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


def load_split(path: str | Path, expected_classes: list[str] | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    frame = pd.read_csv(path)
    required = {"filepath", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing split columns in {path}: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"Split is empty: {path}")
    if frame["filepath"].duplicated().any():
        raise ValueError(f"Duplicate paths found in split: {path}")
    if expected_classes is not None:
        unknown = set(frame["label"]) - set(expected_classes)
        if unknown:
            raise ValueError(f"Unknown labels in {path}: {sorted(unknown)}")
    return frame


def build_augmentation(level: str, seed: int) -> tf.keras.Sequential:
    if level == "none":
        layers = []
    elif level == "light":
        layers = [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.03, fill_mode="reflect", seed=seed + 1),
            tf.keras.layers.RandomZoom(0.10, fill_mode="reflect", seed=seed + 2),
        ]
    elif level == "strong":
        layers = [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.07, fill_mode="reflect", seed=seed + 1),
            tf.keras.layers.RandomZoom(0.20, fill_mode="reflect", seed=seed + 2),
            tf.keras.layers.RandomTranslation(0.10, 0.10, fill_mode="reflect", seed=seed + 3),
            tf.keras.layers.RandomContrast(0.20, seed=seed + 4),
        ]
    else:
        raise ValueError(f"Unsupported augmentation level: {level}")
    return tf.keras.Sequential(layers, name=f"augmentation_{level}")


def _decode(path: tf.Tensor, label: tf.Tensor, image_size: tuple[int, int]):
    image = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, image_size, method="bilinear", antialias=True)
    image = tf.cast(image, tf.float32)
    return image, label


def make_dataset(
    frame: pd.DataFrame,
    project_root: str | Path,
    class_names: list[str],
    image_size: tuple[int, int],
    batch_size: int,
    training: bool,
    seed: int,
    augmentation_level: str = "none",
    cache: bool = False,
) -> tf.data.Dataset:
    root = Path(project_root)
    paths = [str(root / value) if not Path(value).is_absolute() else value for value in frame["filepath"]]
    lookup = {name: idx for idx, name in enumerate(class_names)}
    labels = frame["label"].map(lookup)
    if labels.isna().any():
        raise ValueError("At least one label is not present in class_names")

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels.astype("int32").to_numpy()))
    if training:
        dataset = dataset.shuffle(len(frame), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(lambda p, y: _decode(p, y, image_size), num_parallel_calls=AUTOTUNE)
    if cache:
        dataset = dataset.cache()
    dataset = dataset.batch(batch_size, drop_remainder=False)

    if training and augmentation_level != "none":
        augmenter = build_augmentation(augmentation_level, seed)
        dataset = dataset.map(
            lambda x, y: (augmenter(x, training=True), y),
            num_parallel_calls=AUTOTUNE,
        )

    dataset = dataset.map(
        lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(x), y),
        num_parallel_calls=AUTOTUNE,
    )
    return dataset.prefetch(AUTOTUNE)


def build_datasets(config: dict[str, Any]):
    project_root = Path(config["paths"]["project_root"])
    class_names = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    train = load_split(project_root / config["paths"]["train_csv"], class_names)
    validation = load_split(project_root / config["paths"]["validation_csv"], class_names)
    test = load_split(project_root / config["paths"]["test_csv"], class_names)

    image_size = (config["image"]["height"], config["image"]["width"])
    common = dict(
        project_root=project_root,
        class_names=class_names,
        image_size=image_size,
        batch_size=config["training"]["batch_size"],
        seed=config["experiment"]["seed"],
        cache=config["runtime"].get("cache_dataset", False),
    )
    train_ds = make_dataset(train, training=True, augmentation_level=config["augmentation"]["level"], **common)
    validation_ds = make_dataset(validation, training=False, augmentation_level="none", **common)
    test_ds = make_dataset(test, training=False, augmentation_level="none", **common)
    return train, validation, test, train_ds, validation_ds, test_ds, class_names
