from __future__ import annotations

from typing import Any
import tensorflow as tf


def build_model(config: dict[str, Any], number_of_classes: int) -> tf.keras.Model:
    height = config["image"]["height"]
    width = config["image"]["width"]
    channels = config["image"]["channels"]

    if config["model"]["backbone"] != "MobileNetV2":
        raise ValueError("This baseline supports only MobileNetV2")

    weights = "imagenet" if config["model"]["imagenet_weights"] else None
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(height, width, channels),
        include_top=False,
        weights=weights,
    )
    backbone.trainable = bool(config["model"]["trainable_backbone"])

    inputs = tf.keras.Input(shape=(height, width, channels), name="image")
    features = backbone(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(features)
    features = tf.keras.layers.Dropout(config["model"]["dropout"], name="dropout")(features)
    outputs = tf.keras.layers.Dense(number_of_classes, activation="softmax", name="classifier")(features)
    model = tf.keras.Model(inputs, outputs, name="trashnet_mobilenetv2")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config["training"]["learning_rate"]),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def build_callbacks(config: dict[str, Any], checkpoint_path: str):
    training = config["training"]
    return [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=training["early_stopping_patience"],
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=training["reduce_lr_factor"],
            patience=training["reduce_lr_patience"],
            min_lr=training["min_learning_rate"],
            verbose=1,
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
