from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.config import load_config
from src.dataset import build_datasets
from src.metrics import evaluate_predictions, save_confusion_matrix
from src.model import build_callbacks, build_model
from src.reproducibility import configure_gpu_memory_growth, configure_reproducibility


def parse_args():
    parser = argparse.ArgumentParser(description="Train the TrashNet MobileNetV2 baseline")
    parser.add_argument("--config", default="/workspace/configs/baseline.yaml")
    return parser.parse_args()


def main(config_path: str):
    config = load_config(config_path)
    configure_reproducibility(config["experiment"]["seed"], config["runtime"].get("deterministic_ops", True))
    gpus = configure_gpu_memory_growth()
    if not gpus:
        raise RuntimeError("TensorFlow did not detect a GPU")

    project_root = Path(config["paths"]["project_root"])
    run_id = config["experiment"]["run_id"]
    result_dir = project_root / config["paths"]["results_dir"] / run_id
    model_dir = project_root / config["paths"]["models_dir"]
    result_dir.mkdir(parents=True, exist_ok=False)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{run_id}.keras"

    shutil.copy2(config_path, result_dir / "config.yaml")
    train_df, validation_df, _, train_ds, validation_ds, _, class_names = build_datasets(config)
    model = build_model(config, len(class_names))
    model.summary()

    start = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=config["training"]["max_epochs"],
        callbacks=build_callbacks(config, str(model_path)),
        verbose=config["runtime"].get("verbose", 1),
    )
    elapsed = time.perf_counter() - start

    validation_loss, validation_accuracy = model.evaluate(validation_ds, verbose=0)
    derived, report, predictions, matrix = evaluate_predictions(model, validation_ds, class_names)
    history_frame = pd.DataFrame(history.history)
    history_frame.index.name = "epoch_index"
    best_epoch_index = int(history_frame["val_loss"].idxmin())

    metrics = {
        "run_id": run_id,
        "seed": config["experiment"]["seed"],
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "gpu_devices": [gpu.name for gpu in gpus],
        "train_images": int(len(train_df)),
        "validation_images": int(len(validation_df)),
        "epochs_executed": int(len(history_frame)),
        "best_epoch": best_epoch_index + 1,
        "training_seconds": float(elapsed),
        "validation_loss": float(validation_loss),
        "validation_accuracy": float(validation_accuracy),
        "validation_macro_precision": derived["macro_precision"],
        "validation_macro_recall": derived["macro_recall"],
        "validation_macro_f1": derived["macro_f1"],
        "validation_weighted_f1": derived["weighted_f1"],
    }

    history_frame.to_csv(result_dir / "history.csv")
    predictions.to_csv(result_dir / "predictions.csv", index=False)
    report.to_csv(result_dir / "classification_report.csv")
    save_confusion_matrix(matrix, class_names, result_dir / "confusion_matrix.png")
    (result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Model saved to: {model_path}")
    print(f"Artifacts saved to: {result_dir}")
    return metrics


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments.config)
