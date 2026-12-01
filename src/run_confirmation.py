from __future__ import annotations

import argparse
import copy
import json
import platform
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import tensorflow as tf
import yaml

from src.config import load_config
from src.dataset import load_split, make_dataset
from src.metrics import evaluate_predictions, save_confusion_matrix
from src.model import build_callbacks, build_model
from src.reproducibility import configure_gpu_memory_growth, configure_reproducibility

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
METRIC_COLUMNS = [
    "validation_macro_f1", "validation_accuracy", "validation_loss",
    "validation_macro_precision", "validation_macro_recall",
    "validation_weighted_f1", "training_seconds", "epochs_executed", "best_epoch",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return value


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def validate_confirmation_spec(spec: dict[str, Any]) -> dict[str, Any]:
    recommendation_path = Path(spec["recommendation_file"])
    if not recommendation_path.exists():
        raise FileNotFoundError(recommendation_path)
    recommendation = json.loads(recommendation_path.read_text(encoding="utf-8"))
    expected = spec["expected_configuration"]
    assert recommendation["selected_treatment"] == spec["expected_treatment"] == "T06"
    assert float(recommendation["learning_rate"]) == float(expected["learning_rate"]) == 0.001
    assert float(recommendation["dropout"]) == float(expected["dropout"]) == 0.2
    assert recommendation["augmentation_level"] == expected["augmentation_level"] == "strong"
    seeds = [int(seed) for seed in spec["confirmation_seeds"]]
    assert len(seeds) == 5 and len(set(seeds)) == 5
    assert set(seeds).isdisjoint({1103, 2207, 3301, 4409, 5501})
    return recommendation


def config_for_confirmation(base: dict[str, Any], spec: dict[str, Any], run_id: str, seed: int) -> dict[str, Any]:
    config = copy.deepcopy(base)
    expected = spec["expected_configuration"]
    config["experiment"].update({"name": "confirmation", "run_id": run_id, "seed": seed})
    config["training"]["learning_rate"] = float(expected["learning_rate"])
    config["model"]["dropout"] = float(expected["dropout"])
    config["augmentation"]["level"] = expected["augmentation_level"]
    config["paths"]["results_dir"] = spec["results_dir"]
    config["paths"]["models_dir"] = spec["models_dir"]
    return config


def build_train_and_validation(config: dict[str, Any]):
    """Build only train and validation datasets. The test CSV is never opened."""
    project_root = Path(config["paths"]["project_root"])
    train_path = project_root / config["paths"]["train_csv"]
    validation_path = project_root / config["paths"]["validation_csv"]
    train = load_split(train_path, CLASS_NAMES)
    validation = load_split(validation_path, CLASS_NAMES)
    common = dict(
        project_root=project_root,
        class_names=CLASS_NAMES,
        image_size=(config["image"]["height"], config["image"]["width"]),
        batch_size=config["training"]["batch_size"],
        seed=config["experiment"]["seed"],
        cache=config["runtime"].get("cache_dataset", False),
    )
    train_ds = make_dataset(
        train, training=True, augmentation_level=config["augmentation"]["level"], **common
    )
    validation_ds = make_dataset(
        validation, training=False, augmentation_level="none", **common
    )
    return train, validation, train_ds, validation_ds


def train_confirmation(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    configure_reproducibility(
        config["experiment"]["seed"], config["runtime"].get("deterministic_ops", True)
    )
    gpus = configure_gpu_memory_growth()
    if not gpus:
        raise RuntimeError("TensorFlow did not detect a GPU")

    project_root = Path(config["paths"]["project_root"])
    run_id = config["experiment"]["run_id"]
    result_dir = project_root / config["paths"]["results_dir"] / run_id
    model_dir = project_root / config["paths"]["models_dir"]
    if result_dir.exists():
        raise FileExistsError(f"Result directory already exists: {result_dir}")
    result_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{run_id}.keras"
    shutil.copy2(config_path, result_dir / "config.yaml")

    train_df, validation_df, train_ds, validation_ds = build_train_and_validation(config)
    model = build_model(config, len(CLASS_NAMES))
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
    derived, report, predictions, matrix = evaluate_predictions(model, validation_ds, CLASS_NAMES)
    history_frame = pd.DataFrame(history.history)
    history_frame.index.name = "epoch_index"
    best_epoch_index = int(history_frame["val_loss"].idxmin())

    metrics = {
        "run_id": run_id,
        "experiment_type": "confirmation",
        "selected_treatment": "T06",
        "seed": int(config["experiment"]["seed"]),
        "learning_rate": float(config["training"]["learning_rate"]),
        "dropout": float(config["model"]["dropout"]),
        "augmentation_level": config["augmentation"]["level"],
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "gpu_devices": [gpu.name for gpu in gpus],
        "train_images": int(len(train_df)),
        "validation_images": int(len(validation_df)),
        "test_set_accessed": False,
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
    save_confusion_matrix(matrix, CLASS_NAMES, result_dir / "confusion_matrix.png")
    (result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def run_confirmation(spec_path: str | Path, max_runs: int | None = None) -> pd.DataFrame:
    spec_path = Path(spec_path)
    spec = load_yaml(spec_path)
    recommendation = validate_confirmation_spec(spec)
    base = load_config(spec["base_config"])
    project_root = Path(base["paths"]["project_root"])
    results_root = project_root / spec["results_dir"]
    configs_root = results_root / "_configs"
    registry_path = results_root / "confirmation_results.csv"
    results_root.mkdir(parents=True, exist_ok=True)
    configs_root.mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(registry_path) if registry_path.exists() else pd.DataFrame()
    if not registry.empty and (registry["status"] == "running").any():
        raise RuntimeError("Interrupted running confirmation exists; inspect before resuming")
    if not registry.empty and (registry["status"] == "failed").any():
        raise RuntimeError("Failed confirmation exists; inspect before resuming")
    completed = set(registry.loc[registry["status"] == "completed", "run_id"]) if not registry.empty else set()

    executed_now = 0
    for index, seed in enumerate(spec["confirmation_seeds"], start=1):
        run_id = f"confirmation_{index:03d}"
        if run_id in completed:
            print(f"Skipping completed confirmation: {run_id}")
            continue
        if max_runs is not None and executed_now >= max_runs:
            break

        config = config_for_confirmation(base, spec, run_id, int(seed))
        config_path = configs_root / f"{run_id}.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        record = {
            "run_id": run_id, "selected_treatment": "T06", "seed": int(seed),
            "learning_rate": 0.001, "dropout": 0.2, "augmentation_level": "strong",
            "status": "running", "started_at_utc": utc_now(), "completed_at_utc": None,
            "error": None, "test_set_accessed": False,
        }
        registry = registry.loc[registry["run_id"] != run_id] if not registry.empty else registry
        registry = pd.concat([registry, pd.DataFrame([record])], ignore_index=True)
        atomic_write_csv(registry, registry_path)

        print(f"\n=== {run_id}/5: T06, seed={seed} ===")
        try:
            metrics = train_confirmation(config, config_path)
            record.update(metrics)
            record.update({"status": "completed", "completed_at_utc": utc_now()})
        except Exception as exc:
            error_path = results_root / f"{run_id}_error.txt"
            error_path.write_text(traceback.format_exc(), encoding="utf-8")
            record.update({
                "status": "failed", "completed_at_utc": utc_now(),
                "error": f"{type(exc).__name__}: {exc}",
            })

        registry = registry.loc[registry["run_id"] != run_id]
        registry = pd.concat([registry, pd.DataFrame([record])], ignore_index=True)
        atomic_write_csv(registry.sort_values("run_id"), registry_path)
        executed_now += 1
        if record["status"] == "failed":
            raise RuntimeError(f"Confirmation {run_id} failed; see {error_path}")

    completed_registry = registry.loc[registry["status"] == "completed"].copy()
    print(f"Completed confirmations: {len(completed_registry)}/5")
    print(f"Registry: {registry_path}")
    return registry.sort_values("run_id")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run five validation-only confirmation trainings for T06")
    parser.add_argument("--spec", default="/workspace/configs/confirmation.yaml")
    parser.add_argument("--max-runs", type=int, default=None)
    args = parser.parse_args()
    run_confirmation(args.spec, args.max_runs)


if __name__ == "__main__":
    main()
