from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.config import load_config
from src.train import main as train_main


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return value


def config_for_run(base: dict[str, Any], run: dict[str, Any], results_dir: str, models_dir: str) -> dict[str, Any]:
    config = copy.deepcopy(base)
    config["experiment"]["name"] = "pilot"
    config["experiment"]["run_id"] = str(run["run_id"])
    config["experiment"]["seed"] = int(run["seed"])
    config["training"]["learning_rate"] = float(run["learning_rate"])
    config["model"]["dropout"] = float(run["dropout"])
    config["augmentation"]["level"] = str(run["augmentation_level"])
    config["paths"]["results_dir"] = results_dir
    config["paths"]["models_dir"] = models_dir
    return config


def pilot_result_row(run: dict[str, Any], metrics: dict[str, Any] | None, status: str, error: str | None = None) -> dict[str, Any]:
    row = {
        "run_id": run["run_id"],
        "seed": int(run["seed"]),
        "learning_rate": float(run["learning_rate"]),
        "dropout": float(run["dropout"]),
        "augmentation_level": run["augmentation_level"],
        "status": status,
        "error": error,
    }
    if metrics:
        for column in [
            "validation_macro_f1", "validation_accuracy", "validation_loss",
            "validation_macro_precision", "validation_macro_recall",
            "validation_weighted_f1", "training_seconds", "epochs_executed", "best_epoch",
        ]:
            row[column] = metrics.get(column)
    return row


def run_pilots(pilots_path: str | Path, continue_on_error: bool = False) -> pd.DataFrame:
    spec = load_yaml(pilots_path)
    base_path = Path(spec["base_config"])
    base = load_config(base_path)
    project_root = Path(base["paths"]["project_root"])
    results_root = project_root / spec["results_dir"]
    temp_config_dir = results_root / "_configs"
    summary_path = results_root / "pilot_results.csv"
    results_root.mkdir(parents=True, exist_ok=True)
    temp_config_dir.mkdir(parents=True, exist_ok=True)

    if summary_path.exists():
        existing = pd.read_csv(summary_path)
    else:
        existing = pd.DataFrame()

    rows = []
    for run in spec["pilots"]:
        run_id = run["run_id"]
        if not existing.empty and (existing["run_id"] == run_id).any():
            previous = existing.loc[existing["run_id"] == run_id].iloc[-1]
            if previous.get("status") == "completed":
                print(f"Skipping completed pilot: {run_id}")
                rows.append(previous.to_dict())
                continue

        run_result_dir = results_root / run_id
        if run_result_dir.exists():
            raise FileExistsError(
                f"Pilot result directory already exists without a completed registry entry: {run_result_dir}. "
                "Inspect it before deleting or rerunning."
            )

        config = config_for_run(base, run, spec["results_dir"], spec["models_dir"])
        config_path = temp_config_dir / f"{run_id}.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(f"\n=== Running {run_id}: lr={run['learning_rate']}, dropout={run['dropout']}, augmentation={run['augmentation_level']}, seed={run['seed']} ===")
        try:
            metrics = train_main(str(config_path))
            row = pilot_result_row(run, metrics, "completed")
        except Exception as exc:
            row = pilot_result_row(run, None, "failed", f"{type(exc).__name__}: {exc}")
            print(f"Pilot failed: {row['error']}")
            rows.append(row)
            pd.DataFrame(rows).to_csv(summary_path, index=False)
            if not continue_on_error:
                raise
            continue
        rows.append(row)
        pd.DataFrame(rows).to_csv(summary_path, index=False)

    final = pd.DataFrame(rows)
    final.to_csv(summary_path, index=False)
    print(f"\nPilot registry: {summary_path}")
    return final
