from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.config import load_config
from src.train import main as train_main

RESULT_COLUMNS = [
    "validation_macro_f1", "validation_accuracy", "validation_loss",
    "validation_macro_precision", "validation_macro_recall",
    "validation_weighted_f1", "training_seconds", "epochs_executed", "best_epoch",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_design(design_path: Path, fingerprints_path: Path) -> str:
    expected = json.loads(fingerprints_path.read_text(encoding="utf-8"))[design_path.name]
    actual = sha256_file(design_path)
    if actual != expected:
        raise RuntimeError(f"Frozen design fingerprint mismatch: expected {expected}, found {actual}")
    return actual


def validate_design(design: pd.DataFrame) -> None:
    required = {
        "execution_order", "run_id", "treatment_id", "repetition", "seed",
        "learning_rate", "dropout", "augmentation_level",
        "A_learning_rate_code", "B_dropout_code", "C_augmentation_code",
    }
    missing = required - set(design.columns)
    if missing:
        raise ValueError(f"Missing design columns: {sorted(missing)}")
    if len(design) != 40 or not design["run_id"].is_unique:
        raise ValueError("The frozen design must contain 40 unique runs")
    if design["execution_order"].tolist() != list(range(1, 41)):
        raise ValueError("Execution order must be exactly 1..40")
    if not design.groupby("treatment_id").size().eq(5).all():
        raise ValueError("Each treatment must contain exactly five repetitions")


def config_for_run(base: dict[str, Any], row: pd.Series) -> dict[str, Any]:
    config = copy.deepcopy(base)
    config["experiment"].update({"name": "doe", "run_id": row.run_id, "seed": int(row.seed)})
    config["training"]["learning_rate"] = float(row.learning_rate)
    config["model"]["dropout"] = float(row.dropout)
    config["augmentation"]["level"] = str(row.augmentation_level)
    config["paths"]["results_dir"] = "results/doe"
    config["paths"]["models_dir"] = "models/doe"
    return config


def result_record(row: pd.Series, status: str, metrics=None, error=None) -> dict[str, Any]:
    record = {
        "execution_order": int(row.execution_order), "run_id": row.run_id,
        "treatment_id": row.treatment_id, "repetition": int(row.repetition),
        "seed": int(row.seed), "learning_rate": float(row.learning_rate),
        "dropout": float(row.dropout), "augmentation_level": row.augmentation_level,
        "status": status, "started_at_utc": None, "completed_at_utc": None,
        "error": error,
    }
    if metrics:
        for column in RESULT_COLUMNS:
            record[column] = metrics.get(column)
    return record


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def run_doe(base_config_path: str, design_path: str, max_runs: int | None = None, continue_on_error: bool = False):
    base = load_config(base_config_path)
    project_root = Path(base["paths"]["project_root"])
    design_file = Path(design_path)
    fingerprint_file = design_file.parent / "SHA256SUMS.json"
    design_hash = verify_frozen_design(design_file, fingerprint_file)
    design = pd.read_csv(design_file).sort_values("execution_order").reset_index(drop=True)
    validate_design(design)

    results_root = project_root / "results" / "doe"
    configs_root = results_root / "_configs"
    registry_path = results_root / "experiment_results.csv"
    results_root.mkdir(parents=True, exist_ok=True)
    configs_root.mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(registry_path) if registry_path.exists() else pd.DataFrame()
    completed = set(registry.loc[registry.get("status", pd.Series(dtype=str)) == "completed", "run_id"]) if not registry.empty else set()
    executed_now = 0

    for _, row in design.iterrows():
        if row.run_id in completed:
            print(f"Skipping completed run: {row.run_id}")
            continue
        if max_runs is not None and executed_now >= max_runs:
            break

        run_dir = results_root / row.run_id
        if run_dir.exists():
            raise FileExistsError(f"Unregistered or incomplete run directory exists: {run_dir}")

        config = config_for_run(base, row)
        config_path = configs_root / f"{row.run_id}.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        record = result_record(row, "running")
        record["started_at_utc"] = datetime.now(timezone.utc).isoformat()
        registry = registry[registry["run_id"] != row.run_id] if not registry.empty else registry
        registry = pd.concat([registry, pd.DataFrame([record])], ignore_index=True)
        atomic_write_csv(registry.sort_values("execution_order"), registry_path)

        print(f"\n=== {row.run_id} ({row.execution_order}/40), {row.treatment_id}: lr={row.learning_rate}, dropout={row.dropout}, augmentation={row.augmentation_level}, seed={row.seed} ===")
        try:
            metrics = train_main(str(config_path))
            record = result_record(row, "completed", metrics=metrics)
            record["started_at_utc"] = registry.loc[registry["run_id"] == row.run_id, "started_at_utc"].iloc[-1]
            record["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            error_path = results_root / f"{row.run_id}_error.txt"
            error_path.write_text(traceback.format_exc(), encoding="utf-8")
            record = result_record(row, "failed", error=f"{type(exc).__name__}: {exc}")
            record["started_at_utc"] = registry.loc[registry["run_id"] == row.run_id, "started_at_utc"].iloc[-1]
            record["completed_at_utc"] = datetime.now(timezone.utc).isoformat()

        registry = registry[registry["run_id"] != row.run_id]
        registry = pd.concat([registry, pd.DataFrame([record])], ignore_index=True)
        atomic_write_csv(registry.sort_values("execution_order"), registry_path)
        executed_now += 1
        verify_frozen_design(design_file, fingerprint_file)

        if record["status"] == "failed" and not continue_on_error:
            raise RuntimeError(f"Run {row.run_id} failed. See {error_path}")

    verify_frozen_design(design_file, fingerprint_file)
    completed_count = int((registry["status"] == "completed").sum()) if not registry.empty else 0
    print(f"Completed runs: {completed_count}/40")
    print(f"Frozen design SHA-256: {design_hash}")
    print(f"Registry: {registry_path}")
    return registry.sort_values("execution_order")


def main():
    parser = argparse.ArgumentParser(description="Run the frozen 40-run DoE sequentially and resumably")
    parser.add_argument("--base-config", default="/workspace/configs/baseline.yaml")
    parser.add_argument("--design", default="/workspace/data/doe/experiment_design.csv")
    parser.add_argument("--max-runs", type=int, default=None, help="Execute at most N pending runs in this invocation")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    run_doe(args.base_config, args.design, args.max_runs, args.continue_on_error)


if __name__ == "__main__":
    main()
