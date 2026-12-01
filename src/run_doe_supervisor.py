from __future__ import annotations

import argparse
import csv
import hashlib
import json
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

STOP_REQUESTED = False


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str, log_path: Path) -> None:
    line = f"{utc_now()} {message}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def request_stop(signum, _frame) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"\nStop requested by signal {signum}. The supervisor will stop after the active batch.", flush=True)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_design(design_path: Path, fingerprints_path: Path) -> str:
    fingerprints = json.loads(fingerprints_path.read_text(encoding="utf-8"))
    expected = fingerprints[design_path.name]
    actual = sha256_file(design_path)
    if actual != expected:
        raise RuntimeError(f"Frozen design fingerprint mismatch: expected {expected}, found {actual}")
    return actual


def load_registry(registry_path: Path) -> pd.DataFrame:
    return pd.read_csv(registry_path) if registry_path.exists() else pd.DataFrame()


def validate_completed_runs(
    registry: pd.DataFrame,
    expected_run_ids: set[str],
    results_root: Path,
    models_root: Path,
) -> set[str]:
    if registry.empty:
        return set()
    required_registry_columns = {
        "run_id", "status", "validation_macro_f1", "validation_accuracy",
        "validation_loss", "epochs_executed", "training_seconds",
    }
    missing = required_registry_columns - set(registry.columns)
    if missing:
        raise RuntimeError(f"Registry is missing columns: {sorted(missing)}")
    if registry["run_id"].duplicated().any():
        raise RuntimeError("Registry contains duplicate run_id values")
    unknown = set(registry["run_id"]) - expected_run_ids
    if unknown:
        raise RuntimeError(f"Registry contains run IDs outside the frozen design: {sorted(unknown)}")

    failed = registry.loc[registry["status"] == "failed"]
    running = registry.loc[registry["status"] == "running"]
    if not failed.empty:
        raise RuntimeError(f"Registry contains failed runs: {failed['run_id'].tolist()}")
    if not running.empty:
        raise RuntimeError(
            "Registry contains interrupted 'running' runs. Inspect them before resuming: "
            + str(running["run_id"].tolist())
        )

    completed = registry.loc[registry["status"] == "completed"].copy()
    if completed.empty:
        return set()
    if not completed["validation_macro_f1"].between(0, 1).all():
        raise RuntimeError("Invalid validation_macro_f1 found")
    if not completed["validation_accuracy"].between(0, 1).all():
        raise RuntimeError("Invalid validation_accuracy found")
    if not completed["validation_loss"].ge(0).all():
        raise RuntimeError("Invalid validation_loss found")
    if not completed["epochs_executed"].between(1, 30).all():
        raise RuntimeError("Invalid epochs_executed found")
    if not completed["training_seconds"].gt(0).all():
        raise RuntimeError("Invalid training_seconds found")

    required_artifacts = [
        "config.yaml", "metrics.json", "history.csv", "predictions.csv",
        "classification_report.csv", "confusion_matrix.png",
    ]
    for run_id in completed["run_id"]:
        run_dir = results_root / run_id
        for filename in required_artifacts:
            path = run_dir / filename
            if not path.exists() or path.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty artifact: {path}")
        model_path = models_root / f"{run_id}.keras"
        if not model_path.exists() or model_path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty model: {model_path}")
    return set(completed["run_id"])


def gpu_temperature() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=20,
        )
        return int(result.stdout.strip().splitlines()[0])
    except Exception:
        return None


def wait_for_temperature(max_temp_c: int, check_seconds: int, log_path: Path) -> None:
    while True:
        if STOP_REQUESTED:
            return
        temp = gpu_temperature()
        if temp is None:
            log("GPU temperature query unavailable; continuing after normal cooldown.", log_path)
            return
        if temp <= max_temp_c:
            log(f"GPU temperature {temp} C <= {max_temp_c} C; safe to continue.", log_path)
            return
        log(f"GPU temperature {temp} C > {max_temp_c} C; waiting {check_seconds} s.", log_path)
        time.sleep(check_seconds)


def run_supervisor(
    project_root: Path,
    batch_size: int,
    cooldown_seconds: int,
    max_temperature_c: int,
    temperature_check_seconds: int,
    max_batches: int | None,
) -> int:
    design_path = project_root / "data/doe/experiment_design.csv"
    fingerprints_path = project_root / "data/doe/SHA256SUMS.json"
    registry_path = project_root / "results/doe/experiment_results.csv"
    results_root = project_root / "results/doe"
    models_root = project_root / "models/doe"
    log_path = results_root / "night_supervisor.log"

    for path in (design_path, fingerprints_path):
        if not path.exists():
            raise FileNotFoundError(path)
    design = pd.read_csv(design_path).sort_values("execution_order")
    if len(design) != 40 or not design["run_id"].is_unique:
        raise RuntimeError("Frozen DoE design is invalid")
    expected_run_ids = set(design["run_id"])
    design_hash = verify_design(design_path, fingerprints_path)
    log(f"Supervisor started. Frozen design SHA-256={design_hash}; batch_size={batch_size}.", log_path)

    batch_number = 0
    while True:
        if STOP_REQUESTED:
            log("Stop requested; supervisor finished without starting a new batch.", log_path)
            return 0
        registry = load_registry(registry_path)
        completed = validate_completed_runs(registry, expected_run_ids, results_root, models_root)
        pending = design.loc[~design["run_id"].isin(completed)]
        log(f"Campaign status: completed={len(completed)}/40, pending={len(pending)}.", log_path)
        if pending.empty:
            verify_design(design_path, fingerprints_path)
            log("SUCCESS: all 40 DoE runs completed and validated.", log_path)
            return 0
        if max_batches is not None and batch_number >= max_batches:
            log(f"Configured max_batches={max_batches} reached; stopping cleanly.", log_path)
            return 0

        target = min(batch_size, len(pending))
        expected_batch_ids = pending.head(target)["run_id"].tolist()
        log(f"Starting batch {batch_number + 1}: {expected_batch_ids}.", log_path)
        process = subprocess.run(
            [sys.executable, "-m", "src.run_doe", "--max-runs", str(target)],
            cwd=project_root,
        )
        if process.returncode != 0:
            log(f"STOP: src.run_doe returned code {process.returncode}.", log_path)
            return process.returncode

        verify_design(design_path, fingerprints_path)
        registry = load_registry(registry_path)
        completed_after = validate_completed_runs(registry, expected_run_ids, results_root, models_root)
        missing_from_batch = set(expected_batch_ids) - completed_after
        if missing_from_batch:
            log(f"STOP: batch validation failed; not completed: {sorted(missing_from_batch)}.", log_path)
            return 2
        log(f"Batch {batch_number + 1} validated successfully: {expected_batch_ids}.", log_path)
        batch_number += 1

        if STOP_REQUESTED:
            log("Stop requested; active batch completed and validated. Supervisor stopping.", log_path)
            return 0

        if cooldown_seconds > 0:
            log(f"Cooldown: sleeping {cooldown_seconds} s.", log_path)
            time.sleep(cooldown_seconds)
        wait_for_temperature(max_temperature_c, temperature_check_seconds, log_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervise the frozen DoE campaign in validated sequential batches")
    parser.add_argument("--project-root", default="/workspace")
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--cooldown-seconds", type=int, default=300)
    parser.add_argument("--max-temperature-c", type=int, default=78)
    parser.add_argument("--temperature-check-seconds", type=int, default=120)
    parser.add_argument("--max-batches", type=int, default=None, help="Optional safety limit, useful for testing")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    raise SystemExit(run_supervisor(
        Path(args.project_root), args.batch_size, args.cooldown_seconds,
        args.max_temperature_c, args.temperature_check_seconds, args.max_batches,
    ))


if __name__ == "__main__":
    main()
