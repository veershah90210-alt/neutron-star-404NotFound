"""Reproducibility helpers: seeding, hardware/library snapshots, and resource CSV logging."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RESOURCE_LOG_PATH = Path("logs/resource_usage.csv")
RESOURCE_LOG_FIELDS = [
    "timestamp",
    "corpus",
    "run_id",
    "model",
    "revision",
    "stage",
    "student_training_tokens",
    "teacher_input_tokens",
    "teacher_output_tokens",
    "hardware",
    "elapsed_seconds",
    "seed",
    "outcome",
    "notes",
]

TRACKED_PACKAGES = [
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "safetensors",
    "sentencepiece",
    "protobuf",
    "huggingface_hub",
    "pyyaml",
    "psutil",
    "numpy",
]


def set_seed(seed: int) -> None:
    """Set random seeds across Python and any installed ML libraries."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def get_hardware_summary() -> str:
    parts = [f"cpu={platform.processor() or platform.machine()}"]
    try:
        import psutil

        ram_gb = psutil.virtual_memory().total / (1024**3)
        parts.append(f"ram={ram_gb:.2f}GB")
    except ImportError:
        pass

    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            parts.append(f"gpu={name} ({vram_gb:.2f}GB)")
        else:
            parts.append("gpu=none")
    except ImportError:
        parts.append("torch=not_installed")

    return "; ".join(parts)


def get_environment_snapshot() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "hardware": get_hardware_summary(),
        "packages": get_package_versions(),
    }


def log_resource_usage(
    *,
    corpus: str,
    run_id: str,
    model: str,
    revision: str,
    stage: str,
    student_training_tokens: int = 0,
    teacher_input_tokens: int = 0,
    teacher_output_tokens: int = 0,
    elapsed_seconds: float = 0.0,
    seed: int = 42,
    outcome: str = "pending",
    notes: str = "",
    hardware: str | None = None,
    log_path: Path = RESOURCE_LOG_PATH,
) -> Path:
    """Append a row to the official resource usage CSV (including failed runs)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "corpus": corpus,
        "run_id": run_id,
        "model": model,
        "revision": revision,
        "stage": stage,
        "student_training_tokens": int(student_training_tokens),
        "teacher_input_tokens": int(teacher_input_tokens),
        "teacher_output_tokens": int(teacher_output_tokens),
        "hardware": hardware or get_hardware_summary(),
        "elapsed_seconds": round(float(elapsed_seconds), 3),
        "seed": int(seed),
        "outcome": outcome,
        "notes": notes,
    }

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESOURCE_LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return log_path


if __name__ == "__main__":
    print(json.dumps(get_environment_snapshot(), indent=2))
