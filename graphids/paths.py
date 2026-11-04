"""Dataset registry and runtime paths; import-safe on login nodes."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_DIR: Path = PROJECT_ROOT / "configs"
DATASET_REGISTRY_PATH: Path = CONFIG_DIR / "data" / "datasets.json"


@lru_cache(maxsize=1)
def _dotenv_values() -> dict[str, str]:
    path = PROJECT_ROOT / ".env"
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


def env_value(key: str) -> str | None:
    return os.environ.get(key) or _dotenv_values().get(key)


def lake_root() -> str:
    """Resolve `$GRAPHIDS_LAKE_ROOT`, fail-fast if unset.

    Cross-user shared root: holds mlflow.db, cache/, mlartifacts/, slurm/.
    """
    lr = env_value("GRAPHIDS_LAKE_ROOT")
    if not lr:
        raise RuntimeError(
            "GRAPHIDS_LAKE_ROOT unset — set it to the shared data lake root"
        )
    return lr


def trial_dir() -> Path:
    """Root for GraphIDS run directories.

    Override with ``GRAPHIDS_RUN_ROOT``. Otherwise use ``$GRAPHIDS_LAKE_ROOT/runs``
    when available, falling back to ``<project>/runs`` for local development.
    """
    if override := env_value("GRAPHIDS_RUN_ROOT"):
        return Path(override)
    if lake := env_value("GRAPHIDS_LAKE_ROOT"):
        return Path(lake) / "runs"
    return PROJECT_ROOT / "runs"


def slurm_log_dir() -> Path:
    if override := env_value("GRAPHIDS_SLURM_LOG_DIR"):
        return Path(override)
    if lake := env_value("GRAPHIDS_LAKE_ROOT"):
        return Path(lake) / "slurm"
    return PROJECT_ROOT / "slurm"


@lru_cache(maxsize=1)
def load_catalog() -> dict[str, dict[str, Any]]:
    """Flat view of ``configs/data/datasets.json`` — ``{dataset: {name, **entry}}``.

    Cached once per process. The on-disk format is already flat; the `name`
    field is added so callers can iterate values without losing the key.
    """
    if not DATASET_REGISTRY_PATH.is_file():
        raise FileNotFoundError(f"Dataset registry missing: {DATASET_REGISTRY_PATH}")
    registry = json.loads(DATASET_REGISTRY_PATH.read_text())
    return {name: {"name": name, **entry} for name, entry in registry.items()}
