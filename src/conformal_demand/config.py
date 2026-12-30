"""Configuration loader for ConformalDemand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Project root is two levels up from src/conformal_demand/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_CONFIG_PATH = PROJECT_ROOT / "configs" / "data_config.yaml"


def load_yaml_config(path: str | Path = DEFAULT_DATA_CONFIG_PATH) -> dict[str, Any]:
    """Load a YAML configuration file and return it as a dictionary."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(data).__name__}")
    return data


def resolve_project_path(raw_path: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve relative config paths against the project root."""
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else base_dir / candidate
