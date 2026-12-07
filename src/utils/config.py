"""Configuration loading and experiment reproducibility metadata persistence."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load YAML configuration file."""
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML configuration structure in {config_path}")
    return cfg


def collect_library_versions() -> Dict[str, str]:
    """Collect installed versions of key scientific and ML packages."""
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "wfdb",
        "pywt",
        "torch",
        "matplotlib",
        "seaborn",
        "yaml",
    ]
    versions: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in packages:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def save_run_metadata(
    output_dir: Path,
    config: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
    filename: str = "run_metadata.json",
) -> Path:
    """Persist config, library versions, timestamp, and optional split/model metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "library_versions": collect_library_versions(),
        "config": config,
    }
    if extra:
        payload.update(extra)

    out_path = output_dir / filename
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    # Also store a clean YAML copy of the active config
    yaml_path = output_dir / "resolved_config.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    return out_path
