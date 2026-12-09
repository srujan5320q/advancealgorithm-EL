"""Configuration loader for the multi-source agricultural copy-detection dataset pipeline."""

from pathlib import Path
from typing import Any, Dict

import yaml

import config

DEFAULT_CONFIG_YAML = config.DATASET_DIR / "config.yaml"


def load_dataset_config(config_path: Path = DEFAULT_CONFIG_YAML) -> Dict[str, Any]:
    """Load dataset/config.yaml and resolve all relative paths against crop-reuse-detection BASE_DIR."""
    path = Path(config_path)
    with open(path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    resolved_paths: Dict[str, Path] = {}
    for key, rel in cfg.get("paths", {}).items():
        p = Path(rel)
        if not p.is_absolute():
            p = (config.BASE_DIR / p).resolve()
        resolved_paths[key] = p
    cfg["resolved_paths"] = resolved_paths
    return cfg


def ensure_dataset_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Create all configured dataset directories if they do not exist."""
    paths: Dict[str, Path] = cfg["resolved_paths"]
    for key, p in paths.items():
        if key.endswith("_dir"):
            p.mkdir(parents=True, exist_ok=True)
    return paths
