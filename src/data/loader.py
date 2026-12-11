"""Centralized dataset loader backed by Hugging Face Hub."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "data_config.yaml"


def load_data_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load dataset configuration from YAML."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if "huggingface" not in config:
        raise ValueError(f"Missing 'huggingface' section in {path}")
    return config


def get_dataset_path(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    force_download: bool = False,
) -> Path:
    """Download (or retrieve from HF cache) the dataset file and return its local path."""
    hf_cfg = load_data_config(config_path)["huggingface"]
    token = os.getenv("HF_TOKEN") or None

    local_path = hf_hub_download(
        repo_id=hf_cfg["repo_id"],
        filename=hf_cfg["filename"],
        repo_type=hf_cfg.get("repo_type", "dataset"),
        revision=hf_cfg.get("revision", "main"),
        token=token,
        force_download=force_download,
    )
    return Path(local_path)


def load_dataset(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    force_download: bool = False,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load the Amazon Reviews CSV dataset into a pandas DataFrame."""
    csv_path = get_dataset_path(config_path=config_path, force_download=force_download)
    return pd.read_csv(csv_path, **read_csv_kwargs)
