"""Centralized dataset loader backed by Hugging Face Hub."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "data_config.yaml"
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def load_data_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load dataset configuration from YAML."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if "huggingface" not in config:
        raise ValueError(f"Missing 'huggingface' section in {path}")
    return config


def compute_file_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a local file in streaming chunks."""
    path = Path(file_path)
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_file_checksum(file_path: str | Path, expected_sha256: str) -> bool:
    """Return True if the file's SHA-256 digest matches ``expected_sha256``."""
    actual = compute_file_sha256(file_path)
    return actual.lower() == expected_sha256.strip().lower()


def get_dataset_metadata(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Return the configured Hugging Face dataset source metadata."""
    hf_cfg = load_data_config(config_path)["huggingface"]
    return dict(hf_cfg)


def get_dataset_path(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    force_download: bool = False,
    verify_checksum: bool = False,
) -> Path:
    """Download (or retrieve from HF cache) the dataset file and return its local path."""
    hf_cfg = load_data_config(config_path)["huggingface"]
    token = os.getenv("HF_TOKEN") or None
    revision = str(hf_cfg.get("revision", "main"))

    download_kwargs: dict[str, Any] = {
        "repo_id": hf_cfg["repo_id"],
        "filename": hf_cfg["filename"],
        "repo_type": hf_cfg.get("repo_type", "dataset"),
        "revision": revision,
        "token": token,
    }

    local_path: str | None = None
    # For immutable pinned commit SHAs, check the local HF cache first so cached
    # runs remain fast and work cleanly without network calls.
    if not force_download and _COMMIT_SHA_RE.match(revision):
        try:
            local_path = hf_hub_download(**download_kwargs, local_files_only=True)
        except LocalEntryNotFoundError:
            local_path = None

    if local_path is None:
        local_path = hf_hub_download(**download_kwargs, force_download=force_download)

    path = Path(local_path)
    expected_sha256 = hf_cfg.get("sha256")
    if verify_checksum and expected_sha256:
        actual_sha256 = compute_file_sha256(path)
        if actual_sha256.lower() != str(expected_sha256).strip().lower():
            raise ValueError(
                f"SHA-256 checksum mismatch for {path.name}: "
                f"expected {expected_sha256}, got {actual_sha256}."
            )

    return path


def load_dataset(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    force_download: bool = False,
    verify_checksum: bool = False,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load the Amazon Reviews CSV dataset into a pandas DataFrame."""
    csv_path = get_dataset_path(
        config_path=config_path,
        force_download=force_download,
        verify_checksum=verify_checksum,
    )
    return pd.read_csv(csv_path, **read_csv_kwargs)
