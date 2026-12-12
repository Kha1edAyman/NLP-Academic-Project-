"""End-to-end orchestration and artifact I/O for Phase 03 (Label Engineering & Splitting)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.labeling import (
    LabelEngineeringConfig,
    LabelingResult,
    apply_label_engineering,
    load_label_config,
)
from src.data.loader import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    compute_file_sha256,
    get_dataset_metadata,
    load_dataset,
)
from src.data.splitting import (
    SplitResult,
    SplittingConfig,
    load_splitting_config,
    split_dataset,
)
from src.data.validation import ValidationResult, validate_dataset

logger = logging.getLogger(__name__)


@dataclass
class Phase03PipelineResult:
    """Container for all outputs produced by the Phase 03 pipeline."""

    labeling_result: LabelingResult
    split_result: SplitResult
    source_validation: ValidationResult | None
    output_paths: dict[str, Path]
    metadata: dict[str, Any]


def _resolve_path(path_str: str | Path, project_root: Path) -> Path:
    """Resolve a potentially relative path against ``project_root``."""
    p = Path(path_str)
    return p if p.is_absolute() else (project_root / p)


def _save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Persist a DataFrame to Parquet or CSV based on file extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported output file format {suffix!r} for {path}.")


def _load_dataframe(path: Path) -> pd.DataFrame:
    """Load a DataFrame from Parquet or CSV based on file extension."""
    if not path.exists():
        raise FileNotFoundError(
            f"Phase 03 artifact not found at {path}. "
            "Run 'python scripts/run_phase03.py' first to generate Phase 03 outputs."
        )
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input file format {suffix!r} for {path}.")


def save_phase03_artifacts(
    labeling_result: LabelingResult,
    split_result: SplitResult,
    label_config: LabelEngineeringConfig,
    split_config: SplittingConfig,
    project_root: Path = PROJECT_ROOT,
    source_metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Save Phase 03 datasets, metrics JSONs, and reproducibility metadata."""
    labeled_path = _resolve_path(label_config.output_path, project_root)
    label_metrics_path = _resolve_path(label_config.metrics_path, project_root)

    split_dir = _resolve_path(split_config.output_dir, project_root)
    train_path = split_dir / split_config.train_filename
    val_path = split_dir / split_config.val_filename
    test_path = split_dir / split_config.test_filename
    metadata_path = split_dir / split_config.metadata_filename
    split_metrics_path = _resolve_path(split_config.metrics_path, project_root)

    _save_dataframe(labeling_result.df, labeled_path)
    _save_dataframe(split_result.train_df, train_path)
    _save_dataframe(split_result.val_df, val_path)
    _save_dataframe(split_result.test_df, test_path)

    label_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    label_metrics_path.write_text(
        json.dumps(labeling_result.summary, indent=2), encoding="utf-8"
    )

    split_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    split_metrics_path.write_text(
        json.dumps(split_result.summary, indent=2), encoding="utf-8"
    )

    artifact_hashes = {
        "labeled_reviews": compute_file_sha256(labeled_path),
        "train": compute_file_sha256(train_path),
        "val": compute_file_sha256(val_path),
        "test": compute_file_sha256(test_path),
    }

    metadata: dict[str, Any] = {
        "phase": "Phase 03 — Label Engineering & Data Splitting",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": source_metadata or {},
        "label_engineering_config": label_config.to_dict(),
        "splitting_config": split_config.to_dict(),
        "dimensions": {
            "labeled_rows": int(len(labeling_result.df)),
            "labeled_columns": list(labeling_result.df.columns),
            "excluded_rows": int(len(labeling_result.excluded_df)),
            "train_rows": int(len(split_result.train_df)),
            "val_rows": int(len(split_result.val_df)),
            "test_rows": int(len(split_result.test_df)),
            "split_columns": list(split_result.train_df.columns),
            "dtypes": {col: str(dt) for col, dt in split_result.train_df.dtypes.items()},
        },
        "artifact_sha256": artifact_hashes,
        "leakage_validation": split_result.validation.to_dict(),
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    output_paths = {
        "labeled_reviews": labeled_path,
        "train": train_path,
        "val": val_path,
        "test": test_path,
        "metadata": metadata_path,
        "label_metrics": label_metrics_path,
        "split_metrics": split_metrics_path,
    }
    return output_paths, metadata


def run_phase03_pipeline(
    df: pd.DataFrame | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
    label_config: LabelEngineeringConfig | None = None,
    split_config: SplittingConfig | None = None,
    verify_checksum: bool = True,
    validate_input: bool = True,
    save_outputs: bool = True,
) -> Phase03PipelineResult:
    """Execute the complete Phase 03 pipeline from dataset load to validated splits."""
    lbl_cfg = label_config if label_config is not None else load_label_config(config_path)
    spl_cfg = split_config if split_config is not None else load_splitting_config(config_path)
    lbl_cfg.validate()
    spl_cfg.validate()

    source_meta: dict[str, Any] = {}
    if df is None:
        logger.info("Loading dataset via centralized Hugging Face loader...")
        source_meta = get_dataset_metadata(config_path)
        input_df = load_dataset(config_path=config_path, verify_checksum=verify_checksum)
    else:
        input_df = df

    source_validation: ValidationResult | None = None
    if validate_input:
        logger.info("Running Phase 01 structural & schema validation...")
        val_cfg_path: str | Path | None = config_path if Path(config_path).exists() else None
        source_validation = validate_dataset(input_df, config_path=val_cfg_path)
        if not source_validation.is_valid:
            raise ValueError(
                f"Input dataset failed Phase 01 validation:\n{source_validation.summary()}"
            )

    logger.info("Applying Phase 03 label engineering...")
    labeling_result = apply_label_engineering(input_df, config=lbl_cfg)

    logger.info(
        "Applying Phase 03 group-aware stratified splitting (%s)...", spl_cfg.strategy
    )
    split_result = split_dataset(
        labeling_result.df,
        config=spl_cfg,
        excluded_before_splitting=len(labeling_result.excluded_df),
    )

    output_paths: dict[str, Path] = {}
    metadata: dict[str, Any] = {}
    if save_outputs:
        logger.info("Persisting Phase 03 artifacts and summary metrics...")
        output_paths, metadata = save_phase03_artifacts(
            labeling_result=labeling_result,
            split_result=split_result,
            label_config=lbl_cfg,
            split_config=spl_cfg,
            project_root=project_root,
            source_metadata=source_meta,
        )

    return Phase03PipelineResult(
        labeling_result=labeling_result,
        split_result=split_result,
        source_validation=source_validation,
        output_paths=output_paths,
        metadata=metadata,
    )


def load_phase03_labeled_data(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
) -> pd.DataFrame:
    """Load the persisted Phase 03 labeled DataFrame for downstream analysis."""
    lbl_cfg = load_label_config(config_path)
    return _load_dataframe(_resolve_path(lbl_cfg.output_path, project_root))


def load_phase03_splits(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load ``(train_df, val_df, test_df)`` generated by Phase 03 for Phases 04-08."""
    spl_cfg = load_splitting_config(config_path)
    split_dir = _resolve_path(spl_cfg.output_dir, project_root)
    train_df = _load_dataframe(split_dir / spl_cfg.train_filename)
    val_df = _load_dataframe(split_dir / spl_cfg.val_filename)
    test_df = _load_dataframe(split_dir / spl_cfg.test_filename)
    return train_df, val_df, test_df
