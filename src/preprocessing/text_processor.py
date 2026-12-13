"""End-to-end orchestration, validation, and artifact I/O for Phase 04.

Phase 04 (Text Preprocessing & Feature Engineering) consumes the leakage-safe
Phase 03 splits via ``src.data.phase03_pipeline.load_phase03_splits()`` without
modifying any Phase 03 files on disk:

1. Applies deterministic, configurable text cleaning (``src.preprocessing.cleaning``)
   to produce ``cleaned_text`` while preserving the raw ``Text`` column untouched.
2. Runs configurable tokenization (``src.preprocessing.tokenizer``) to compute
   token counts, token-length distributions, and cross-split OOV diagnostics.
3. Fits TF-IDF strictly on the training split and transforms validation and test
   splits using ``transform()`` only (``src.features.vectorizer``).
4. Verifies row-count matching, label alignment, raw-text preservation, sparse CSR
   integrity, and zero cross-split vocabulary leakage.
5. Persists cleaned split Parquets, CSR ``.npz`` matrices, ``.npy`` label arrays,
   reloadable ``tfidf_vectorizer.joblib``, metadata, and metrics JSONs.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.loader import DEFAULT_CONFIG_PATH, PROJECT_ROOT, compute_file_sha256, load_data_config
from src.data.phase03_pipeline import load_phase03_splits
from src.data.splitting import load_splitting_config
from src.features.vectorizer import (
    TfidfConfig,
    TfidfFeatureExtractor,
    load_sparse_matrix,
    load_tfidf_config,
    load_vectorizer,
    save_sparse_matrix,
    save_vectorizer,
    validate_tfidf_outputs,
)
from src.preprocessing.cleaning import (
    TextCleaningConfig,
    clean_dataframe,
    load_cleaning_config,
)
from src.preprocessing.tokenizer import (
    ConfigurableTokenizer,
    TokenizerConfig,
    load_tokenizer_config,
    summarize_texts_tokens,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Phase04Config:
    """Centralized, validated configuration for Phase 04 orchestration."""

    cleaning: TextCleaningConfig = field(default_factory=TextCleaningConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    tfidf: TfidfConfig = field(default_factory=TfidfConfig)
    id_column: str = "Id"
    target_column: str = "sentiment"
    encoded_target_column: str = "label"
    score_column: str = "Score"
    group_column: str = "text_group_id"
    output_dir: str = "DataSet/processed/phase04"
    train_cleaned_filename: str = "train_cleaned.parquet"
    val_cleaned_filename: str = "val_cleaned.parquet"
    test_cleaned_filename: str = "test_cleaned.parquet"
    train_tfidf_filename: str = "X_train_tfidf.npz"
    val_tfidf_filename: str = "X_val_tfidf.npz"
    test_tfidf_filename: str = "X_test_tfidf.npz"
    y_train_filename: str = "y_train.npy"
    y_val_filename: str = "y_val.npy"
    y_test_filename: str = "y_test.npy"
    vectorizer_filename: str = "tfidf_vectorizer.joblib"
    metadata_filename: str = "phase04_metadata.json"
    metrics_path: str = "reports/metrics/phase04_preprocessing_summary.json"
    compute_token_stats: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate Phase 04 pipeline settings."""
        self.cleaning.validate()
        self.tokenizer.validate()
        self.tfidf.validate()
        for attr in ("id_column", "target_column", "encoded_target_column", "score_column", "output_dir"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Phase04Config field '{attr}' must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize full Phase 04 configuration."""
        return {
            "cleaning": self.cleaning.to_dict(),
            "tokenizer": self.tokenizer.to_dict(),
            "tfidf": self.tfidf.to_dict(),
            "id_column": self.id_column,
            "target_column": self.target_column,
            "encoded_target_column": self.encoded_target_column,
            "score_column": self.score_column,
            "group_column": self.group_column,
            "output_dir": self.output_dir,
            "train_cleaned_filename": self.train_cleaned_filename,
            "val_cleaned_filename": self.val_cleaned_filename,
            "test_cleaned_filename": self.test_cleaned_filename,
            "train_tfidf_filename": self.train_tfidf_filename,
            "val_tfidf_filename": self.val_tfidf_filename,
            "test_tfidf_filename": self.test_tfidf_filename,
            "y_train_filename": self.y_train_filename,
            "y_val_filename": self.y_val_filename,
            "y_test_filename": self.y_test_filename,
            "vectorizer_filename": self.vectorizer_filename,
            "metadata_filename": self.metadata_filename,
            "metrics_path": self.metrics_path,
            "compute_token_stats": bool(self.compute_token_stats),
        }


@dataclass
class Phase04PipelineResult:
    """Container for all outputs produced by :func:`run_phase04_pipeline`."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: sp.csr_matrix
    X_val: sp.csr_matrix
    X_test: sp.csr_matrix
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    extractor: TfidfFeatureExtractor
    validation: dict[str, Any]
    summary: dict[str, Any]
    output_paths: dict[str, Path]
    metadata: dict[str, Any]


def _resolve_path(path_str: str | Path, project_root: Path) -> Path:
    """Resolve a potentially relative path against ``project_root``."""
    p = Path(path_str)
    return p if p.is_absolute() else (project_root / p)


def load_phase04_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> Phase04Config:
    """Load and validate full Phase 04 configuration from ``configs/data_config.yaml``."""
    raw_cfg = load_data_config(config_path)
    pre_cfg = raw_cfg.get("preprocessing", {}) or {}
    fe_cfg = raw_cfg.get("feature_engineering", {}) or {}

    cleaning_cfg = load_cleaning_config(config_path)
    tokenizer_cfg = load_tokenizer_config(config_path)
    tfidf_cfg = load_tfidf_config(config_path)

    return Phase04Config(
        cleaning=cleaning_cfg,
        tokenizer=tokenizer_cfg,
        tfidf=tfidf_cfg,
        id_column=str(pre_cfg.get("id_column", "Id")),
        target_column=str(pre_cfg.get("target_column", "sentiment")),
        encoded_target_column=str(pre_cfg.get("encoded_target_column", "label")),
        score_column=str(pre_cfg.get("score_column", "Score")),
        group_column=str(pre_cfg.get("group_column", "text_group_id")),
        output_dir=str(fe_cfg.get("output_dir", "DataSet/processed/phase04")),
        train_cleaned_filename=str(pre_cfg.get("train_cleaned_filename", "train_cleaned.parquet")),
        val_cleaned_filename=str(pre_cfg.get("val_cleaned_filename", "val_cleaned.parquet")),
        test_cleaned_filename=str(pre_cfg.get("test_cleaned_filename", "test_cleaned.parquet")),
        train_tfidf_filename=str(fe_cfg.get("train_tfidf_filename", "X_train_tfidf.npz")),
        val_tfidf_filename=str(fe_cfg.get("val_tfidf_filename", "X_val_tfidf.npz")),
        test_tfidf_filename=str(fe_cfg.get("test_tfidf_filename", "X_test_tfidf.npz")),
        y_train_filename=str(fe_cfg.get("y_train_filename", "y_train.npy")),
        y_val_filename=str(fe_cfg.get("y_val_filename", "y_val.npy")),
        y_test_filename=str(fe_cfg.get("y_test_filename", "y_test.npy")),
        vectorizer_filename=str(fe_cfg.get("vectorizer_filename", "tfidf_vectorizer.joblib")),
        metadata_filename=str(fe_cfg.get("metadata_filename", "phase04_metadata.json")),
        metrics_path=str(
            fe_cfg.get("metrics_path", "reports/metrics/phase04_preprocessing_summary.json")
        ),
        compute_token_stats=bool(pre_cfg.get("compute_token_stats", True)),
    )


def _validate_input_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Phase04Config,
) -> None:
    """Validate structural integrity and cross-split disjointness of Phase 03 inputs."""
    required = {
        cfg.cleaning.source_column,
        cfg.id_column,
        cfg.encoded_target_column,
    }
    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, sdf in splits.items():
        if not isinstance(sdf, pd.DataFrame):
            raise TypeError(f"{name}_df must be a pandas DataFrame, got {type(sdf).__name__}.")
        if len(sdf) == 0:
            raise ValueError(f"{name}_df is empty; Phase 04 requires non-empty splits.")
        missing = sorted(required - set(sdf.columns))
        if missing:
            raise ValueError(f"{name}_df is missing required column(s): {missing}.")
        if sdf[cfg.encoded_target_column].isna().any():
            raise ValueError(f"{name}_df contains missing values in '{cfg.encoded_target_column}'.")

    tr_ids = set(train_df[cfg.id_column].tolist())
    va_ids = set(val_df[cfg.id_column].tolist())
    te_ids = set(test_df[cfg.id_column].tolist())
    if (tr_ids & va_ids) or (tr_ids & te_ids) or (va_ids & te_ids):
        raise ValueError("Input splits contain overlapping IDs across train/val/test.")

    if all(cfg.group_column in sdf.columns for sdf in splits.values()):
        tr_grps = set(train_df[cfg.group_column].tolist())
        va_grps = set(val_df[cfg.group_column].tolist())
        te_grps = set(test_df[cfg.group_column].tolist())
        if (tr_grps & va_grps) or (tr_grps & te_grps) or (va_grps & te_grps):
            raise ValueError(
                f"Input splits contain overlapping '{cfg.group_column}' values across train/val/test."
            )


def _series_exact_equal(a: pd.Series, b: pd.Series) -> bool:
    """Compare two Series elementwise positionally, treating None/NaN/pd.NA safely."""
    if len(a) != len(b):
        return False
    vals_a = a.tolist()
    vals_b = b.tolist()
    for va, vb in zip(vals_a, vals_b):
        na_a = va is None or va is pd.NA or (isinstance(va, (float, np.floating)) and np.isnan(va))
        na_b = vb is None or vb is pd.NA or (isinstance(vb, (float, np.floating)) and np.isnan(vb))
        if na_a or na_b:
            if na_a and na_b:
                continue
            return False
        if va == vb:
            continue
        return False
    return True


def _validate_phase04_consistency(
    orig_splits: dict[str, pd.DataFrame],
    cleaned_splits: dict[str, pd.DataFrame],
    matrices: dict[str, sp.csr_matrix],
    labels: dict[str, np.ndarray],
    extractor: TfidfFeatureExtractor,
    cfg: Phase04Config,
) -> dict[str, Any]:
    """Verify raw text preservation, row counts, label alignment, and TF-IDF invariants."""
    errors: list[str] = []
    checks: dict[str, Any] = {}

    raw_col = cfg.cleaning.source_column
    clean_col = cfg.cleaning.output_column
    id_col = cfg.id_column
    label_col = cfg.encoded_target_column

    for name in ("train", "val", "test"):
        orig_df = orig_splits[name]
        cln_df = cleaned_splits[name]
        mat = matrices[name]
        y_arr = labels[name]

        row_match = len(orig_df) == len(cln_df) == mat.shape[0] == len(y_arr)
        checks[f"{name}_row_count_match"] = bool(row_match)
        if not row_match:
            errors.append(
                f"{name} row mismatch: orig={len(orig_df)}, cleaned={len(cln_df)}, "
                f"tfidf={mat.shape[0]}, y={len(y_arr)}."
            )

        raw_preserved = _series_exact_equal(orig_df[raw_col], cln_df[raw_col])
        checks[f"{name}_raw_text_preserved"] = bool(raw_preserved)
        if not raw_preserved:
            errors.append(f"{name} raw '{raw_col}' column was altered.")

        cleaned_present = clean_col in cln_df.columns
        checks[f"{name}_cleaned_column_present"] = bool(cleaned_present)
        if not cleaned_present:
            errors.append(f"{name} missing cleaned column '{clean_col}'.")

        id_aligned = _series_exact_equal(orig_df[id_col], cln_df[id_col])
        label_aligned = np.array_equal(
            orig_df[label_col].to_numpy(dtype=np.int64),
            y_arr,
        ) and np.array_equal(
            cln_df[label_col].to_numpy(dtype=np.int64),
            y_arr,
        )
        checks[f"{name}_id_aligned"] = bool(id_aligned)
        checks[f"{name}_label_aligned"] = bool(label_aligned)
        if not id_aligned:
            errors.append(f"{name} ID alignment broken between input and cleaned DataFrame.")
        if not label_aligned:
            errors.append(f"{name} label alignment broken across input/cleaned/numpy arrays.")

    vec = extractor._require_fitted()
    tfidf_val = validate_tfidf_outputs(
        X_train=matrices["train"],
        X_val=matrices["val"],
        X_test=matrices["test"],
        vectorizer=vec,
        expected_train_rows=len(orig_splits["train"]),
        expected_val_rows=len(orig_splits["val"]),
        expected_test_rows=len(orig_splits["test"]),
    )
    if not tfidf_val["is_valid"]:
        errors.extend(tfidf_val["errors"])

    is_valid = len(errors) == 0
    return {
        "is_valid": is_valid,
        "status": "PASSED" if is_valid else "FAILED",
        "errors": errors,
        "checks": checks,
        "tfidf_validation": tfidf_val,
    }


def _collect_phase03_hashes(
    config_path: str | Path,
    project_root: Path,
) -> dict[str, str]:
    """Compute current SHA-256 hashes of Phase 03 split artifacts on disk if present."""
    spl_cfg = load_splitting_config(config_path)
    split_dir = _resolve_path(spl_cfg.output_dir, project_root)
    paths = {
        "train": split_dir / spl_cfg.train_filename,
        "val": split_dir / spl_cfg.val_filename,
        "test": split_dir / spl_cfg.test_filename,
        "metadata": split_dir / spl_cfg.metadata_filename,
    }
    hashes: dict[str, str] = {}
    for key, p in paths.items():
        if p.exists():
            hashes[key] = compute_file_sha256(p)
    return hashes


def save_phase04_artifacts(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: sp.csr_matrix,
    X_val: sp.csr_matrix,
    X_test: sp.csr_matrix,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    extractor: TfidfFeatureExtractor,
    summary: dict[str, Any],
    cfg: Phase04Config,
    project_root: Path = PROJECT_ROOT,
    phase03_hashes: dict[str, str] | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Persist Phase 04 cleaned splits, sparse TF-IDF matrices, labels, vectorizer, and metadata."""
    out_dir = _resolve_path(cfg.output_dir, project_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cleaned_path = out_dir / cfg.train_cleaned_filename
    val_cleaned_path = out_dir / cfg.val_cleaned_filename
    test_cleaned_path = out_dir / cfg.test_cleaned_filename

    train_df.to_parquet(train_cleaned_path, index=False)
    val_df.to_parquet(val_cleaned_path, index=False)
    test_df.to_parquet(test_cleaned_path, index=False)

    X_train_path = save_sparse_matrix(X_train, out_dir / cfg.train_tfidf_filename)
    X_val_path = save_sparse_matrix(X_val, out_dir / cfg.val_tfidf_filename)
    X_test_path = save_sparse_matrix(X_test, out_dir / cfg.test_tfidf_filename)

    y_train_path = out_dir / cfg.y_train_filename
    y_val_path = out_dir / cfg.y_val_filename
    y_test_path = out_dir / cfg.y_test_filename
    np.save(y_train_path, y_train)
    np.save(y_val_path, y_val)
    np.save(y_test_path, y_test)

    vectorizer_path = save_vectorizer(extractor._require_fitted(), out_dir / cfg.vectorizer_filename)

    metrics_path = _resolve_path(cfg.metrics_path, project_root)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    output_paths: dict[str, Path] = {
        "train_cleaned": train_cleaned_path,
        "val_cleaned": val_cleaned_path,
        "test_cleaned": test_cleaned_path,
        "X_train_tfidf": X_train_path,
        "X_val_tfidf": X_val_path,
        "X_test_tfidf": X_test_path,
        "y_train": y_train_path,
        "y_val": y_val_path,
        "y_test": y_test_path,
        "tfidf_vectorizer": vectorizer_path,
        "preprocessing_metrics": metrics_path,
    }

    artifact_hashes = {key: compute_file_sha256(p) for key, p in output_paths.items()}
    artifact_sizes_bytes = {key: int(p.stat().st_size) for key, p in output_paths.items()}

    metadata: dict[str, Any] = {
        "phase": "Phase 04 — Text Preprocessing & Feature Engineering",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase03_input_sha256": phase03_hashes or {},
        "config": cfg.to_dict(),
        "dimensions": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "cleaned_columns": list(train_df.columns),
            "X_train_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
            "X_val_shape": [int(X_val.shape[0]), int(X_val.shape[1])],
            "X_test_shape": [int(X_test.shape[0]), int(X_test.shape[1])],
            "vocabulary_size": int(extractor.vocabulary_size),
            "sparse_format": "csr_matrix",
            "sparse_dtype": str(X_train.dtype),
        },
        "artifact_sha256": artifact_hashes,
        "artifact_sizes_bytes": artifact_sizes_bytes,
        "validation": summary["validation"],
    }

    metadata_path = out_dir / cfg.metadata_filename
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    output_paths["metadata"] = metadata_path

    return output_paths, metadata


def run_phase04_pipeline(
    train_df: pd.DataFrame | None = None,
    val_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
    phase04_config: Phase04Config | None = None,
    save_outputs: bool = True,
) -> Phase04PipelineResult:
    """Execute the complete leakage-safe Phase 04 preprocessing & TF-IDF pipeline."""
    cfg = phase04_config if phase04_config is not None else load_phase04_config(config_path)
    cfg.validate()

    supplied = [train_df is not None, val_df is not None, test_df is not None]
    if any(supplied) and not all(supplied):
        raise ValueError("Provide either all three of (train_df, val_df, test_df) or none of them.")

    phase03_hashes_before: dict[str, str] = {}
    loaded_from_disk = not all(supplied)
    if loaded_from_disk:
        logger.info("Loading Phase 03 splits via src.data.phase03_pipeline.load_phase03_splits()...")
        phase03_hashes_before = _collect_phase03_hashes(config_path, project_root)
        tr_in, va_in, te_in = load_phase03_splits(
            config_path=config_path,
            project_root=project_root,
        )
    else:
        assert train_df is not None and val_df is not None and test_df is not None
        tr_in, va_in, te_in = train_df, val_df, test_df

    _validate_input_splits(tr_in, va_in, te_in, cfg)

    logger.info("Cleaning review text deterministically (preserving raw '%s')...", cfg.cleaning.source_column)
    tr_clean_res = clean_dataframe(tr_in, config=cfg.cleaning)
    va_clean_res = clean_dataframe(va_in, config=cfg.cleaning)
    te_clean_res = clean_dataframe(te_in, config=cfg.cleaning)

    tr_cleaned = tr_clean_res.df
    va_cleaned = va_clean_res.df
    te_cleaned = te_clean_res.df

    token_summary: dict[str, Any] = {}
    if cfg.compute_token_stats:
        logger.info("Tokenizing cleaned splits (streaming) and computing token statistics...")
        tokenizer = ConfigurableTokenizer(cfg.tokenizer)
        clean_col = cfg.cleaning.output_column

        tr_counts, tr_stats, train_vocab, _ = summarize_texts_tokens(
            tr_cleaned[clean_col].tolist(),
            tokenizer=tokenizer,
            reference_vocab=None,
            collect_vocab=True,
        )
        assert train_vocab is not None
        va_counts, va_stats, _, val_oov = summarize_texts_tokens(
            va_cleaned[clean_col].tolist(),
            tokenizer=tokenizer,
            reference_vocab=train_vocab,
            collect_vocab=False,
        )
        te_counts, te_stats, _, test_oov = summarize_texts_tokens(
            te_cleaned[clean_col].tolist(),
            tokenizer=tokenizer,
            reference_vocab=train_vocab,
            collect_vocab=False,
        )

        tr_cleaned["token_count"] = tr_counts
        va_cleaned["token_count"] = va_counts
        te_cleaned["token_count"] = te_counts

        val_total = int(va_stats["total_tokens"])
        test_total = int(te_stats["total_tokens"])
        token_summary = {
            "train": tr_stats,
            "val": va_stats,
            "test": te_stats,
            "oov_vs_train": {
                "train_unique_token_count": int(len(train_vocab)),
                "val_oov_token_count": int(val_oov),
                "val_oov_token_pct": round((val_oov / val_total) * 100.0, 4) if val_total else 0.0,
                "test_oov_token_count": int(test_oov),
                "test_oov_token_pct": round((test_oov / test_total) * 100.0, 4) if test_total else 0.0,
            },
        }
        del train_vocab

    logger.info("Fitting TF-IDF strictly on training split and transforming val/test...")
    extractor = TfidfFeatureExtractor(config=cfg.tfidf, tokenizer_config=cfg.tokenizer)
    clean_col = cfg.cleaning.output_column
    X_train = extractor.fit_transform(tr_cleaned[clean_col].tolist())
    X_val = extractor.transform(va_cleaned[clean_col].tolist())
    X_test = extractor.transform(te_cleaned[clean_col].tolist())

    label_col = cfg.encoded_target_column
    y_train = tr_cleaned[label_col].to_numpy(dtype=np.int64)
    y_val = va_cleaned[label_col].to_numpy(dtype=np.int64)
    y_test = te_cleaned[label_col].to_numpy(dtype=np.int64)

    validation = _validate_phase04_consistency(
        orig_splits={"train": tr_in, "val": va_in, "test": te_in},
        cleaned_splits={"train": tr_cleaned, "val": va_cleaned, "test": te_cleaned},
        matrices={"train": X_train, "val": X_val, "test": X_test},
        labels={"train": y_train, "val": y_val, "test": y_test},
        extractor=extractor,
        cfg=cfg,
    )
    if not validation["is_valid"]:
        raise ValueError(f"Phase 04 validation failed: {validation['errors']}")

    summary: dict[str, Any] = {
        "config": cfg.to_dict(),
        "input_rows": {
            "train": int(len(tr_in)),
            "val": int(len(va_in)),
            "test": int(len(te_in)),
            "total": int(len(tr_in) + len(va_in) + len(te_in)),
        },
        "output_rows": {
            "train": int(len(tr_cleaned)),
            "val": int(len(va_cleaned)),
            "test": int(len(te_cleaned)),
            "total": int(len(tr_cleaned) + len(va_cleaned) + len(te_cleaned)),
        },
        "cleaning_stats": {
            "train": tr_clean_res.stats,
            "val": va_clean_res.stats,
            "test": te_clean_res.stats,
        },
        "token_stats": token_summary,
        "tfidf_summary": {
            "fitted_on": "train_only",
            "fit_doc_count": int(extractor.fit_doc_count_),
            "vocabulary_size": int(extractor.vocabulary_size),
            "validation_transform_only": True,
            "test_transform_only": True,
            "splits": validation["tfidf_validation"]["splits"],
            "zero_train_support_terms": validation["tfidf_validation"]["zero_train_support_terms"],
        },
        "validation": {
            "is_valid": validation["is_valid"],
            "status": validation["status"],
            "errors": validation["errors"],
            "checks": validation["checks"],
        },
    }

    output_paths: dict[str, Path] = {}
    metadata: dict[str, Any] = {}
    if save_outputs:
        logger.info("Saving Phase 04 artifacts...")
        output_paths, metadata = save_phase04_artifacts(
            train_df=tr_cleaned,
            val_df=va_cleaned,
            test_df=te_cleaned,
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            extractor=extractor,
            summary=summary,
            cfg=cfg,
            project_root=project_root,
            phase03_hashes=phase03_hashes_before,
        )
        if loaded_from_disk and phase03_hashes_before:
            phase03_hashes_after = _collect_phase03_hashes(config_path, project_root)
            if phase03_hashes_before != phase03_hashes_after:
                raise RuntimeError(
                    "CRITICAL: Original Phase 03 split artifacts changed during Phase 04 execution!"
                )

    return Phase04PipelineResult(
        train_df=tr_cleaned,
        val_df=va_cleaned,
        test_df=te_cleaned,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        extractor=extractor,
        validation=validation,
        summary=summary,
        output_paths=output_paths,
        metadata=metadata,
    )


def load_phase04_cleaned_splits(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load persisted Phase 04 cleaned DataFrames ``(train_df, val_df, test_df)``."""
    cfg = load_phase04_config(config_path)
    out_dir = _resolve_path(cfg.output_dir, project_root)
    paths = [
        out_dir / cfg.train_cleaned_filename,
        out_dir / cfg.val_cleaned_filename,
        out_dir / cfg.test_cleaned_filename,
    ]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(
                f"Phase 04 cleaned split not found at {p}. "
                "Run 'python scripts/run_phase04.py' first."
            )
    return tuple(pd.read_parquet(p) for p in paths)  # type: ignore[return-value]


def load_phase04_tfidf_data(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
) -> tuple[
    sp.csr_matrix,
    sp.csr_matrix,
    sp.csr_matrix,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    TfidfVectorizer,
]:
    """Load Phase 04 sparse TF-IDF matrices, labels, and fitted vectorizer for Phase 05+."""
    cfg = load_phase04_config(config_path)
    out_dir = _resolve_path(cfg.output_dir, project_root)

    X_train = load_sparse_matrix(out_dir / cfg.train_tfidf_filename)
    X_val = load_sparse_matrix(out_dir / cfg.val_tfidf_filename)
    X_test = load_sparse_matrix(out_dir / cfg.test_tfidf_filename)

    y_train = np.load(out_dir / cfg.y_train_filename)
    y_val = np.load(out_dir / cfg.y_val_filename)
    y_test = np.load(out_dir / cfg.y_test_filename)

    vectorizer = load_vectorizer(out_dir / cfg.vectorizer_filename)
    return X_train, X_val, X_test, y_train, y_val, y_test, vectorizer


def load_phase04_metadata(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Load persisted ``phase04_metadata.json``."""
    cfg = load_phase04_config(config_path)
    meta_path = _resolve_path(cfg.output_dir, project_root) / cfg.metadata_filename
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Phase 04 metadata not found at {meta_path}. Run 'python scripts/run_phase04.py' first."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))
