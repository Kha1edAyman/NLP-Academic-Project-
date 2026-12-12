"""Label engineering and target validation for Amazon Reviews Sentiment Analysis.

This module implements Phase 03 label generation in a deterministic, configurable,
and non-destructive manner:

- Reads centralized target mapping and encoding rules from ``configs/data_config.yaml``.
- Inspects and validates the original ``Score`` column and review ``Text`` quality.
- Enforces explicit, configurable policies for invalid/missing ratings and
  missing/empty review text (raising clear errors or recording structured exclusions).
- Preserves the original ``Score`` column for full traceability.
- Generates both human-readable sentiment names (``sentiment``) and numeric
  model-ready class IDs (``label``).
- Validates the resulting labels and computes dynamic class-distribution summaries.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.loader import DEFAULT_CONFIG_PATH, load_data_config

logger = logging.getLogger(__name__)

DEFAULT_SENTIMENT_MAPPING: dict[int, str] = {
    1: "Negative",
    2: "Negative",
    3: "Neutral",
    4: "Positive",
    5: "Positive",
}

DEFAULT_LABEL_ENCODING: dict[str, int] = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2,
}

VALID_INVALID_SCORE_POLICIES: frozenset[str] = frozenset({"raise", "exclude"})
VALID_EMPTY_TEXT_POLICIES: frozenset[str] = frozenset({"raise", "exclude", "keep"})


def _pct(count: int, total: int, decimals: int = 4) -> float:
    """Compute a percentage safely rounded to ``decimals`` decimal places."""
    if total <= 0:
        return 0.0
    return round((count / total) * 100.0, decimals)


def _is_strict_int(value: Any) -> bool:
    """Return True if ``value`` is an integer (explicitly excluding booleans)."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


@dataclass(frozen=True)
class LabelEngineeringConfig:
    """Centralized, validated configuration for Phase 03 label engineering."""

    source_column: str = "Score"
    target_column: str = "sentiment"
    encoded_target_column: str = "label"
    text_column: str = "Text"
    id_column: str = "Id"
    preserve_source_column: bool = True
    allow_overwrite: bool = False
    invalid_score_policy: str = "raise"
    empty_text_policy: str = "raise"
    sentiment_mapping: dict[int, str] = field(
        default_factory=lambda: dict(DEFAULT_SENTIMENT_MAPPING)
    )
    label_encoding: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_LABEL_ENCODING)
    )
    output_path: str = "DataSet/processed/labeled_reviews.parquet"
    metrics_path: str = "reports/metrics/phase03_label_summary.json"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate configuration types, mapping completeness, and policy values."""
        for attr in (
            "source_column",
            "target_column",
            "encoded_target_column",
            "text_column",
            "id_column",
        ):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Configuration field '{attr}' must be a non-empty string.")

        if len({self.source_column, self.target_column, self.encoded_target_column}) != 3:
            raise ValueError(
                "source_column, target_column, and encoded_target_column must be distinct; "
                f"got ({self.source_column!r}, {self.target_column!r}, {self.encoded_target_column!r})."
            )

        if not self.preserve_source_column:
            raise ValueError(
                "preserve_source_column must be True to maintain original Score traceability."
            )

        if self.invalid_score_policy not in VALID_INVALID_SCORE_POLICIES:
            raise ValueError(
                f"Unsupported invalid_score_policy {self.invalid_score_policy!r}; "
                f"expected one of {sorted(VALID_INVALID_SCORE_POLICIES)}."
            )

        if self.empty_text_policy not in VALID_EMPTY_TEXT_POLICIES:
            raise ValueError(
                f"Unsupported empty_text_policy {self.empty_text_policy!r}; "
                f"expected one of {sorted(VALID_EMPTY_TEXT_POLICIES)}."
            )

        if not isinstance(self.sentiment_mapping, dict) or not self.sentiment_mapping:
            raise ValueError("sentiment_mapping must be a non-empty dictionary.")

        for score_key, sentiment_val in self.sentiment_mapping.items():
            if not _is_strict_int(score_key):
                raise ValueError(
                    f"sentiment_mapping keys must be integers (not bool), got {score_key!r}."
                )
            if not isinstance(sentiment_val, str) or not sentiment_val.strip():
                raise ValueError(
                    f"sentiment_mapping values must be non-empty strings, got {sentiment_val!r}."
                )

        if not isinstance(self.label_encoding, dict) or not self.label_encoding:
            raise ValueError("label_encoding must be a non-empty dictionary.")

        for label_name, label_id in self.label_encoding.items():
            if not isinstance(label_name, str) or not label_name.strip():
                raise ValueError(
                    f"label_encoding keys must be non-empty strings, got {label_name!r}."
                )
            if not _is_strict_int(label_id):
                raise ValueError(
                    f"label_encoding values must be integers (not bool), got {label_id!r}."
                )

        if len(set(self.label_encoding.values())) != len(self.label_encoding):
            raise ValueError("label_encoding integer IDs must be unique.")

        expected_sentiments = set(self.sentiment_mapping.values())
        encoded_sentiments = set(self.label_encoding.keys())
        missing_encodings = expected_sentiments - encoded_sentiments
        if missing_encodings:
            raise ValueError(
                f"label_encoding is missing entries for sentiment(s): {sorted(missing_encodings)}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration into a JSON-friendly dictionary."""
        return {
            "source_column": self.source_column,
            "target_column": self.target_column,
            "encoded_target_column": self.encoded_target_column,
            "text_column": self.text_column,
            "id_column": self.id_column,
            "preserve_source_column": self.preserve_source_column,
            "allow_overwrite": self.allow_overwrite,
            "invalid_score_policy": self.invalid_score_policy,
            "empty_text_policy": self.empty_text_policy,
            "sentiment_mapping": {int(k): str(v) for k, v in sorted(self.sentiment_mapping.items())},
            "label_encoding": {str(k): int(v) for k, v in self.label_encoding.items()},
            "output_path": self.output_path,
            "metrics_path": self.metrics_path,
        }


def load_label_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> LabelEngineeringConfig:
    """Load and validate ``label_engineering`` settings from YAML config."""
    raw_cfg = load_data_config(config_path)
    section = raw_cfg.get("label_engineering")
    if not isinstance(section, dict) or not section:
        raise ValueError(f"Missing 'label_engineering' section in {config_path}.")

    raw_mapping = section.get("sentiment_mapping", DEFAULT_SENTIMENT_MAPPING)
    if not isinstance(raw_mapping, dict):
        raise ValueError("'label_engineering.sentiment_mapping' must be a mapping.")

    parsed_mapping: dict[int, str] = {}
    for k, v in raw_mapping.items():
        if isinstance(k, bool):
            raise ValueError(f"Boolean key {k!r} is invalid in sentiment_mapping.")
        try:
            int_k = int(k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid integer score key {k!r} in sentiment_mapping.") from exc
        if isinstance(k, float) and not k.is_integer():
            raise ValueError(f"Non-integer float key {k!r} is invalid in sentiment_mapping.")
        parsed_mapping[int_k] = v

    raw_encoding = section.get("label_encoding", DEFAULT_LABEL_ENCODING)
    if not isinstance(raw_encoding, dict):
        raise ValueError("'label_engineering.label_encoding' must be a mapping.")
    parsed_encoding: dict[str, int] = {}
    for k, v in raw_encoding.items():
        if isinstance(v, bool):
            raise ValueError(f"Boolean label id {v!r} is invalid in label_encoding.")
        if not isinstance(v, (int, np.integer)):
            raise ValueError(f"Non-integer label id {v!r} in label_encoding.")
        parsed_encoding[str(k)] = int(v)

    return LabelEngineeringConfig(
        source_column=section.get("source_column", "Score"),
        target_column=section.get("target_column", "sentiment"),
        encoded_target_column=section.get("encoded_target_column", "label"),
        text_column=section.get("text_column", "Text"),
        id_column=section.get("id_column", "Id"),
        preserve_source_column=bool(section.get("preserve_source_column", True)),
        allow_overwrite=bool(section.get("allow_overwrite", False)),
        invalid_score_policy=str(section.get("invalid_score_policy", "raise")),
        empty_text_policy=str(section.get("empty_text_policy", "raise")),
        sentiment_mapping=parsed_mapping,
        label_encoding=parsed_encoding,
        output_path=str(section.get("output_path", "DataSet/processed/labeled_reviews.parquet")),
        metrics_path=str(section.get("metrics_path", "reports/metrics/phase03_label_summary.json")),
    )


@dataclass
class ExclusionRecord:
    """Audit record documenting excluded rows and configurability."""

    reason: str
    policy_setting: str
    policy_value: str
    affected_rows: int
    configurable: bool
    original_record_preserved: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize the exclusion record into a plain dictionary."""
        return {
            "reason": self.reason,
            "policy_setting": self.policy_setting,
            "policy_value": self.policy_value,
            "affected_rows": int(self.affected_rows),
            "configurable": bool(self.configurable),
            "original_record_preserved": bool(self.original_record_preserved),
        }


@dataclass
class LabelValidationResult:
    """Structured outcome from label validation checks."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """Return True when no label validation errors exist."""
        return len(self.errors) == 0

    @property
    def has_warnings(self) -> bool:
        """Return True when one or more warnings were recorded."""
        return len(self.warnings) > 0

    @property
    def status(self) -> str:
        """Return PASSED, PASSED_WITH_WARNINGS, or FAILED."""
        if self.errors:
            return "FAILED"
        if self.warnings:
            return "PASSED_WITH_WARNINGS"
        return "PASSED"

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation outcome."""
        return {
            "status": self.status,
            "is_valid": self.is_valid,
            "has_warnings": self.has_warnings,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "stats": self.stats,
        }

    def summary(self) -> str:
        """Return a human-readable validation report."""
        lines = [
            f"Label Validation Status: {self.status}",
            f"Errors ({len(self.errors)}): {self.errors if self.errors else 'None'}",
            f"Warnings ({len(self.warnings)}): {self.warnings if self.warnings else 'None'}",
        ]
        return "\n".join(lines)


@dataclass
class LabelingResult:
    """Complete output of Phase 03 label engineering."""

    df: pd.DataFrame
    excluded_df: pd.DataFrame
    exclusions: list[ExclusionRecord]
    validation: LabelValidationResult
    summary: dict[str, Any]


def _analyze_score_series(
    series: pd.Series,
    valid_scores: set[int],
) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    """Inspect ``Score`` series without mutating it.

    Returns
    -------
    valid_mask : pd.Series (bool)
        True for rows whose score is a valid integer present in ``valid_scores``.
    parsed_scores : pd.Series (Int64)
        Nullable integer series of parsed valid scores (pd.NA where invalid).
    diagnostics : dict[str, Any]
        Detailed counts of missing, boolean/non-numeric, non-integer, and unmapped values.
    """
    n_rows = len(series)
    is_missing = series.isna()
    missing_count = int(is_missing.sum())

    if pd.api.types.is_bool_dtype(series.dtype):
        raise TypeError(
            f"Unexpected boolean dtype '{series.dtype}' for rating column '{series.name}'."
        )
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise TypeError(
            f"Unexpected datetime dtype '{series.dtype}' for rating column '{series.name}'."
        )

    is_bool_entry = pd.Series(False, index=series.index)
    if pd.api.types.is_object_dtype(series.dtype):
        non_null_mask = ~is_missing
        is_bool_entry.loc[non_null_mask] = series.loc[non_null_mask].map(
            lambda v: isinstance(v, (bool, np.bool_))
        )

    candidate = series.where(~(is_missing | is_bool_entry), other=np.nan)
    numeric = pd.to_numeric(candidate, errors="coerce")

    non_numeric_mask = (~is_missing) & (is_bool_entry | numeric.isna())
    numeric_present = numeric.notna()

    is_finite = pd.Series(False, index=series.index)
    if numeric_present.any():
        finite_vals = np.isfinite(numeric.loc[numeric_present].to_numpy(dtype=float))
        is_finite.loc[numeric_present] = finite_vals

    non_finite_mask = numeric_present & (~is_finite)
    non_numeric_or_bool_mask = non_numeric_mask | non_finite_mask

    finite_mask = numeric_present & is_finite
    is_integer = pd.Series(False, index=series.index)
    if finite_mask.any():
        is_integer.loc[finite_mask] = (numeric.loc[finite_mask] % 1) == 0

    non_integer_mask = finite_mask & (~is_integer)
    int_mask = finite_mask & is_integer

    parsed_int = pd.Series(pd.NA, index=series.index, dtype="Int64")
    if int_mask.any():
        parsed_int.loc[int_mask] = numeric.loc[int_mask].astype("int64")

    in_mapping_mask = pd.Series(False, index=series.index)
    if int_mask.any():
        in_mapping_mask.loc[int_mask] = parsed_int.loc[int_mask].isin(valid_scores)

    out_of_mapping_mask = int_mask & (~in_mapping_mask)

    valid_mask = in_mapping_mask.fillna(False)
    valid_vals = parsed_int.loc[valid_mask].astype("int64")
    val_counts = {int(k): int(v) for k, v in valid_vals.value_counts().sort_index().items()}
    val_pcts = {k: _pct(v, n_rows) for k, v in val_counts.items()}

    unexpected_values: list[Any] = []
    invalid_mask = ~valid_mask
    if invalid_mask.any():
        sample_invalid = series.loc[invalid_mask].dropna().unique().tolist()[:10]
        unexpected_values = [
            v.item() if isinstance(v, np.generic) else v for v in sample_invalid
        ]

    diagnostics: dict[str, Any] = {
        "column": str(series.name),
        "dtype": str(series.dtype),
        "total_rows": int(n_rows),
        "valid_score_rows": int(valid_mask.sum()),
        "missing_count": missing_count,
        "non_numeric_or_boolean_count": int(non_numeric_or_bool_mask.sum()),
        "boolean_value_count": int(is_bool_entry.sum()),
        "non_integer_count": int(non_integer_mask.sum()),
        "out_of_mapping_count": int(out_of_mapping_mask.sum()),
        "total_invalid_or_missing_count": int(invalid_mask.sum()),
        "unique_valid_scores": sorted(val_counts.keys()),
        "valid_value_counts": val_counts,
        "valid_value_percentages": val_pcts,
        "unexpected_value_samples": unexpected_values,
    }
    return valid_mask, parsed_int.where(valid_mask, pd.NA), diagnostics


def inspect_score_column(
    df: pd.DataFrame,
    score_col: str = "Score",
    expected_scores: set[int] | None = None,
) -> dict[str, Any]:
    """Perform read-only inspection of the rating column before labeling."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input must be a non-empty pandas DataFrame.")
    if score_col not in df.columns:
        raise ValueError(f"Required rating column '{score_col}' not found in DataFrame.")
    valid_set = expected_scores if expected_scores is not None else set(DEFAULT_SENTIMENT_MAPPING)
    _, _, diagnostics = _analyze_score_series(df[score_col], valid_scores=valid_set)
    return diagnostics


def _analyze_text_usability(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Identify missing, non-string, and blank/whitespace-only review texts."""
    is_missing = series.isna()
    non_null = series.loc[~is_missing]

    is_non_string = pd.Series(False, index=series.index)
    is_blank = pd.Series(False, index=series.index)

    if not non_null.empty:
        inferred = pd.api.types.infer_dtype(non_null, skipna=True)
        if inferred in ("string", "empty"):
            stripped_empty = non_null.str.strip() == ""
            is_blank.loc[non_null.index] = stripped_empty.fillna(False)
        else:
            str_flags = non_null.map(lambda v: isinstance(v, str))
            is_non_string.loc[non_null.index] = ~str_flags
            str_only = non_null.loc[str_flags]
            if not str_only.empty:
                is_blank.loc[str_only.index] = str_only.str.strip() == ""

    unusable = is_missing | is_non_string | is_blank
    stats = {
        "missing_text_count": int(is_missing.sum()),
        "non_string_text_count": int(is_non_string.sum()),
        "blank_text_count": int(is_blank.sum()),
        "total_unusable_text_count": int(unusable.sum()),
    }
    return unusable, stats


def validate_labels(
    df: pd.DataFrame,
    config: LabelEngineeringConfig,
    original_df: pd.DataFrame | None = None,
    exclusions: list[ExclusionRecord] | None = None,
    score_inspection: dict[str, Any] | None = None,
    input_row_count: int | None = None,
) -> LabelValidationResult:
    """Validate generated sentiment labels, encodings, and accounting invariants."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(df, pd.DataFrame) or df.empty:
        errors.append("Labeled DataFrame is empty or not a DataFrame.")
        return LabelValidationResult(errors=errors, warnings=warnings, stats={})

    for col in (config.source_column, config.target_column, config.encoded_target_column):
        if col not in df.columns:
            errors.append(f"Expected column '{col}' is missing from labeled DataFrame.")

    if errors:
        return LabelValidationResult(errors=errors, warnings=warnings, stats={})

    n_retained = len(df)
    src_s = df[config.source_column]
    sent_s = df[config.target_column]
    enc_s = df[config.encoded_target_column]

    if original_df is not None:
        if config.source_column not in original_df.columns:
            errors.append(f"Original source column '{config.source_column}' missing from original_df.")
        elif len(original_df) != n_retained or not src_s.reset_index(drop=True).equals(
            original_df[config.source_column].reset_index(drop=True)
        ):
            errors.append(
                f"Original '{config.source_column}' column values were modified during labeling."
            )

    sent_nulls = int(sent_s.isna().sum())
    enc_nulls = int(enc_s.isna().sum())
    if sent_nulls > 0:
        errors.append(f"Target column '{config.target_column}' has {sent_nulls:,} missing value(s).")
    if enc_nulls > 0:
        errors.append(
            f"Encoded target column '{config.encoded_target_column}' has {enc_nulls:,} missing value(s)."
        )

    allowed_sentiments = set(config.label_encoding.keys())
    observed_sentiments = set(sent_s.dropna().unique().tolist())
    unexpected_sentiments = observed_sentiments - allowed_sentiments
    if unexpected_sentiments:
        errors.append(
            f"Unexpected sentiment value(s) in '{config.target_column}': {sorted(unexpected_sentiments)}."
        )

    allowed_ids = set(config.label_encoding.values())
    observed_ids = set(enc_s.dropna().unique().tolist())
    unexpected_ids = observed_ids - allowed_ids
    if unexpected_ids:
        errors.append(
            f"Unexpected encoded label ID(s) in '{config.encoded_target_column}': {sorted(unexpected_ids)}."
        )

    if not pd.api.types.is_integer_dtype(enc_s.dtype) or pd.api.types.is_bool_dtype(enc_s.dtype):
        errors.append(
            f"Encoded target column '{config.encoded_target_column}' must have integer dtype, "
            f"got '{enc_s.dtype}'."
        )

    # Verify exact 1-to-1 consistency between sentiment string, encoded ID, and source Score
    if not errors:
        expected_enc = sent_s.map(config.label_encoding)
        mismatch_enc = int((expected_enc != enc_s).sum())
        if mismatch_enc > 0:
            errors.append(
                f"Found {mismatch_enc:,} row(s) where '{config.encoded_target_column}' "
                f"does not match '{config.target_column}'."
            )

        expected_sent = pd.to_numeric(src_s, errors="coerce").astype("int64").map(config.sentiment_mapping)
        mismatch_src = int((expected_sent != sent_s).sum())
        if mismatch_src > 0:
            errors.append(
                f"Found {mismatch_src:,} row(s) where '{config.target_column}' "
                f"does not match '{config.source_column}' via sentiment_mapping."
            )

    # Compute dynamic class distribution
    ordered_classes = [
        name for name, _ in sorted(config.label_encoding.items(), key=lambda kv: kv[1])
    ]
    raw_counts = sent_s.value_counts().to_dict()
    class_counts = {cls_name: int(raw_counts.get(cls_name, 0)) for cls_name in ordered_classes}
    count_sum = sum(class_counts.values())
    if count_sum != n_retained:
        errors.append(
            f"Sum of class counts ({count_sum:,}) does not equal retained row count ({n_retained:,})."
        )

    raw_percentages = {
        cls_name: (cnt / n_retained * 100.0) if n_retained > 0 else 0.0
        for cls_name, cnt in class_counts.items()
    }
    class_percentages = {cls_name: round(pct, 4) for cls_name, pct in raw_percentages.items()}
    pct_sum = sum(raw_percentages.values())
    if n_retained > 0 and not np.isclose(pct_sum, 100.0, atol=1e-6):
        errors.append(f"Class percentages sum to {pct_sum:.6f}%, expected 100.0%.")

    for cls_name, cnt in class_counts.items():
        if cnt == 0:
            warnings.append(f"Class '{cls_name}' has 0 observations in the retained dataset.")

    non_zero_counts = [c for c in class_counts.values() if c > 0]
    imbalance_ratio_max_min = (
        round(max(non_zero_counts) / min(non_zero_counts), 4)
        if len(non_zero_counts) >= 2
        else None
    )

    total_excluded = sum(rec.affected_rows for rec in (exclusions or []))
    if input_row_count is not None and (n_retained + total_excluded != input_row_count):
        errors.append(
            f"Row accounting mismatch: retained ({n_retained:,}) + excluded ({total_excluded:,}) "
            f"!= input ({input_row_count:,})."
        )

    score_counts = {
        int(k): int(v)
        for k, v in pd.to_numeric(src_s, errors="coerce").dropna().astype("int64").value_counts().sort_index().items()
    }

    stats: dict[str, Any] = {
        "input_rows": int(input_row_count) if input_row_count is not None else int(n_retained + total_excluded),
        "total_labeled_rows": int(n_retained),
        "excluded_rows": int(total_excluded),
        "class_counts": class_counts,
        "class_percentages": class_percentages,
        "percentage_sum": round(pct_sum, 6),
        "encoded_label_counts": {
            int(config.label_encoding[name]): cnt for name, cnt in class_counts.items()
        },
        "source_score_counts": score_counts,
        "imbalance_ratio_max_to_min": imbalance_ratio_max_min,
        "missing_score_count": (
            int(score_inspection["missing_count"]) if score_inspection else 0
        ),
        "invalid_score_count": (
            int(score_inspection["total_invalid_or_missing_count"] - score_inspection["missing_count"])
            if score_inspection
            else 0
        ),
        "exclusions": [rec.to_dict() for rec in (exclusions or [])],
    }

    return LabelValidationResult(errors=errors, warnings=warnings, stats=stats)


def apply_label_engineering(
    df: pd.DataFrame,
    config: LabelEngineeringConfig | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> LabelingResult:
    """Apply Phase 03 label engineering without mutating the input DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing at least ``source_column`` and ``text_column``.
    config : LabelEngineeringConfig | None, optional
        Explicit label engineering configuration. When omitted, loaded from ``config_path``.
    config_path : str | Path, optional
        Path to ``data_config.yaml`` used when ``config`` is ``None``.
    """
    cfg = config if config is not None else load_label_config(config_path)
    cfg.validate()

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Cannot engineer labels on an empty DataFrame.")
    if df.columns.duplicated().any():
        dup_cols = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names detected in input DataFrame: {dup_cols}.")

    missing_cols = [c for c in (cfg.source_column, cfg.text_column) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s) for label engineering: {missing_cols}.")

    if not cfg.allow_overwrite:
        conflicts = [
            c for c in (cfg.target_column, cfg.encoded_target_column) if c in df.columns
        ]
        if conflicts:
            raise ValueError(
                f"Target column(s) already exist in DataFrame: {conflicts}. "
                "Set allow_overwrite=True if overwriting is intentional."
            )

    n_input = len(df)
    valid_score_set = set(cfg.sentiment_mapping.keys())
    valid_score_mask, parsed_scores, score_diag = _analyze_score_series(
        df[cfg.source_column], valid_scores=valid_score_set
    )

    # Reject completely broken Score column types regardless of exclusion policy
    if score_diag["boolean_value_count"] > 0 and cfg.invalid_score_policy == "raise":
        raise ValueError(
            f"Column '{cfg.source_column}' contains {score_diag['boolean_value_count']:,} "
            "boolean value(s), which are invalid ratings."
        )
    if score_diag["valid_score_rows"] == 0:
        raise ValueError(
            f"Column '{cfg.source_column}' contains 0 valid ratings matching "
            f"{sorted(valid_score_set)} (dtype={score_diag['dtype']}, "
            f"samples={score_diag['unexpected_value_samples']})."
        )

    exclusions: list[ExclusionRecord] = []
    invalid_score_mask = ~valid_score_mask
    if invalid_score_mask.any():
        n_bad_score = int(invalid_score_mask.sum())
        if cfg.invalid_score_policy == "raise":
            raise ValueError(
                f"Column '{cfg.source_column}' contains {n_bad_score:,} missing or invalid "
                f"rating(s): missing={score_diag['missing_count']:,}, "
                f"non_numeric_or_bool={score_diag['non_numeric_or_boolean_count']:,}, "
                f"non_integer={score_diag['non_integer_count']:,}, "
                f"out_of_mapping={score_diag['out_of_mapping_count']:,}, "
                f"samples={score_diag['unexpected_value_samples']}."
            )
        logger.warning(
            "Excluding %d row(s) due to invalid/missing '%s' (invalid_score_policy='exclude').",
            n_bad_score,
            cfg.source_column,
        )
        exclusions.append(
            ExclusionRecord(
                reason=f"Missing or invalid rating in '{cfg.source_column}'",
                policy_setting="invalid_score_policy",
                policy_value=cfg.invalid_score_policy,
                affected_rows=n_bad_score,
                configurable=True,
                original_record_preserved=True,
            )
        )

    unusable_text_mask, text_diag = _analyze_text_usability(df[cfg.text_column])
    # Evaluate text exclusions only among rows not already excluded by invalid score
    remaining_unusable_text_mask = unusable_text_mask & valid_score_mask
    if unusable_text_mask.any():
        if cfg.empty_text_policy == "raise":
            raise ValueError(
                f"Column '{cfg.text_column}' contains {text_diag['total_unusable_text_count']:,} "
                f"missing/empty/non-string value(s): missing={text_diag['missing_text_count']:,}, "
                f"blank={text_diag['blank_text_count']:,}, "
                f"non_string={text_diag['non_string_text_count']:,}."
            )
        if cfg.empty_text_policy == "exclude" and remaining_unusable_text_mask.any():
            n_bad_text = int(remaining_unusable_text_mask.sum())
            logger.warning(
                "Excluding %d row(s) due to missing/empty '%s' (empty_text_policy='exclude').",
                n_bad_text,
                cfg.text_column,
            )
            exclusions.append(
                ExclusionRecord(
                    reason=f"Missing, blank, or non-string text in '{cfg.text_column}'",
                    policy_setting="empty_text_policy",
                    policy_value=cfg.empty_text_policy,
                    affected_rows=n_bad_text,
                    configurable=True,
                    original_record_preserved=True,
                )
            )

    if cfg.empty_text_policy == "exclude":
        retained_mask = valid_score_mask & (~unusable_text_mask)
    else:
        retained_mask = valid_score_mask

    if not retained_mask.any():
        raise ValueError("No eligible rows remain after applying label engineering policies.")

    retained_df = df.loc[retained_mask].copy()
    excluded_df = df.loc[~retained_mask].copy()

    # Map validated integer scores without modifying the preserved source Score column
    score_keys = parsed_scores.loc[retained_mask].astype("int64")
    retained_df[cfg.target_column] = score_keys.map(cfg.sentiment_mapping)
    retained_df[cfg.encoded_target_column] = (
        retained_df[cfg.target_column].map(cfg.label_encoding).astype("int64")
    )

    # Report duplicate record counts transparently (never silently discarded here)
    exact_dup_count = int(retained_df.duplicated(keep="first").sum())
    non_id_cols = [
        c
        for c in retained_df.columns
        if c not in {cfg.id_column, cfg.target_column, cfg.encoded_target_column}
    ]
    non_id_dup_count = int(retained_df.duplicated(subset=non_id_cols, keep="first").sum()) if non_id_cols else 0
    raw_text_dup_count = int(retained_df[cfg.text_column].dropna().duplicated(keep="first").sum())

    validation = validate_labels(
        df=retained_df,
        config=cfg,
        original_df=df.loc[retained_mask],
        exclusions=exclusions,
        score_inspection=score_diag,
        input_row_count=n_input,
    )
    if not validation.is_valid:
        raise ValueError(f"Label validation failed:\n{validation.summary()}")

    # Cross-tabulate Score -> Sentiment dynamically
    crosstab = pd.crosstab(score_keys, retained_df[cfg.target_column])
    score_to_sentiment_counts = {
        int(score_val): {str(sent_col): int(crosstab.loc[score_val, sent_col]) for sent_col in crosstab.columns}
        for score_val in crosstab.index
    }

    summary: dict[str, Any] = {
        "config": cfg.to_dict(),
        "score_inspection": score_diag,
        "text_inspection": text_diag,
        "duplicate_observations": {
            "exact_duplicate_rows": exact_dup_count,
            "duplicate_excluding_id_rows": non_id_dup_count,
            "duplicate_raw_text_rows": raw_text_dup_count,
            "note": (
                "Duplicates are intentionally preserved during Phase 03 labeling and "
                "handled via group-aware splitting to prevent train/val/test leakage."
            ),
        },
        "label_validation": validation.to_dict(),
        "score_to_sentiment_crosstab": score_to_sentiment_counts,
        "retained_shape": [int(retained_df.shape[0]), int(retained_df.shape[1])],
        "excluded_row_count": int(len(excluded_df)),
    }

    return LabelingResult(
        df=retained_df,
        excluded_df=excluded_df,
        exclusions=exclusions,
        validation=validation,
        summary=summary,
    )
