"""Reusable data validation module for the Amazon Reviews dataset.

This module inspects dataset structure, schema, missing/blank values, duplicates,
identifier integrity, rating (`Score`) validity, helpfulness constraints, and
timestamp sanity without mutating the input DataFrame.

Validation findings are separated into three tiers:
- ``errors``: Structural or hard domain-constraint failures.
- ``warnings``: Potential data quality issues requiring investigation or
  downstream handling.
- ``stats``: Structured informational statistics suitable for reporting and
  notebook visualization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data.loader import DEFAULT_CONFIG_PATH, load_data_config

DEFAULT_REQUIRED_COLUMNS: tuple[str, ...] = (
    "Id",
    "ProductId",
    "UserId",
    "ProfileName",
    "HelpfulnessNumerator",
    "HelpfulnessDenominator",
    "Score",
    "Time",
    "Summary",
    "Text",
)

DEFAULT_TEXT_COLUMNS: tuple[str, ...] = (
    "ProductId",
    "UserId",
    "ProfileName",
    "Summary",
    "Text",
)

DEFAULT_NON_NEGATIVE_COLUMNS: tuple[str, ...] = (
    "Id",
    "HelpfulnessNumerator",
    "HelpfulnessDenominator",
    "Score",
    "Time",
)


@dataclass
class ValidationResult:
    """Container for dataset validation outcomes."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """Return True when no hard validation errors were detected."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the validation outcome into a plain dictionary."""
        return {
            "is_valid": self.is_valid,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "stats": self.stats,
        }

    def summary(self) -> str:
        """Return a human-readable multi-line validation summary."""
        status = "PASSED (no errors)" if self.is_valid else f"FAILED ({len(self.errors)} error(s))"
        lines = [
            f"Validation Status: {status}",
            f"Errors ({len(self.errors)}):",
        ]
        if self.errors:
            lines.extend(f"  - [ERROR] {msg}" for msg in self.errors)
        else:
            lines.append("  - None")

        lines.append(f"Warnings ({len(self.warnings)}):")
        if self.warnings:
            lines.extend(f"  - [WARNING] {msg}" for msg in self.warnings)
        else:
            lines.append("  - None")

        structure = self.stats.get("structure")
        if structure:
            lines.append(
                f"Shape: {structure['n_rows']:,} rows x {structure['n_columns']} columns "
                f"(memory: {structure['memory_usage_mb']:.2f} MB)"
            )
        return "\n".join(lines)


def _pct(count: int, total: int) -> float:
    """Compute a percentage rounded to 4 decimal places safely."""
    if total <= 0:
        return 0.0
    return round((count / total) * 100.0, 4)


def _load_validation_settings(config_path: str | Path | None) -> dict[str, Any]:
    """Read optional schema/validation settings from YAML config with safe fallbacks."""
    defaults: dict[str, Any] = {
        "required_columns": list(DEFAULT_REQUIRED_COLUMNS),
        "text_columns": list(DEFAULT_TEXT_COLUMNS),
        "non_negative_columns": list(DEFAULT_NON_NEGATIVE_COLUMNS),
        "id_column": "Id",
        "score_column": "Score",
        "score_min": 1,
        "score_max": 5,
        "text_column": "Text",
        "summary_column": "Summary",
        "time_column": "Time",
        "helpfulness_numerator_column": "HelpfulnessNumerator",
        "helpfulness_denominator_column": "HelpfulnessDenominator",
        "identifier_columns": ["ProductId", "UserId"],
    }
    if config_path is None:
        return defaults

    path = Path(config_path)
    if not path.exists():
        return defaults

    cfg = load_data_config(path)
    schema_cfg = cfg.get("schema", {}) or {}
    val_cfg = cfg.get("validation", {}) or {}

    if "required_columns" in schema_cfg:
        defaults["required_columns"] = list(schema_cfg["required_columns"])
    if "text_columns" in schema_cfg:
        defaults["text_columns"] = list(schema_cfg["text_columns"])
    if "non_negative_columns" in schema_cfg:
        defaults["non_negative_columns"] = list(schema_cfg["non_negative_columns"])
    if "identifier_columns" in schema_cfg:
        defaults["identifier_columns"] = list(schema_cfg["identifier_columns"])

    for key in (
        "id_column",
        "score_column",
        "score_min",
        "score_max",
        "text_column",
        "summary_column",
        "time_column",
        "helpfulness_numerator_column",
        "helpfulness_denominator_column",
    ):
        if key in val_cfg:
            defaults[key] = val_cfg[key]

    return defaults


def check_dataframe_structure(df: Any) -> tuple[list[str], list[str], dict[str, Any]]:
    """Validate that the input is a non-empty pandas DataFrame and collect structure stats."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(df, pd.DataFrame):
        errors.append(f"Expected a pandas DataFrame, got {type(df).__name__}.")
        return errors, warnings, {}

    n_rows, n_cols = df.shape
    memory_shallow_mb = round(float(df.memory_usage(deep=False).sum()) / (1024**2), 2)
    duplicated_col_names = df.columns[df.columns.duplicated()].tolist()

    stats: dict[str, Any] = {
        "n_rows": int(n_rows),
        "n_columns": int(n_cols),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_usage_mb": memory_shallow_mb,
        "duplicate_column_names": duplicated_col_names,
    }

    if n_rows == 0:
        errors.append("DataFrame is empty (0 rows).")
    if n_cols == 0:
        errors.append("DataFrame has no columns (0 columns).")
    if duplicated_col_names:
        errors.append(f"Duplicate column names detected: {duplicated_col_names}.")

    return errors, warnings, stats


def check_required_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str] = DEFAULT_REQUIRED_COLUMNS,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Verify that all required columns are present in the DataFrame."""
    errors: list[str] = []
    warnings: list[str] = []

    present = set(df.columns)
    required = list(required_columns)
    missing = [col for col in required if col not in present]
    extra = [col for col in df.columns if col not in set(required)]

    if missing:
        errors.append(f"Missing required columns: {missing}.")
    if extra:
        warnings.append(f"Unexpected extra columns present: {extra}.")

    stats = {
        "required_columns": required,
        "missing_columns": missing,
        "extra_columns": extra,
    }
    return errors, warnings, stats


def _inspect_string_series(series: pd.Series) -> dict[str, int]:
    """Count empty, whitespace-only, and non-string entries in a text-like Series without copying df."""
    non_null = series.dropna()
    if non_null.empty:
        return {
            "empty_string_count": 0,
            "whitespace_only_count": 0,
            "non_string_value_count": 0,
        }

    inferred = pd.api.types.infer_dtype(non_null, skipna=True)
    if inferred in ("string", "empty"):
        empty_count = int((non_null == "").sum())
        stripped_empty = int((non_null.str.strip() == "").sum())
        whitespace_only_count = max(0, stripped_empty - empty_count)
        return {
            "empty_string_count": empty_count,
            "whitespace_only_count": whitespace_only_count,
            "non_string_value_count": 0,
        }

    # Mixed or non-string values inside a column expected to contain text
    is_str_mask = non_null.map(lambda v: isinstance(v, str))
    non_string_count = int((~is_str_mask).sum())
    str_values = non_null[is_str_mask]
    if str_values.empty:
        return {
            "empty_string_count": 0,
            "whitespace_only_count": 0,
            "non_string_value_count": non_string_count,
        }
    empty_count = int((str_values == "").sum())
    stripped_empty = int((str_values.str.strip() == "").sum())
    whitespace_only_count = max(0, stripped_empty - empty_count)
    return {
        "empty_string_count": empty_count,
        "whitespace_only_count": whitespace_only_count,
        "non_string_value_count": non_string_count,
    }


def analyze_missing_values(
    df: pd.DataFrame,
    text_columns: Sequence[str] = DEFAULT_TEXT_COLUMNS,
    critical_non_null_columns: Sequence[str] = ("Id", "ProductId", "UserId", "Score", "Text"),
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Inspect missing (NaN/None), empty string, and whitespace-only values per column."""
    errors: list[str] = []
    warnings: list[str] = []

    n_rows = len(df)
    per_column: dict[str, dict[str, Any]] = {}
    text_col_set = set(text_columns)
    critical_set = set(critical_non_null_columns)

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        non_missing_count = int(n_rows - missing_count)
        col_stats: dict[str, Any] = {
            "missing_count": missing_count,
            "missing_pct": _pct(missing_count, n_rows),
            "non_missing_count": non_missing_count,
        }

        is_text_like = (
            col in text_col_set
            or pd.api.types.is_string_dtype(series.dtype)
            or pd.api.types.is_object_dtype(series.dtype)
        )
        if is_text_like:
            str_stats = _inspect_string_series(series)
            col_stats.update(str_stats)
            blank_total = str_stats["empty_string_count"] + str_stats["whitespace_only_count"]
            col_stats["blank_string_count"] = blank_total
            col_stats["blank_string_pct"] = _pct(blank_total, n_rows)

            if str_stats["non_string_value_count"] > 0 and col in text_col_set:
                warnings.append(
                    f"Column '{col}' contains {str_stats['non_string_value_count']:,} "
                    "non-string value(s) among non-null entries."
                )
            if blank_total > 0 and col in ("Text", "Summary", "ProductId", "UserId"):
                warnings.append(
                    f"Column '{col}' contains {blank_total:,} empty or whitespace-only "
                    f"string(s) ({_pct(blank_total, n_rows):.4f}%)."
                )

        if missing_count > 0:
            msg = (
                f"Column '{col}' has {missing_count:,} missing value(s) "
                f"({_pct(missing_count, n_rows):.4f}%)."
            )
            if col in critical_set:
                errors.append(msg)
            else:
                warnings.append(msg)

        per_column[col] = col_stats

    total_missing_cells = int(sum(item["missing_count"] for item in per_column.values()))
    stats = {
        "total_missing_cells": total_missing_cells,
        "columns_with_missing": [c for c, s in per_column.items() if s["missing_count"] > 0],
        "per_column": per_column,
    }
    return errors, warnings, stats


def validate_id_column(
    df: pd.DataFrame,
    id_col: str = "Id",
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Check uniqueness and completeness of the primary identifier column."""
    errors: list[str] = []
    warnings: list[str] = []

    if id_col not in df.columns:
        return errors, warnings, {}

    series = df[id_col]
    n_rows = len(df)
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    n_unique = int(non_null.nunique())
    duplicate_extra = int(len(non_null) - n_unique)
    is_unique = bool(missing_count == 0 and duplicate_extra == 0)

    if duplicate_extra > 0:
        errors.append(
            f"Column '{id_col}' is not unique: {duplicate_extra:,} duplicate ID row(s) detected."
        )

    stats: dict[str, Any] = {
        "column": id_col,
        "missing_count": missing_count,
        "n_unique": n_unique,
        "duplicate_count": duplicate_extra,
        "duplicate_pct": _pct(duplicate_extra, n_rows),
        "is_unique": is_unique,
    }
    if not non_null.empty and pd.api.types.is_numeric_dtype(series.dtype):
        stats["min"] = int(non_null.min()) if pd.api.types.is_integer_dtype(series.dtype) else float(non_null.min())
        stats["max"] = int(non_null.max()) if pd.api.types.is_integer_dtype(series.dtype) else float(non_null.max())

    return errors, warnings, stats


def analyze_duplicates(
    df: pd.DataFrame,
    id_col: str = "Id",
    text_col: str = "Text",
    composite_cols: Sequence[str] = ("UserId", "ProductId", "Time", "Text"),
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Detect exact duplicate rows, duplicate texts, and composite content duplicates."""
    errors: list[str] = []
    warnings: list[str] = []
    n_rows = len(df)

    exact_dup_extra = int(df.duplicated(keep="first").sum())
    exact_dup_involved = int(df.duplicated(keep=False).sum()) if exact_dup_extra > 0 else 0

    stats: dict[str, Any] = {
        "exact_duplicate_rows": exact_dup_extra,
        "exact_duplicate_rows_pct": _pct(exact_dup_extra, n_rows),
        "exact_duplicate_rows_involved": exact_dup_involved,
    }
    if exact_dup_extra > 0:
        warnings.append(
            f"Detected {exact_dup_extra:,} exact duplicate row(s) "
            f"({_pct(exact_dup_extra, n_rows):.4f}%)."
        )

    non_id_cols = [c for c in df.columns if c != id_col]
    if non_id_cols and id_col in df.columns:
        non_id_dup_extra = int(df.duplicated(subset=non_id_cols, keep="first").sum())
        stats["duplicate_excluding_id_rows"] = non_id_dup_extra
        stats["duplicate_excluding_id_pct"] = _pct(non_id_dup_extra, n_rows)
        if non_id_dup_extra > 0:
            warnings.append(
                f"Detected {non_id_dup_extra:,} row(s) duplicated across all columns except "
                f"'{id_col}' ({_pct(non_id_dup_extra, n_rows):.4f}%)."
            )

    if text_col in df.columns:
        non_null_text = df[text_col].dropna()
        text_dup_extra = int(non_null_text.duplicated(keep="first").sum())
        text_dup_involved = int(non_null_text.duplicated(keep=False).sum()) if text_dup_extra > 0 else 0
        stats["duplicate_text_rows"] = text_dup_extra
        stats["duplicate_text_pct"] = _pct(text_dup_extra, n_rows)
        stats["duplicate_text_rows_involved"] = text_dup_involved
        stats["unique_text_count"] = int(non_null_text.nunique())
        if text_dup_extra > 0:
            warnings.append(
                f"Detected {text_dup_extra:,} duplicate '{text_col}' value(s) "
                f"({_pct(text_dup_extra, n_rows):.4f}% of rows); investigate before "
                "splitting to avoid train/test data leakage."
            )

    available_composite = [c for c in composite_cols if c in df.columns]
    if len(available_composite) == len(composite_cols) and len(available_composite) > 0:
        comp_dup_extra = int(df.duplicated(subset=available_composite, keep="first").sum())
        stats["composite_duplicate_columns"] = available_composite
        stats["composite_duplicate_rows"] = comp_dup_extra
        stats["composite_duplicate_pct"] = _pct(comp_dup_extra, n_rows)
        if comp_dup_extra > 0:
            warnings.append(
                f"Detected {comp_dup_extra:,} duplicate row(s) on {available_composite} "
                f"({_pct(comp_dup_extra, n_rows):.4f}%)."
            )

    return errors, warnings, stats


def validate_score_column(
    df: pd.DataFrame,
    score_col: str = "Score",
    min_score: int = 1,
    max_score: int = 5,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Validate that `Score` contains only integer values within [min_score, max_score]."""
    errors: list[str] = []
    warnings: list[str] = []

    if score_col not in df.columns:
        return errors, warnings, {}

    series = df[score_col]
    n_rows = len(df)
    missing_count = int(series.isna().sum())
    non_null = series.dropna()

    # Explicitly reject boolean dtype or boolean values (True == 1 in Python)
    if pd.api.types.is_bool_dtype(series.dtype):
        bool_count = int(len(non_null))
        non_numeric_count = bool_count
        non_integer_count = 0
        out_of_range_count = 0
        valid_scores = pd.Series(dtype="int64")
    else:
        if pd.api.types.is_object_dtype(non_null.dtype):
            is_bool_mask = non_null.map(lambda v: isinstance(v, (bool, np.bool_)))
            bool_count = int(is_bool_mask.sum())
            candidate = non_null[~is_bool_mask]
        else:
            bool_count = 0
            candidate = non_null

        numeric = pd.to_numeric(candidate, errors="coerce")
        non_numeric_count = int(numeric.isna().sum()) + bool_count
        numeric_valid = numeric.dropna()

        is_finite = np.isfinite(numeric_valid.to_numpy(dtype=float))
        finite_numeric = numeric_valid[is_finite]
        non_finite_count = int((~is_finite).sum())
        non_numeric_count += non_finite_count

        is_integer_mask = (finite_numeric % 1) == 0
        non_integer_count = int((~is_integer_mask).sum())
        int_values = finite_numeric[is_integer_mask]

        in_range_mask = (int_values >= min_score) & (int_values <= max_score)
        out_of_range_count = int((~in_range_mask).sum())
        valid_scores = int_values[in_range_mask].astype("int64")

    if non_numeric_count > 0:
        errors.append(
            f"Column '{score_col}' contains {non_numeric_count:,} non-numeric or boolean value(s)."
        )
    if non_integer_count > 0:
        errors.append(
            f"Column '{score_col}' contains {non_integer_count:,} non-integer numeric value(s)."
        )
    if out_of_range_count > 0:
        errors.append(
            f"Column '{score_col}' contains {out_of_range_count:,} value(s) outside the "
            f"expected range [{min_score}, {max_score}]."
        )

    value_counts = {int(k): int(v) for k, v in valid_scores.value_counts().sort_index().items()}
    value_percentages = {k: _pct(v, n_rows) for k, v in value_counts.items()}

    stats: dict[str, Any] = {
        "column": score_col,
        "dtype": str(series.dtype),
        "expected_range": [min_score, max_score],
        "missing_count": missing_count,
        "non_numeric_count": non_numeric_count,
        "non_integer_count": non_integer_count,
        "out_of_range_count": out_of_range_count,
        "unique_valid_values": sorted(value_counts.keys()),
        "value_counts": value_counts,
        "value_percentages": value_percentages,
    }
    return errors, warnings, stats


def validate_helpfulness(
    df: pd.DataFrame,
    numerator_col: str = "HelpfulnessNumerator",
    denominator_col: str = "HelpfulnessDenominator",
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Validate helpfulness counts and numerator/denominator consistency."""
    errors: list[str] = []
    warnings: list[str] = []

    if numerator_col not in df.columns or denominator_col not in df.columns:
        return errors, warnings, {}

    n_rows = len(df)
    num_raw = df[numerator_col]
    den_raw = df[denominator_col]

    num_missing = int(num_raw.isna().sum())
    den_missing = int(den_raw.isna().sum())

    num = pd.to_numeric(num_raw, errors="coerce")
    den = pd.to_numeric(den_raw, errors="coerce")

    num_non_numeric = int(num.isna().sum() - num_missing)
    den_non_numeric = int(den.isna().sum() - den_missing)

    num_negative = int((num < 0).sum())
    den_negative = int((den < 0).sum())

    both_valid = num.notna() & den.notna()
    num_gt_den_count = int((both_valid & (num > den)).sum())
    zero_den_count = int((den == 0).sum())
    positive_den_count = int((den > 0).sum())

    if num_missing > 0 or den_missing > 0:
        errors.append(
            f"Helpfulness columns contain missing values "
            f"({numerator_col}: {num_missing:,}, {denominator_col}: {den_missing:,})."
        )
    if num_non_numeric > 0 or den_non_numeric > 0:
        errors.append(
            f"Helpfulness columns contain non-numeric values "
            f"({numerator_col}: {num_non_numeric:,}, {denominator_col}: {den_non_numeric:,})."
        )
    if num_negative > 0 or den_negative > 0:
        errors.append(
            f"Helpfulness columns contain negative values "
            f"({numerator_col}: {num_negative:,}, {denominator_col}: {den_negative:,})."
        )
    if num_gt_den_count > 0:
        errors.append(
            f"Invalid helpfulness relationship: {num_gt_den_count:,} row(s) "
            f"({_pct(num_gt_den_count, n_rows):.4f}%) have "
            f"{numerator_col} > {denominator_col}."
        )

    stats: dict[str, Any] = {
        "numerator_missing": num_missing,
        "denominator_missing": den_missing,
        "numerator_non_numeric": num_non_numeric,
        "denominator_non_numeric": den_non_numeric,
        "numerator_negative": num_negative,
        "denominator_negative": den_negative,
        "numerator_gt_denominator_count": num_gt_den_count,
        "numerator_gt_denominator_pct": _pct(num_gt_den_count, n_rows),
        "zero_denominator_count": zero_den_count,
        "zero_denominator_pct": _pct(zero_den_count, n_rows),
        "positive_denominator_count": positive_den_count,
        "positive_denominator_pct": _pct(positive_den_count, n_rows),
    }
    return errors, warnings, stats


def validate_time_column(
    df: pd.DataFrame,
    time_col: str = "Time",
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Validate UNIX timestamp column values and report covered date range."""
    errors: list[str] = []
    warnings: list[str] = []

    if time_col not in df.columns:
        return errors, warnings, {}

    series = df[time_col]
    missing_count = int(series.isna().sum())
    numeric = pd.to_numeric(series, errors="coerce")
    non_numeric_count = int(numeric.isna().sum() - missing_count)
    valid = numeric.dropna()

    non_positive_count = int((valid <= 0).sum())
    if missing_count > 0:
        errors.append(f"Column '{time_col}' has {missing_count:,} missing value(s).")
    if non_numeric_count > 0:
        errors.append(f"Column '{time_col}' has {non_numeric_count:,} non-numeric value(s).")
    if non_positive_count > 0:
        warnings.append(
            f"Column '{time_col}' has {non_positive_count:,} non-positive timestamp(s) (<= 0)."
        )

    stats: dict[str, Any] = {
        "column": time_col,
        "missing_count": missing_count,
        "non_numeric_count": non_numeric_count,
        "non_positive_count": non_positive_count,
    }
    if not valid.empty:
        min_ts = int(valid.min())
        max_ts = int(valid.max())
        stats["min_timestamp"] = min_ts
        stats["max_timestamp"] = max_ts
        try:
            stats["min_datetime_utc"] = pd.to_datetime(min_ts, unit="s", utc=True).isoformat()
            stats["max_datetime_utc"] = pd.to_datetime(max_ts, unit="s", utc=True).isoformat()
        except (OverflowError, ValueError, pd.errors.OutOfBoundsDatetime):
            warnings.append(f"Column '{time_col}' contains out-of-bounds UNIX timestamps.")

    return errors, warnings, stats


def validate_numeric_non_negative(
    df: pd.DataFrame,
    columns: Sequence[str] = DEFAULT_NON_NEGATIVE_COLUMNS,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Check selected numerical columns for unexpected negative values."""
    errors: list[str] = []
    warnings: list[str] = []
    negative_counts: dict[str, int] = {}

    for col in columns:
        if col not in df.columns:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        neg_count = int((numeric < 0).sum())
        negative_counts[col] = neg_count
        if neg_count > 0 and col not in ("HelpfulnessNumerator", "HelpfulnessDenominator", "Score"):
            errors.append(f"Column '{col}' contains {neg_count:,} negative value(s).")

    return errors, warnings, {"negative_counts": negative_counts}


def validate_dataset(
    df: Any,
    config_path: str | Path | None = DEFAULT_CONFIG_PATH,
    required_columns: Sequence[str] | None = None,
) -> ValidationResult:
    """Run the full read-only validation suite on an Amazon Reviews DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to validate. Never modified in place.
    config_path : str | Path | None, optional
        Path to ``data_config.yaml`` for schema/bounds defaults. Pass ``None``
        to use built-in defaults without reading disk.
    required_columns : Sequence[str] | None, optional
        Explicit override for required columns.

    Returns
    -------
    ValidationResult
        Structured result containing ``is_valid``, ``errors``, ``warnings``,
        and detailed ``stats``.
    """
    result = ValidationResult()

    struct_errors, struct_warnings, struct_stats = check_dataframe_structure(df)
    result.errors.extend(struct_errors)
    result.warnings.extend(struct_warnings)
    result.stats["structure"] = struct_stats

    if not isinstance(df, pd.DataFrame) or df.empty:
        return result

    settings = _load_validation_settings(config_path)
    req_cols = list(required_columns) if required_columns is not None else settings["required_columns"]

    checks = [
        ("columns", check_required_columns(df, required_columns=req_cols)),
        (
            "missing_values",
            analyze_missing_values(
                df,
                text_columns=settings["text_columns"],
                critical_non_null_columns=(
                    settings["id_column"],
                    *settings["identifier_columns"],
                    settings["score_column"],
                    settings["text_column"],
                ),
            ),
        ),
        ("id", validate_id_column(df, id_col=settings["id_column"])),
        (
            "duplicates",
            analyze_duplicates(
                df,
                id_col=settings["id_column"],
                text_col=settings["text_column"],
            ),
        ),
        (
            "score",
            validate_score_column(
                df,
                score_col=settings["score_column"],
                min_score=int(settings["score_min"]),
                max_score=int(settings["score_max"]),
            ),
        ),
        (
            "helpfulness",
            validate_helpfulness(
                df,
                numerator_col=settings["helpfulness_numerator_column"],
                denominator_col=settings["helpfulness_denominator_column"],
            ),
        ),
        ("time", validate_time_column(df, time_col=settings["time_column"])),
        (
            "non_negative_numeric",
            validate_numeric_non_negative(
                df,
                columns=settings["non_negative_columns"],
            ),
        ),
    ]

    for key, (errs, warns, st) in checks:
        result.errors.extend(errs)
        result.warnings.extend(warns)
        result.stats[key] = st

    return result
