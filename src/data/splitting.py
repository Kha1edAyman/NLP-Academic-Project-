"""Leakage-safe, group-aware stratified data splitting for Amazon Reviews.

This module implements Phase 03 data splitting:

- Deterministic text normalization for duplicate-group detection without modifying
  the original ``Text`` column.
- Unique singleton group assignment for missing, non-string, or empty review texts
  so they never collapse into one shared group.
- Group-aware stratified splitting supporting both:
  1. ``stratified_group_proportional`` (default): fast, exact-ratio stratified
     group assignment that preserves normalized text groups atomically, scales to
     568k+ rows in ~1-2 seconds, supports arbitrary split ratios, and works cleanly
     on small datasets or rare classes.
  2. ``stratified_group_kfold``: scikit-learn ``StratifiedGroupKFold`` with
     configurable fold allocation (e.g., 14/3/3 across 20 folds).
- Automated post-split validation verifying zero row overlap, zero normalized-text
  group leakage, zero exact-record leakage, and complete row accounting.
- Dynamic split statistics and distribution comparison summaries.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.loader import DEFAULT_CONFIG_PATH, load_data_config

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
VALID_STRATEGIES: frozenset[str] = frozenset(
    {"stratified_group_proportional", "stratified_group_kfold"}
)
VALID_UNICODE_FORMS: frozenset[str | None] = frozenset({None, "NFC", "NFKC", "NFKD", "NFD"})
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


def _pct(count: int, total: int, decimals: int = 4) -> float:
    """Compute a percentage safely rounded to ``decimals`` decimal places."""
    if total <= 0:
        return 0.0
    return round((count / total) * 100.0, decimals)


@dataclass(frozen=True)
class NormalizationConfig:
    """Deterministic text normalization settings used solely for grouping."""

    unicode_form: str | None = "NFKC"
    lowercase: bool = True
    strip_whitespace: bool = True
    collapse_whitespace: bool = True
    preserve_punctuation: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate normalization parameters."""
        if self.unicode_form not in VALID_UNICODE_FORMS:
            raise ValueError(
                f"Unsupported unicode_form {self.unicode_form!r}; "
                f"expected one of {sorted(x for x in VALID_UNICODE_FORMS if x is not None)} or None."
            )
        if not self.preserve_punctuation:
            raise ValueError(
                "preserve_punctuation must be True for Phase 03 grouping normalization."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalization config."""
        return {
            "unicode_form": self.unicode_form,
            "lowercase": self.lowercase,
            "strip_whitespace": self.strip_whitespace,
            "collapse_whitespace": self.collapse_whitespace,
            "preserve_punctuation": self.preserve_punctuation,
        }


@dataclass(frozen=True)
class SplittingConfig:
    """Centralized, validated configuration for Phase 03 group-aware splitting."""

    strategy: str = "stratified_group_proportional"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    n_splits_kfold: int = 20
    kfold_allocation: tuple[int, int, int] = (14, 3, 3)
    text_column: str = "Text"
    group_column: str = "text_group_id"
    target_column: str = "sentiment"
    encoded_target_column: str = "label"
    score_column: str = "Score"
    id_column: str = "Id"
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    output_dir: str = "DataSet/processed"
    train_filename: str = "train.parquet"
    val_filename: str = "val.parquet"
    test_filename: str = "test.parquet"
    metadata_filename: str = "phase03_metadata.json"
    metrics_path: str = "reports/metrics/phase03_split_summary.json"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate splitting strategy, ratios, seed, and column names."""
        if self.strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Unsupported splitting strategy {self.strategy!r}; "
                f"expected one of {sorted(VALID_STRATEGIES)}."
            )

        for name in ("train_ratio", "val_ratio", "test_ratio"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val):
                raise ValueError(f"{name} must be a finite numeric value, got {val!r}.")
            if val <= 0.0 or val >= 1.0:
                raise ValueError(f"{name} must be strictly between 0 and 1, got {val!r}.")

        ratio_sum = float(self.train_ratio + self.val_ratio + self.test_ratio)
        if not np.isclose(ratio_sum, 1.0, atol=1e-6):
            raise ValueError(
                f"Split ratios (train={self.train_ratio}, val={self.val_ratio}, "
                f"test={self.test_ratio}) must sum to 1.0, got {ratio_sum:.8f}."
            )

        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, (int, np.integer)):
            raise ValueError(f"random_seed must be an integer, got {self.random_seed!r}.")

        if self.strategy == "stratified_group_kfold":
            if isinstance(self.n_splits_kfold, bool) or self.n_splits_kfold < 3:
                raise ValueError(
                    f"n_splits_kfold must be an integer >= 3, got {self.n_splits_kfold!r}."
                )
            if len(self.kfold_allocation) != 3 or any(
                isinstance(x, bool) or not isinstance(x, int) or x <= 0
                for x in self.kfold_allocation
            ):
                raise ValueError(
                    f"kfold_allocation must be 3 positive integers, got {self.kfold_allocation!r}."
                )
            if sum(self.kfold_allocation) != self.n_splits_kfold:
                raise ValueError(
                    f"kfold_allocation {self.kfold_allocation} must sum to "
                    f"n_splits_kfold={self.n_splits_kfold}."
                )

        for attr in (
            "text_column",
            "group_column",
            "target_column",
            "encoded_target_column",
            "score_column",
            "id_column",
        ):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Configuration field '{attr}' must be a non-empty string.")

        self.normalization.validate()

    @property
    def ratios(self) -> tuple[float, float, float]:
        """Return (train_ratio, val_ratio, test_ratio)."""
        return (float(self.train_ratio), float(self.val_ratio), float(self.test_ratio))

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return {
            "strategy": self.strategy,
            "train_ratio": float(self.train_ratio),
            "val_ratio": float(self.val_ratio),
            "test_ratio": float(self.test_ratio),
            "random_seed": int(self.random_seed),
            "n_splits_kfold": int(self.n_splits_kfold),
            "kfold_allocation": list(self.kfold_allocation),
            "text_column": self.text_column,
            "group_column": self.group_column,
            "target_column": self.target_column,
            "encoded_target_column": self.encoded_target_column,
            "score_column": self.score_column,
            "id_column": self.id_column,
            "normalization": self.normalization.to_dict(),
            "output_dir": self.output_dir,
            "train_filename": self.train_filename,
            "val_filename": self.val_filename,
            "test_filename": self.test_filename,
            "metadata_filename": self.metadata_filename,
            "metrics_path": self.metrics_path,
        }


def load_splitting_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> SplittingConfig:
    """Load and validate ``splitting`` settings from YAML config."""
    raw_cfg = load_data_config(config_path)
    section = raw_cfg.get("splitting")
    if not isinstance(section, dict) or not section:
        raise ValueError(f"Missing 'splitting' section in {config_path}.")

    norm_raw = section.get("normalization", {}) or {}
    norm_cfg = NormalizationConfig(
        unicode_form=norm_raw.get("unicode_form", "NFKC"),
        lowercase=bool(norm_raw.get("lowercase", True)),
        strip_whitespace=bool(norm_raw.get("strip_whitespace", True)),
        collapse_whitespace=bool(norm_raw.get("collapse_whitespace", True)),
        preserve_punctuation=bool(norm_raw.get("preserve_punctuation", True)),
    )

    alloc_raw = section.get("kfold_allocation", [14, 3, 3])
    if not isinstance(alloc_raw, (list, tuple)) or len(alloc_raw) != 3:
        raise ValueError(f"'splitting.kfold_allocation' must have 3 elements, got {alloc_raw!r}.")
    alloc_tuple = (int(alloc_raw[0]), int(alloc_raw[1]), int(alloc_raw[2]))

    return SplittingConfig(
        strategy=str(section.get("strategy", "stratified_group_proportional")),
        train_ratio=section.get("train_ratio", 0.70),
        val_ratio=section.get("val_ratio", 0.15),
        test_ratio=section.get("test_ratio", 0.15),
        random_seed=section.get("random_seed", 42),
        n_splits_kfold=int(section.get("n_splits_kfold", 20)),
        kfold_allocation=alloc_tuple,
        text_column=str(section.get("text_column", "Text")),
        group_column=str(section.get("group_column", "text_group_id")),
        target_column=str(section.get("target_column", "sentiment")),
        encoded_target_column=str(section.get("encoded_target_column", "label")),
        score_column=str(section.get("score_column", "Score")),
        id_column=str(section.get("id_column", "Id")),
        normalization=norm_cfg,
        output_dir=str(section.get("output_dir", "DataSet/processed")),
        train_filename=str(section.get("train_filename", "train.parquet")),
        val_filename=str(section.get("val_filename", "val.parquet")),
        test_filename=str(section.get("test_filename", "test.parquet")),
        metadata_filename=str(section.get("metadata_filename", "phase03_metadata.json")),
        metrics_path=str(section.get("metrics_path", "reports/metrics/phase03_split_summary.json")),
    )


def normalize_text_for_grouping(
    value: Any,
    normalization: NormalizationConfig | None = None,
) -> str | None:
    """Return a deterministic normalized string for grouping, or ``None`` if unusable/empty.

    Missing values, non-string objects, and whitespace-only strings return ``None``
    so callers assign each one a unique singleton group rather than merging them.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if not isinstance(value, str):
        return None

    cfg = normalization if normalization is not None else NormalizationConfig()
    text = value
    if cfg.unicode_form is not None:
        text = unicodedata.normalize(cfg.unicode_form, text)
    if cfg.lowercase:
        text = text.lower()
    if cfg.strip_whitespace:
        text = text.strip()
    if cfg.collapse_whitespace:
        text = _WHITESPACE_RE.sub(" ", text)
    if cfg.strip_whitespace:
        text = text.strip()

    return text if text else None


def build_group_keys(
    text_series: pd.Series,
    normalization: NormalizationConfig | None = None,
) -> tuple[np.ndarray, int, list[str]]:
    """Assign deterministic integer group IDs from normalized review text.

    Each missing, non-string, or empty/whitespace-only row receives a distinct
    per-row sentinel key so empty texts never merge into one shared group.
    """
    cfg = normalization if normalization is not None else NormalizationConfig()
    keys: list[str] = []
    isolated_empty_count = 0

    for pos, val in enumerate(text_series.tolist()):
        norm = normalize_text_for_grouping(val, cfg)
        if norm is None:
            keys.append(f"__ISOLATED_EMPTY_ROW_{pos}__")
            isolated_empty_count += 1
        else:
            keys.append(norm)

    group_codes, _ = pd.factorize(pd.Series(keys, dtype="object"), sort=False)
    return group_codes.astype(np.int64), isolated_empty_count, keys


def _compute_group_statistics(
    df: pd.DataFrame,
    group_ids: np.ndarray,
    isolated_empty_count: int,
    config: SplittingConfig,
) -> dict[str, Any]:
    """Compute duplicate-group and conflicting-label statistics."""
    n_rows = len(df)
    group_series = pd.Series(group_ids, index=df.index)
    group_sizes = group_series.value_counts()
    n_unique_groups = int(len(group_sizes))
    multi_row_sizes = group_sizes[group_sizes > 1]
    n_multi_row_groups = int(len(multi_row_sizes))
    rows_in_multi_row_groups = int(multi_row_sizes.sum())

    label_nunique = df[config.encoded_target_column].groupby(group_series).nunique()
    conflicting_label_mask = label_nunique > 1
    conflicting_label_groups = int(conflicting_label_mask.sum())
    conflicting_label_rows = (
        int(group_sizes[conflicting_label_mask[conflicting_label_mask].index].sum())
        if conflicting_label_groups > 0
        else 0
    )

    score_nunique = df[config.score_column].groupby(group_series).nunique()
    conflicting_score_mask = score_nunique > 1
    conflicting_score_groups = int(conflicting_score_mask.sum())
    conflicting_score_rows = (
        int(group_sizes[conflicting_score_mask[conflicting_score_mask].index].sum())
        if conflicting_score_groups > 0
        else 0
    )

    return {
        "total_rows": int(n_rows),
        "unique_groups": n_unique_groups,
        "singleton_groups": int(n_unique_groups - n_multi_row_groups),
        "duplicate_multi_row_groups": n_multi_row_groups,
        "rows_in_duplicate_groups": rows_in_multi_row_groups,
        "rows_in_duplicate_groups_pct": _pct(rows_in_multi_row_groups, n_rows),
        "extra_duplicate_rows": int(n_rows - n_unique_groups),
        "extra_duplicate_rows_pct": _pct(n_rows - n_unique_groups, n_rows),
        "isolated_missing_or_empty_text_rows": int(isolated_empty_count),
        "largest_group_size": int(group_sizes.max()) if n_unique_groups > 0 else 0,
        "top_10_group_sizes": [int(x) for x in group_sizes.head(10).tolist()],
        "conflicting_label_groups": conflicting_label_groups,
        "conflicting_label_rows": conflicting_label_rows,
        "conflicting_score_groups": conflicting_score_groups,
        "conflicting_score_rows": conflicting_score_rows,
    }


def _assign_groups_proportional(
    y: np.ndarray,
    group_ids: np.ndarray,
    ratios: tuple[float, float, float],
    random_seed: int,
) -> np.ndarray:
    """Assign each group atomically to train (0), val (1), or test (2).

    Uses a greedy normalized squared-deviation objective over ``(split, class)``
    target counts with deterministic seed-controlled shuffling and stable ordering
    by descending group class-imbalance variance and group size. Guarantees all 3
    splits receive at least one group whenever ``n_groups >= 3``.
    """
    n_groups = int(group_ids.max() + 1)
    if n_groups < 3:
        raise ValueError(
            f"At least 3 distinct groups are required to form 3 splits, got {n_groups}."
        )

    _, y_inv = np.unique(y, return_inverse=True)
    n_classes = int(y_inv.max() + 1)

    group_counts = np.zeros((n_groups, n_classes), dtype=np.int64)
    np.add.at(group_counts, (group_ids, y_inv), 1)

    total_counts = group_counts.sum(axis=0).astype(np.float64)
    ratio_arr = np.asarray(ratios, dtype=np.float64)
    targets = ratio_arr[:, None] * total_counts[None, :]
    inv_denom = (1.0 / np.maximum(targets, 1e-9)).tolist()
    tgt_list = targets.tolist()
    split_total_targets = targets.sum(axis=1).tolist()

    rng = np.random.default_rng(random_seed)
    perm = rng.permutation(n_groups)
    shuffled_counts = group_counts[perm]
    group_totals = shuffled_counts.sum(axis=1)
    group_stds = np.std(shuffled_counts, axis=1)
    # lexsort sorts ascending by last key first -> descending std, then descending size
    order_in_perm = np.lexsort((-group_totals, -group_stds))
    ordered_groups = perm[order_in_perm].tolist()

    gc_list = group_counts.tolist()
    sc_list = [[0.0] * n_classes for _ in range(3)]
    split_row_totals = [0.0, 0.0, 0.0]
    split_group_totals = [0, 0, 0]
    group_to_split = np.empty(n_groups, dtype=np.int8)

    for step_idx, g in enumerate(ordered_groups):
        cg = gc_list[g]
        remaining_groups = n_groups - step_idx
        empty_splits = [s for s in (0, 1, 2) if split_group_totals[s] == 0]
        candidate_splits = empty_splits if remaining_groups <= len(empty_splits) else (0, 1, 2)

        best_s = candidate_splits[0]
        best_score = float("inf")
        best_fill = float("inf")

        for s in candidate_splits:
            sc_s = sc_list[s]
            t_s = tgt_list[s]
            d_s = inv_denom[s]
            delta = 0.0
            for k in range(n_classes):
                ck = cg[k]
                if ck:
                    delta += (2.0 * (sc_s[k] - t_s[k]) * ck + ck * ck) * d_s[k]
            fill_ratio = split_row_totals[s] / max(split_total_targets[s], 1e-9)
            if delta < best_score - 1e-12 or (
                abs(delta - best_score) <= 1e-12 and fill_ratio < best_fill
            ):
                best_score = delta
                best_fill = fill_ratio
                best_s = s

        group_to_split[g] = best_s
        sc_b = sc_list[best_s]
        added_rows = 0
        for k in range(n_classes):
            ck = cg[k]
            sc_b[k] += ck
            added_rows += ck
        split_row_totals[best_s] += added_rows
        split_group_totals[best_s] += 1

    return group_to_split[group_ids]


def _assign_groups_kfold(
    df: pd.DataFrame,
    y: np.ndarray,
    group_ids: np.ndarray,
    config: SplittingConfig,
) -> np.ndarray:
    """Assign rows to train (0), val (1), test (2) using ``StratifiedGroupKFold``."""
    n_groups = int(group_ids.max() + 1)
    if n_groups < config.n_splits_kfold:
        raise ValueError(
            f"Cannot run {config.n_splits_kfold}-fold StratifiedGroupKFold with only "
            f"{n_groups} unique groups. Use 'stratified_group_proportional' or reduce n_splits_kfold."
        )

    sgkf = StratifiedGroupKFold(
        n_splits=config.n_splits_kfold,
        shuffle=True,
        random_state=config.random_seed,
    )
    folds = np.empty(len(df), dtype=np.int32)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, y, group_ids)):
        folds[val_idx] = fold_idx

    n_train, n_val, _ = config.kfold_allocation
    row_splits = np.empty(len(df), dtype=np.int8)
    row_splits[folds < n_train] = 0
    row_splits[(folds >= n_train) & (folds < n_train + n_val)] = 1
    row_splits[folds >= n_train + n_val] = 2
    return row_splits


@dataclass
class SplitValidationResult:
    """Outcome of automated post-split leakage and integrity checks."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """Return True when zero leakage or accounting errors were found."""
        return len(self.errors) == 0

    @property
    def status(self) -> str:
        """Return PASSED, PASSED_WITH_WARNINGS, or FAILED."""
        if self.errors:
            return "FAILED"
        if self.warnings:
            return "PASSED_WITH_WARNINGS"
        return "PASSED"

    def to_dict(self) -> dict[str, Any]:
        """Serialize split validation checks."""
        return {
            "status": self.status,
            "is_valid": self.is_valid,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "checks": self.checks,
        }


@dataclass
class SplitResult:
    """Complete Phase 03 data splitting artifacts and audit summaries."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    validation: SplitValidationResult
    summary: dict[str, Any]


def validate_splits(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: SplittingConfig,
) -> SplitValidationResult:
    """Run exhaustive leakage, mutual-exclusivity, and accounting checks on splits."""
    errors: list[str] = []
    warnings: list[str] = []

    splits = {"train": train_df, "val": val_df, "test": test_df}
    for split_name, sdf in splits.items():
        if sdf.empty:
            errors.append(f"Split '{split_name}' is empty (0 rows).")

    # 1. Row accounting and index mutual exclusivity
    n_total = len(full_df)
    n_sum = len(train_df) + len(val_df) + len(test_df)
    accounting_ok = n_sum == n_total
    if not accounting_ok:
        errors.append(
            f"Row count mismatch: train({len(train_df):,}) + val({len(val_df):,}) + "
            f"test({len(test_df):,}) = {n_sum:,} != full({n_total:,})."
        )

    idx_sets = {name: set(sdf.index.tolist()) for name, sdf in splits.items()}
    idx_overlap_tv = len(idx_sets["train"] & idx_sets["val"])
    idx_overlap_tt = len(idx_sets["train"] & idx_sets["test"])
    idx_overlap_vt = len(idx_sets["val"] & idx_sets["test"])
    total_idx_overlap = idx_overlap_tv + idx_overlap_tt + idx_overlap_vt
    if total_idx_overlap > 0:
        errors.append(
            f"Row index overlap detected across splits: "
            f"train∩val={idx_overlap_tv}, train∩test={idx_overlap_tt}, val∩test={idx_overlap_vt}."
        )

    if full_df.index.is_unique and (idx_sets["train"] | idx_sets["val"] | idx_sets["test"]) != set(
        full_df.index.tolist()
    ):
        errors.append("Union of split indices does not match the eligible input DataFrame index.")

    # Optional primary ID overlap check when Id is present and unique
    id_overlap_total = 0
    if config.id_column in full_df.columns and full_df[config.id_column].is_unique:
        id_sets = {name: set(sdf[config.id_column].tolist()) for name, sdf in splits.items()}
        id_overlap_total = (
            len(id_sets["train"] & id_sets["val"])
            + len(id_sets["train"] & id_sets["test"])
            + len(id_sets["val"] & id_sets["test"])
        )
        if id_overlap_total > 0:
            errors.append(f"Primary identifier '{config.id_column}' overlap count: {id_overlap_total}.")

    # 2. Group ID mutual exclusivity
    grp_overlap_total = 0
    if config.group_column in train_df.columns:
        grp_sets = {name: set(sdf[config.group_column].tolist()) for name, sdf in splits.items()}
        grp_tv = len(grp_sets["train"] & grp_sets["val"])
        grp_tt = len(grp_sets["train"] & grp_sets["test"])
        grp_vt = len(grp_sets["val"] & grp_sets["test"])
        grp_overlap_total = grp_tv + grp_tt + grp_vt
        if grp_overlap_total > 0:
            errors.append(
                f"Group ID leakage across splits: "
                f"train∩val={grp_tv}, train∩test={grp_tt}, val∩test={grp_vt}."
            )

    # 3. Independent normalized non-empty text leakage check across splits
    norm_sets: dict[str, set[str]] = {}
    for name, sdf in splits.items():
        norm_vals = {
            norm
            for v in sdf[config.text_column].tolist()
            if (norm := normalize_text_for_grouping(v, config.normalization)) is not None
        }
        norm_sets[name] = norm_vals

    norm_tv = len(norm_sets["train"] & norm_sets["val"])
    norm_tt = len(norm_sets["train"] & norm_sets["test"])
    norm_vt = len(norm_sets["val"] & norm_sets["test"])
    norm_overlap_total = norm_tv + norm_tt + norm_vt
    if norm_overlap_total > 0:
        errors.append(
            f"Normalized text leakage across splits: "
            f"train∩val={norm_tv}, train∩test={norm_tt}, val∩test={norm_vt}."
        )

    # 4. Exact-record (excluding Id and generated group column) leakage check
    exclude_for_exact = {config.id_column, config.group_column}
    content_cols = [c for c in full_df.columns if c not in exclude_for_exact]
    exact_overlap_total = 0
    if content_cols:
        split_hashes: dict[str, set[int]] = {}
        for name, sdf in splits.items():
            row_hashes = pd.util.hash_pandas_object(sdf[content_cols], index=False)
            split_hashes[name] = set(int(h) for h in row_hashes.tolist())
        ex_tv = len(split_hashes["train"] & split_hashes["val"])
        ex_tt = len(split_hashes["train"] & split_hashes["test"])
        ex_vt = len(split_hashes["val"] & split_hashes["test"])
        exact_overlap_total = ex_tv + ex_tt + ex_vt
        if exact_overlap_total > 0:
            errors.append(
                f"Exact non-ID record overlap across splits: "
                f"train∩val={ex_tv}, train∩test={ex_tt}, val∩test={ex_vt}."
            )

    # 5. Class coverage check
    full_classes = set(full_df[config.target_column].unique().tolist())
    for name, sdf in splits.items():
        present = set(sdf[config.target_column].unique().tolist())
        missing = sorted(full_classes - present)
        if missing:
            warnings.append(
                f"Split '{name}' is missing class(es) {missing} (may occur with extreme group/rare-class constraints)."
            )

    checks: dict[str, Any] = {
        "row_accounting_exact": bool(accounting_ok),
        "input_rows": int(n_total),
        "split_row_sum": int(n_sum),
        "row_index_overlap_count": int(total_idx_overlap),
        "id_overlap_count": int(id_overlap_total),
        "group_id_overlap_count": int(grp_overlap_total),
        "normalized_text_overlap_count": int(norm_overlap_total),
        "exact_non_id_record_overlap_count": int(exact_overlap_total),
        "all_splits_non_empty": all(not sdf.empty for sdf in splits.values()),
    }
    return SplitValidationResult(errors=errors, warnings=warnings, checks=checks)


def _summarize_split_frame(
    df: pd.DataFrame,
    total_rows: int,
    target_ratio: float | None,
    ordered_sentiments: list[str],
    config: SplittingConfig,
) -> dict[str, Any]:
    """Compute counts, percentages, class distribution, and group counts for one split."""
    n_rows = len(df)
    actual_pct = _pct(n_rows, total_rows)
    sent_counts_raw = df[config.target_column].value_counts().to_dict()
    sent_counts = {name: int(sent_counts_raw.get(name, 0)) for name in ordered_sentiments}
    sent_pcts = {name: _pct(cnt, n_rows) for name, cnt in sent_counts.items()}

    score_counts_raw = (
        pd.to_numeric(df[config.score_column], errors="coerce")
        .dropna()
        .astype("int64")
        .value_counts()
        .sort_index()
        .to_dict()
    )
    score_counts = {int(k): int(v) for k, v in score_counts_raw.items()}
    score_pcts = {int(k): _pct(v, n_rows) for k, v in score_counts.items()}

    if config.group_column in df.columns:
        grp_sizes = df[config.group_column].value_counts()
        n_unique_groups = int(len(grp_sizes))
        n_dup_groups = int((grp_sizes > 1).sum())
    else:
        n_unique_groups = 0
        n_dup_groups = 0

    entry: dict[str, Any] = {
        "row_count": int(n_rows),
        "actual_pct_of_total": actual_pct,
        "sentiment_counts": sent_counts,
        "sentiment_percentages": sent_pcts,
        "score_counts": score_counts,
        "score_percentages": score_pcts,
        "unique_groups": n_unique_groups,
        "duplicate_multi_row_groups": n_dup_groups,
    }
    if target_ratio is not None:
        target_pct = round(target_ratio * 100.0, 4)
        entry["target_pct_of_total"] = target_pct
        entry["deviation_pct_points"] = round(actual_pct - target_pct, 4)
    return entry


def split_dataset(
    df: pd.DataFrame,
    config: SplittingConfig | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    excluded_before_splitting: int = 0,
) -> SplitResult:
    """Perform leakage-safe, group-aware stratified train/val/test splitting.

    Parameters
    ----------
    df : pd.DataFrame
        Labeled DataFrame containing ``text_column``, ``target_column``,
        ``encoded_target_column``, and ``score_column``. Never mutated in place.
    config : SplittingConfig | None, optional
        Explicit splitting configuration. When omitted, loaded from ``config_path``.
    config_path : str | Path, optional
        Path to ``data_config.yaml`` used when ``config`` is ``None``.
    excluded_before_splitting : int, optional
        Number of records excluded during upstream Phase 03 labeling for reporting.
    """
    cfg = config if config is not None else load_splitting_config(config_path)
    cfg.validate()

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if df.columns.duplicated().any():
        raise ValueError(
            f"Duplicate column names detected: {df.columns[df.columns.duplicated()].tolist()}."
        )

    required = [
        cfg.text_column,
        cfg.target_column,
        cfg.encoded_target_column,
        cfg.score_column,
    ]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s) for splitting: {missing_cols}.")

    if cfg.group_column in df.columns:
        raise ValueError(
            f"Grouping column '{cfg.group_column}' already exists in input DataFrame."
        )

    if df[cfg.target_column].isna().any() or df[cfg.encoded_target_column].isna().any():
        raise ValueError("Target columns contain missing values; run label engineering first.")

    if len(df) < 3:
        raise ValueError(f"At least 3 rows are required to form 3 splits, got {len(df)}.")

    group_ids, isolated_empty_count, _ = build_group_keys(
        df[cfg.text_column], normalization=cfg.normalization
    )
    group_stats = _compute_group_statistics(
        df=df,
        group_ids=group_ids,
        isolated_empty_count=isolated_empty_count,
        config=cfg,
    )

    if group_stats["unique_groups"] < 3:
        raise ValueError(
            f"At least 3 unique normalized text groups are required to populate "
            f"train/val/test without group leakage, got {group_stats['unique_groups']}."
        )

    y = pd.to_numeric(df[cfg.encoded_target_column], errors="raise").to_numpy(dtype=np.int64)
    if cfg.strategy == "stratified_group_proportional":
        row_splits = _assign_groups_proportional(
            y=y,
            group_ids=group_ids,
            ratios=cfg.ratios,
            random_seed=int(cfg.random_seed),
        )
    else:
        row_splits = _assign_groups_kfold(
            df=df,
            y=y,
            group_ids=group_ids,
            config=cfg,
        )

    # Create non-destructive output DataFrames preserving original index and Text
    work_df = df.copy()
    work_df[cfg.group_column] = group_ids

    train_df = work_df.loc[row_splits == 0].copy()
    val_df = work_df.loc[row_splits == 1].copy()
    test_df = work_df.loc[row_splits == 2].copy()

    validation = validate_splits(
        full_df=work_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        config=cfg,
    )
    if not validation.is_valid:
        raise RuntimeError(f"Split integrity validation failed: {validation.errors}")

    # Preserve label ID order for consistent class reporting
    label_order_pairs = (
        work_df[[cfg.target_column, cfg.encoded_target_column]]
        .drop_duplicates()
        .sort_values(cfg.encoded_target_column)
    )
    ordered_sentiments = label_order_pairs[cfg.target_column].tolist()

    total_rows = len(work_df)
    full_summary = _summarize_split_frame(
        work_df, total_rows=total_rows, target_ratio=None, ordered_sentiments=ordered_sentiments, config=cfg
    )
    train_summary = _summarize_split_frame(
        train_df,
        total_rows=total_rows,
        target_ratio=cfg.train_ratio,
        ordered_sentiments=ordered_sentiments,
        config=cfg,
    )
    val_summary = _summarize_split_frame(
        val_df,
        total_rows=total_rows,
        target_ratio=cfg.val_ratio,
        ordered_sentiments=ordered_sentiments,
        config=cfg,
    )
    test_summary = _summarize_split_frame(
        test_df,
        total_rows=total_rows,
        target_ratio=cfg.test_ratio,
        ordered_sentiments=ordered_sentiments,
        config=cfg,
    )

    # Class-distribution drift comparison across splits vs full dataset
    class_comparison: list[dict[str, Any]] = []
    max_class_drift_pp = 0.0
    for cls_name in ordered_sentiments:
        full_pct = full_summary["sentiment_percentages"][cls_name]
        tr_pct = train_summary["sentiment_percentages"][cls_name]
        va_pct = val_summary["sentiment_percentages"][cls_name]
        te_pct = test_summary["sentiment_percentages"][cls_name]
        cls_max_drift = max(abs(tr_pct - full_pct), abs(va_pct - full_pct), abs(te_pct - full_pct))
        max_class_drift_pp = max(max_class_drift_pp, cls_max_drift)
        class_comparison.append(
            {
                "sentiment": cls_name,
                "full_count": full_summary["sentiment_counts"][cls_name],
                "full_pct": full_pct,
                "train_count": train_summary["sentiment_counts"][cls_name],
                "train_pct": tr_pct,
                "val_count": val_summary["sentiment_counts"][cls_name],
                "val_pct": va_pct,
                "test_count": test_summary["sentiment_counts"][cls_name],
                "test_pct": te_pct,
                "max_abs_drift_pct_points": round(cls_max_drift, 4),
            }
        )

    summary: dict[str, Any] = {
        "config": cfg.to_dict(),
        "excluded_before_splitting": int(excluded_before_splitting),
        "group_statistics": group_stats,
        "splits": {
            "full": full_summary,
            "train": train_summary,
            "val": val_summary,
            "test": test_summary,
        },
        "class_distribution_comparison": class_comparison,
        "max_class_drift_pct_points": round(max_class_drift_pp, 4),
        "leakage_validation": validation.to_dict(),
    }

    return SplitResult(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        validation=validation,
        summary=summary,
    )
