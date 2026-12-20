"""Leakage-safe, group-aware stratified data splitting for Amazon Reviews.

This module implements Phase 03 data splitting:

- Deterministic text normalization for duplicate-group detection without modifying
  the original ``Text`` column.
- Exact non-ID metadata fingerprinting for empty, whitespace-only, or missing
  review texts (under ``empty_text_policy="keep"``) so unrelated empty-text rows
  remain distinct singleton groups while identical non-ID metadata records stay
  grouped atomically without exact-record leakage across splits.
- Positional row indexing throughout grouping, splitting, and validation so
  DataFrames with non-unique index labels are handled safely without false
  overlap errors or index-alignment bugs.
- Group-aware stratified splitting supporting both:
  1. ``stratified_group_proportional`` (default): fast, exact-ratio stratified
     group assignment that preserves normalized text groups atomically, scales to
     568k+ rows in ~1-2 seconds, supports arbitrary split ratios, single-class
     datasets, and feasible rare classes.
  2. ``stratified_group_kfold``: scikit-learn ``StratifiedGroupKFold`` with
     upfront per-class group feasibility checks and contextualized error handling.
- Configurable class-coverage enforcement (``require_all_classes_in_splits``),
  explicit conflicting-label duplicate-group warnings, and automated post-split
  leakage and accounting validation.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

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


def _hash_content_rows(df: pd.DataFrame, content_cols: Sequence[str]) -> np.ndarray:
    """Compute deterministic per-row content hashes positionally for ``content_cols``."""
    sub = df.loc[:, list(content_cols)].reset_index(drop=True)
    try:
        return pd.util.hash_pandas_object(sub, index=False).to_numpy(dtype=np.uint64)
    except TypeError:
        # Fallback if any column contains unhashable Python objects (e.g., list/dict)
        safe_sub = sub.copy()
        for col in safe_sub.columns:
            if pd.api.types.is_object_dtype(safe_sub[col].dtype):
                safe_sub[col] = safe_sub[col].map(
                    lambda v: f"{type(v).__name__}:{v!r}" if not isinstance(v, str) else v
                )
        return pd.util.hash_pandas_object(safe_sub, index=False).to_numpy(dtype=np.uint64)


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
    require_all_classes_in_splits: bool = True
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
        """Validate splitting strategy, ratios, seed, policy flags, and column names."""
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

        if not isinstance(self.require_all_classes_in_splits, bool):
            raise ValueError(
                f"require_all_classes_in_splits must be a bool, "
                f"got {self.require_all_classes_in_splits!r}."
            )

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
            "require_all_classes_in_splits": bool(self.require_all_classes_in_splits),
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
        require_all_classes_in_splits=bool(section.get("require_all_classes_in_splits", True)),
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
    so callers handle them via empty-text record isolation/fingerprinting rather
    than merging unrelated blank reviews into one global group.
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
    fallback_df: pd.DataFrame | None = None,
    exclude_cols: set[str] | frozenset[str] | None = None,
) -> tuple[np.ndarray, int, list[str]]:
    """Assign deterministic integer group IDs from normalized review text.

    Policy for missing, non-string, or empty/whitespace-only texts (F-02):
    - When ``fallback_df`` is provided (the default in ``split_dataset``), empty
      or missing text rows are fingerprinted using their exact non-ID content
      columns (all columns excluding ``exclude_cols``). Unrelated empty-text rows
      with distinct metadata remain isolated singleton groups, whereas exact
      duplicate non-ID metadata records with empty/missing text are grouped
      together atomically so they can never leak across train/val/test splits.
    - When ``fallback_df`` is ``None`` (standalone Series call), each empty/missing
      text row receives a unique per-row sentinel key ``__ISOLATED_EMPTY_ROW_{pos}__``.
    """
    cfg = normalization if normalization is not None else NormalizationConfig()
    raw_texts = text_series.tolist()

    # Lazily compute exact non-ID content hashes only if at least one empty/missing text exists
    empty_positions: list[int] = []
    keys: list[str] = []
    for pos, val in enumerate(raw_texts):
        norm = normalize_text_for_grouping(val, cfg)
        if norm is None:
            keys.append("")
            empty_positions.append(pos)
        else:
            keys.append(norm)

    empty_count = len(empty_positions)
    if empty_count > 0:
        if fallback_df is not None:
            excluded = set(exclude_cols) if exclude_cols is not None else set()
            content_cols = [c for c in fallback_df.columns if c not in excluded]
            if content_cols:
                empty_subset = fallback_df.iloc[empty_positions]
                row_hashes = _hash_content_rows(empty_subset, content_cols)
                for pos, row_hash in zip(empty_positions, row_hashes.tolist()):
                    keys[pos] = f"__EMPTY_TEXT_RECORD_{int(row_hash)}__"
            else:
                for pos in empty_positions:
                    keys[pos] = f"__ISOLATED_EMPTY_ROW_{pos}__"
        else:
            for pos in empty_positions:
                keys[pos] = f"__ISOLATED_EMPTY_ROW_{pos}__"

    group_codes, _ = pd.factorize(pd.Series(keys, dtype="object"), sort=False)
    return group_codes.astype(np.int64), empty_count, keys


def _compute_group_statistics(
    df: pd.DataFrame,
    group_ids: np.ndarray,
    empty_text_count: int,
    config: SplittingConfig,
    group_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute duplicate-group, empty-text, and conflicting-label statistics positionally."""
    n_rows = len(df)
    group_series = pd.Series(group_ids)
    group_sizes = group_series.value_counts()
    n_unique_groups = int(len(group_sizes))
    multi_row_sizes = group_sizes[group_sizes > 1]
    n_multi_row_groups = int(len(multi_row_sizes))
    rows_in_multi_row_groups = int(multi_row_sizes.sum())

    # Positional groupby avoids any alignment error when df.index is non-unique
    enc_pos = pd.Series(df[config.encoded_target_column].to_numpy())
    label_nunique = enc_pos.groupby(group_series).nunique()
    conflicting_label_mask = label_nunique > 1
    conflicting_label_groups = int(conflicting_label_mask.sum())
    conflicting_label_rows = (
        int(group_sizes[conflicting_label_mask[conflicting_label_mask].index].sum())
        if conflicting_label_groups > 0
        else 0
    )

    score_pos = pd.Series(df[config.score_column].to_numpy())
    score_nunique = score_pos.groupby(group_series).nunique()
    conflicting_score_mask = score_nunique > 1
    conflicting_score_groups = int(conflicting_score_mask.sum())
    conflicting_score_rows = (
        int(group_sizes[conflicting_score_mask[conflicting_score_mask].index].sum())
        if conflicting_score_groups > 0
        else 0
    )

    # Distinguish singleton empty-text rows from empty-text rows grouped by identical metadata
    isolated_singleton_empty = int(empty_text_count)
    grouped_dup_empty = 0
    if empty_text_count > 0 and group_keys is not None:
        empty_group_ids = [
            int(group_ids[pos])
            for pos, k in enumerate(group_keys)
            if k.startswith("__EMPTY_TEXT_RECORD_") or k.startswith("__ISOLATED_EMPTY_ROW_")
        ]
        empty_gid_counts = Counter(empty_group_ids)
        isolated_singleton_empty = sum(1 for c in empty_gid_counts.values() if c == 1)
        grouped_dup_empty = sum(c for c in empty_gid_counts.values() if c > 1)

    return {
        "total_rows": int(n_rows),
        "unique_groups": n_unique_groups,
        "singleton_groups": int(n_unique_groups - n_multi_row_groups),
        "duplicate_multi_row_groups": n_multi_row_groups,
        "rows_in_duplicate_groups": rows_in_multi_row_groups,
        "rows_in_duplicate_groups_pct": _pct(rows_in_multi_row_groups, n_rows),
        "extra_duplicate_rows": int(n_rows - n_unique_groups),
        "extra_duplicate_rows_pct": _pct(n_rows - n_unique_groups, n_rows),
        "empty_or_missing_text_rows": int(empty_text_count),
        "isolated_missing_or_empty_text_rows": int(isolated_singleton_empty),
        "grouped_duplicate_empty_text_rows": int(grouped_dup_empty),
        "largest_group_size": int(group_sizes.max()) if n_unique_groups > 0 else 0,
        "top_10_group_sizes": [int(x) for x in group_sizes.head(10).tolist()],
        "conflicting_label_groups": conflicting_label_groups,
        "conflicting_label_rows": conflicting_label_rows,
        "conflicting_score_groups": conflicting_score_groups,
        "conflicting_score_rows": conflicting_score_rows,
    }


def _compute_class_group_counts(
    df: pd.DataFrame,
    group_ids: np.ndarray,
    target_column: str,
) -> dict[str, int]:
    """Count distinct groups containing each class present in ``df[target_column]``."""
    target_pos = pd.Series(df[target_column].to_numpy())
    grp_pos = pd.Series(group_ids)
    counts = grp_pos.groupby(target_pos).nunique()
    return {str(cls): int(cnt) for cls, cnt in sorted(counts.items(), key=lambda kv: str(kv[0]))}


def _assign_groups_proportional(
    y: np.ndarray,
    group_ids: np.ndarray,
    ratios: tuple[float, float, float],
    random_seed: int,
    require_all_classes_in_splits: bool = True,
) -> np.ndarray:
    """Assign each group atomically to train (0), val (1), or test (2).

    Uses a greedy normalized squared-deviation objective over ``(split, class)``
    target counts with deterministic seed-controlled shuffling and stable ordering
    by descending group class-imbalance variance and group size.

    Guarantees:
    - All 3 splits receive at least one group whenever ``n_groups >= 3``.
    - When ``require_all_classes_in_splits=True`` and every present class has
      ``>= 3`` distinct groups, enforces a remaining-groups-per-class feasibility
      guard so rare but feasible classes (e.g., 3 groups across 3 splits) are
      represented in all 3 splits without altering assignments on large corpora
      where splits already contain all classes.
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

    # Track remaining groups per class so feasible rare classes cover all 3 splits
    enforce_class_guard = bool(require_all_classes_in_splits and n_classes > 1)
    remaining_class_groups = [int((group_counts[:, k] > 0).sum()) for k in range(n_classes)]
    all_splits_covered = False

    for step_idx, g in enumerate(ordered_groups):
        cg = gc_list[g]
        remaining_groups = n_groups - step_idx
        empty_splits = [s for s in (0, 1, 2) if split_group_totals[s] == 0]
        candidate_splits: list[int] | tuple[int, ...] = (
            empty_splits if remaining_groups <= len(empty_splits) else (0, 1, 2)
        )

        # Class-coverage feasibility guard (inactive once all 3 splits contain every class)
        if enforce_class_guard and not all_splits_covered:
            urgent_missing_splits: set[int] = set()
            for k in range(n_classes):
                if cg[k] > 0:
                    missing_k = [s for s in (0, 1, 2) if sc_list[s][k] == 0]
                    if missing_k and remaining_class_groups[k] <= len(missing_k):
                        urgent_missing_splits.update(missing_k)
            if urgent_missing_splits:
                restricted = [s for s in candidate_splits if s in urgent_missing_splits]
                if restricted:
                    candidate_splits = restricted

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
            if ck:
                sc_b[k] += ck
                added_rows += ck
                remaining_class_groups[k] -= 1
        split_row_totals[best_s] += added_rows
        split_group_totals[best_s] += 1

        if enforce_class_guard and not all_splits_covered:
            all_splits_covered = all(
                sc_list[s][k] > 0 for s in (0, 1, 2) for k in range(n_classes)
            )

    return group_to_split[group_ids]


def _assign_groups_kfold(
    n_rows: int,
    y: np.ndarray,
    group_ids: np.ndarray,
    config: SplittingConfig,
    class_group_counts: dict[str, int],
) -> np.ndarray:
    """Assign rows to train (0), val (1), test (2) using ``StratifiedGroupKFold``.

    Performs upfront per-class group feasibility checks before invoking
    scikit-learn, catches and contextualizes expected scikit-learn errors, and
    never silently falls back to unsafe random splitting.
    """
    n_groups = int(group_ids.max() + 1)
    if n_groups < config.n_splits_kfold:
        raise ValueError(
            f"Cannot run {config.n_splits_kfold}-fold StratifiedGroupKFold with only "
            f"{n_groups} unique groups. Reduce n_splits_kfold or use "
            "'stratified_group_proportional'."
        )

    n_present_classes = len(class_group_counts)
    if n_present_classes > 1:
        insufficient = {
            cls: cnt
            for cls, cnt in class_group_counts.items()
            if cnt < config.n_splits_kfold
        }
        if insufficient:
            msg = (
                f"StratifiedGroupKFold (n_splits={config.n_splits_kfold}) is infeasible "
                f"for uniform class representation: class(es) with fewer groups than folds = "
                f"{insufficient} (all source class group counts: {class_group_counts}). "
                "Reduce n_splits_kfold, use 'stratified_group_proportional' (requires >= 3 "
                "groups per class), or set require_all_classes_in_splits=False."
            )
            if config.require_all_classes_in_splits:
                raise ValueError(msg)
            logger.warning("%s Proceeding because require_all_classes_in_splits=False.", msg)

    sgkf = StratifiedGroupKFold(
        n_splits=config.n_splits_kfold,
        shuffle=True,
        random_state=config.random_seed,
    )
    folds = np.empty(n_rows, dtype=np.int32)
    dummy_x = np.zeros((n_rows, 1), dtype=np.int8)
    try:
        for fold_idx, (_, val_idx) in enumerate(sgkf.split(dummy_x, y, group_ids)):
            folds[val_idx] = fold_idx
    except ValueError as exc:
        raise ValueError(
            f"StratifiedGroupKFold failed (n_splits={config.n_splits_kfold}, "
            f"unique_groups={n_groups}, class_group_counts={class_group_counts}): {exc}. "
            "No fallback to random splitting was performed."
        ) from exc

    n_train, n_val, _ = config.kfold_allocation
    row_splits = np.empty(n_rows, dtype=np.int8)
    row_splits[folds < n_train] = 0
    row_splits[(folds >= n_train) & (folds < n_train + n_val)] = 1
    row_splits[folds >= n_train + n_val] = 2
    return row_splits


@dataclass
class SplitValidationResult:
    """Outcome of automated post-split leakage, stratification, and integrity checks."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """Return True when zero leakage, accounting, or policy errors were found."""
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
        """Serialize split validation checks."""
        return {
            "status": self.status,
            "is_valid": self.is_valid,
            "has_warnings": self.has_warnings,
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
    row_positions: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> SplitValidationResult:
    """Run exhaustive leakage, mutual-exclusivity, stratification, and conflict checks.

    Handles non-unique input DataFrame indices safely (F-01):
    - When ``full_df.index.is_unique``, enforces exact index disjointness and union equality.
    - When ``full_df.index`` contains duplicate labels, avoids falsely flagging distinct
      rows that share a label as overlapping; instead verifies multiset index conservation
      (``Counter``) and positional disjointness (when ``row_positions`` is supplied) and
      emits an explicit warning.
    """
    errors: list[str] = []
    warnings: list[str] = []

    splits = {"train": train_df, "val": val_df, "test": test_df}
    for split_name, sdf in splits.items():
        if sdf.empty:
            errors.append(f"Split '{split_name}' is empty (0 rows).")

    # 1. Row accounting and index / positional mutual exclusivity
    n_total = len(full_df)
    n_sum = len(train_df) + len(val_df) + len(test_df)
    accounting_ok = n_sum == n_total
    if not accounting_ok:
        errors.append(
            f"Row count mismatch: train({len(train_df):,}) + val({len(val_df):,}) + "
            f"test({len(test_df):,}) = {n_sum:,} != full({n_total:,})."
        )

    input_index_unique = bool(full_df.index.is_unique)
    total_idx_overlap = 0
    positional_overlap = 0

    if input_index_unique:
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
        if (idx_sets["train"] | idx_sets["val"] | idx_sets["test"]) != set(full_df.index.tolist()):
            errors.append("Union of split indices does not match the eligible input DataFrame index.")
    else:
        warnings.append(
            "Input DataFrame has non-unique index labels; row disjointness verified via "
            "positional accounting and index multiset conservation instead of set intersection."
        )
        full_idx_counter = Counter(full_df.index.tolist())
        split_idx_counter = (
            Counter(train_df.index.tolist())
            + Counter(val_df.index.tolist())
            + Counter(test_df.index.tolist())
        )
        if split_idx_counter != full_idx_counter:
            errors.append(
                "Multiset of split index labels does not match the input DataFrame index labels."
            )

    if row_positions is not None:
        tr_pos, va_pos, te_pos = row_positions
        pos_sets = [set(tr_pos.tolist()), set(va_pos.tolist()), set(te_pos.tolist())]
        positional_overlap = (
            len(pos_sets[0] & pos_sets[1])
            + len(pos_sets[0] & pos_sets[2])
            + len(pos_sets[1] & pos_sets[2])
        )
        if positional_overlap > 0:
            errors.append(f"Positional row overlap detected across splits: {positional_overlap}.")
        if (pos_sets[0] | pos_sets[1] | pos_sets[2]) != set(range(n_total)):
            errors.append("Union of split row positions does not cover all input rows 0..N-1.")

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
    if config.group_column in train_df.columns and config.group_column in val_df.columns and config.group_column in test_df.columns:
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
    empty_text_total = 0
    for name, sdf in splits.items():
        norm_vals: set[str] = set()
        for v in sdf[config.text_column].tolist():
            norm = normalize_text_for_grouping(v, config.normalization)
            if norm is None:
                empty_text_total += 1
            else:
                norm_vals.add(norm)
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

    if empty_text_total > 0:
        warnings.append(
            f"Retained {empty_text_total:,} empty, whitespace-only, or missing text row(s) "
            "across splits (exact non-ID metadata duplicates grouped atomically)."
        )

    # 4. Exact-record (excluding Id and generated group column) leakage check
    exclude_for_exact = {config.id_column, config.group_column}
    content_cols = [c for c in full_df.columns if c not in exclude_for_exact]
    exact_overlap_total = 0
    if content_cols:
        split_hashes: dict[str, set[int]] = {}
        for name, sdf in splits.items():
            if sdf.empty:
                split_hashes[name] = set()
            else:
                row_hashes = _hash_content_rows(sdf, content_cols)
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

    # 5. Class coverage check (strictly against classes present in full_df; never requires absent classes)
    full_classes = set(full_df[config.target_column].dropna().unique().tolist())
    source_class_group_counts: dict[str, int] = {}
    if config.group_column in full_df.columns:
        source_class_group_counts = _compute_class_group_counts(
            full_df,
            full_df[config.group_column].to_numpy(),
            config.target_column,
        )

    missing_classes_by_split: dict[str, list[str]] = {}
    for name, sdf in splits.items():
        present = set(sdf[config.target_column].dropna().unique().tolist())
        missing = sorted(str(c) for c in (full_classes - present))
        if missing:
            missing_classes_by_split[name] = missing
            detail = (
                f" (source class group counts: {source_class_group_counts})"
                if source_class_group_counts
                else ""
            )
            msg = (
                f"Split '{name}' is missing source class(es) {missing}{detail}."
            )
            if config.require_all_classes_in_splits:
                errors.append(
                    f"{msg} Set require_all_classes_in_splits=False only if missing-class splits "
                    "are explicitly acceptable for this dataset."
                )
            else:
                warnings.append(msg)

    # 6. Conflicting-label duplicate group warning (F-06: expose transparently without relabeling/removing)
    conflicting_label_groups = 0
    conflicting_label_rows = 0
    if config.group_column in full_df.columns and config.encoded_target_column in full_df.columns:
        grp_pos = pd.Series(full_df[config.group_column].to_numpy())
        enc_pos = pd.Series(full_df[config.encoded_target_column].to_numpy())
        grp_sizes = grp_pos.value_counts()
        label_nunique = enc_pos.groupby(grp_pos).nunique()
        conflict_mask = label_nunique > 1
        conflicting_label_groups = int(conflict_mask.sum())
        if conflicting_label_groups > 0:
            conflicting_label_rows = int(grp_sizes[conflict_mask[conflict_mask].index].sum())
            warnings.append(
                f"Detected {conflicting_label_groups:,} normalized text group(s) "
                f"({conflicting_label_rows:,} affected row(s)) with conflicting sentiment labels; "
                "all rows in each group were kept intact within a single split without relabeling "
                "or removal."
            )

    checks: dict[str, Any] = {
        "row_accounting_exact": bool(accounting_ok),
        "input_rows": int(n_total),
        "split_row_sum": int(n_sum),
        "input_index_is_unique": input_index_unique,
        "row_index_overlap_count": int(total_idx_overlap),
        "positional_row_overlap_count": int(positional_overlap),
        "id_overlap_count": int(id_overlap_total),
        "group_id_overlap_count": int(grp_overlap_total),
        "normalized_text_overlap_count": int(norm_overlap_total),
        "exact_non_id_record_overlap_count": int(exact_overlap_total),
        "empty_or_missing_text_rows": int(empty_text_total),
        "require_all_classes_in_splits": bool(config.require_all_classes_in_splits),
        "all_source_classes_present_in_all_splits": len(missing_classes_by_split) == 0,
        "missing_classes_by_split": missing_classes_by_split,
        "source_class_group_counts": source_class_group_counts,
        "conflicting_label_groups": conflicting_label_groups,
        "conflicting_label_rows": conflicting_label_rows,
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
        Safe on DataFrames with non-unique index labels.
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

    group_ids, empty_text_count, group_keys = build_group_keys(
        df[cfg.text_column],
        normalization=cfg.normalization,
        fallback_df=df,
        exclude_cols={cfg.id_column, cfg.group_column},
    )
    group_stats = _compute_group_statistics(
        df=df,
        group_ids=group_ids,
        empty_text_count=empty_text_count,
        config=cfg,
        group_keys=group_keys,
    )

    if group_stats["unique_groups"] < 3:
        raise ValueError(
            f"At least 3 unique normalized text groups are required to populate "
            f"train/val/test without group leakage, got {group_stats['unique_groups']}."
        )

    class_group_counts = _compute_class_group_counts(df, group_ids, cfg.target_column)
    group_stats["source_class_group_counts"] = class_group_counts

    if group_stats["conflicting_label_groups"] > 0:
        logger.warning(
            "Detected %d normalized text group(s) (%d affected row(s)) with conflicting "
            "sentiment labels; groups will remain intact within a single split.",
            group_stats["conflicting_label_groups"],
            group_stats["conflicting_label_rows"],
        )

    y = pd.to_numeric(df[cfg.encoded_target_column], errors="raise").to_numpy(dtype=np.int64)
    if cfg.strategy == "stratified_group_proportional":
        if cfg.require_all_classes_in_splits and len(class_group_counts) > 1:
            under_min = {cls: cnt for cls, cnt in class_group_counts.items() if cnt < 3}
            if under_min:
                raise ValueError(
                    f"Cannot represent all present source classes in train/val/test without "
                    f"group leakage: class(es) with fewer than 3 distinct groups = {under_min} "
                    f"(all source class group counts: {class_group_counts}). "
                    "Set require_all_classes_in_splits=False if missing classes in some splits "
                    "are explicitly acceptable."
                )
        row_splits = _assign_groups_proportional(
            y=y,
            group_ids=group_ids,
            ratios=cfg.ratios,
            random_seed=int(cfg.random_seed),
            require_all_classes_in_splits=cfg.require_all_classes_in_splits,
        )
    else:
        row_splits = _assign_groups_kfold(
            n_rows=len(df),
            y=y,
            group_ids=group_ids,
            config=cfg,
            class_group_counts=class_group_counts,
        )

    # Create non-destructive output DataFrames positionally (safe on non-unique indices)
    work_df = df.copy()
    work_df[cfg.group_column] = group_ids

    train_pos = np.flatnonzero(row_splits == 0)
    val_pos = np.flatnonzero(row_splits == 1)
    test_pos = np.flatnonzero(row_splits == 2)

    train_df = work_df.iloc[train_pos].copy()
    val_df = work_df.iloc[val_pos].copy()
    test_df = work_df.iloc[test_pos].copy()

    validation = validate_splits(
        full_df=work_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        config=cfg,
        row_positions=(train_pos, val_pos, test_pos),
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
