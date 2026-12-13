"""Unit and integration tests for Phase 03: Label Engineering & Data Splitting.

All unit tests run quickly on controlled synthetic DataFrames and temporary
directories without downloading the full Hugging Face dataset. Compatible with
both ``unittest`` and ``pytest``.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.data.labeling import (
    LabelEngineeringConfig,
    apply_label_engineering,
    inspect_score_column,
    load_label_config,
    validate_labels,
)
from src.data.phase03_pipeline import (
    load_phase03_labeled_data,
    load_phase03_splits,
    run_phase03_pipeline,
)
from src.data.splitting import (
    NormalizationConfig,
    SplittingConfig,
    build_group_keys,
    load_splitting_config,
    normalize_text_for_grouping,
    split_dataset,
    validate_splits,
)


def _make_synthetic_reviews(n_rows: int = 120, seed: int = 7) -> pd.DataFrame:
    """Create a realistic synthetic Amazon Reviews DataFrame with controlled duplicates."""
    rng = np.random.default_rng(seed)
    scores = rng.choice([1, 2, 3, 4, 5], size=n_rows, p=[0.10, 0.08, 0.12, 0.20, 0.50])
    texts = [f"Unique review number {i} for product testing." for i in range(n_rows)]
    return pd.DataFrame(
        {
            "Id": np.arange(1, n_rows + 1, dtype=np.int64),
            "ProductId": [f"P{i % 25:03d}" for i in range(n_rows)],
            "UserId": [f"U{i % 40:03d}" for i in range(n_rows)],
            "ProfileName": [f"User_{i % 40}" for i in range(n_rows)],
            "HelpfulnessNumerator": np.zeros(n_rows, dtype=np.int64),
            "HelpfulnessDenominator": np.zeros(n_rows, dtype=np.int64),
            "Score": scores.astype(np.int64),
            "Time": 1300000000 + np.arange(n_rows, dtype=np.int64) * 3600,
            "Summary": [f"Summary {i}" for i in range(n_rows)],
            "Text": texts,
        }
    )


class TestLabelEngineering(unittest.TestCase):
    """Unit tests for Phase 03 label engineering and label validation."""

    def test_correct_mapping_1_to_5_and_score_preservation(self) -> None:
        df = _make_synthetic_reviews(10)
        df["Score"] = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
        snapshot = df.copy(deep=True)

        result = apply_label_engineering(df)
        assert_frame_equal(df, snapshot, check_dtype=True, check_exact=True)

        labeled = result.df
        self.assertTrue(result.validation.is_valid)
        self.assertEqual(result.validation.status, "PASSED")
        self.assertEqual(
            labeled["sentiment"].tolist(),
            [
                "Negative",
                "Negative",
                "Neutral",
                "Positive",
                "Positive",
                "Negative",
                "Negative",
                "Neutral",
                "Positive",
                "Positive",
            ],
        )
        self.assertEqual(labeled["label"].tolist(), [0, 0, 1, 2, 2, 0, 0, 1, 2, 2])
        self.assertTrue((labeled["Score"] == df["Score"]).all())

        stats = result.validation.stats
        self.assertEqual(stats["total_labeled_rows"], 10)
        self.assertEqual(stats["excluded_rows"], 0)
        self.assertEqual(stats["class_counts"], {"Negative": 4, "Neutral": 2, "Positive": 4})
        self.assertEqual(stats["class_percentages"], {"Negative": 40.0, "Neutral": 20.0, "Positive": 40.0})
        self.assertAlmostEqual(stats["percentage_sum"], 100.0, places=5)

    def test_missing_and_invalid_ratings_raise_and_exclude_policies(self) -> None:
        df_missing = _make_synthetic_reviews(6)
        df_missing["Score"] = [1.0, np.nan, 3.0, 4.0, 5.0, 2.0]
        with self.assertRaises(ValueError):
            apply_label_engineering(df_missing, config=LabelEngineeringConfig(invalid_score_policy="raise"))

        res_excl_missing = apply_label_engineering(
            df_missing, config=LabelEngineeringConfig(invalid_score_policy="exclude")
        )
        self.assertEqual(len(res_excl_missing.df), 5)
        self.assertEqual(len(res_excl_missing.excluded_df), 1)
        self.assertEqual(res_excl_missing.validation.stats["missing_score_count"], 1)
        self.assertEqual(res_excl_missing.exclusions[0].affected_rows, 1)
        self.assertTrue(res_excl_missing.exclusions[0].configurable)
        self.assertTrue(res_excl_missing.exclusions[0].original_record_preserved)

        # Out-of-range (0, 6) and non-integer float (2.5) and inf
        df_invalid = _make_synthetic_reviews(6)
        df_invalid["Score"] = [0.0, 2.5, 6.0, np.inf, 1.0, 5.0]
        with self.assertRaises(ValueError):
            apply_label_engineering(df_invalid)

        res_excl_invalid = apply_label_engineering(
            df_invalid, config=LabelEngineeringConfig(invalid_score_policy="exclude")
        )
        self.assertEqual(len(res_excl_invalid.df), 2)
        self.assertEqual(len(res_excl_invalid.excluded_df), 4)
        self.assertEqual(res_excl_invalid.validation.stats["invalid_score_count"], 4)

    def test_unexpected_score_data_types_rejected(self) -> None:
        df_bool = _make_synthetic_reviews(5)
        df_bool["Score"] = [True, False, True, True, False]
        with self.assertRaises(TypeError):
            apply_label_engineering(df_bool)

        df_mixed_bool = _make_synthetic_reviews(5)
        df_mixed_bool["Score"] = pd.Series([1, True, 3, 4, 5], dtype="object")
        with self.assertRaises(ValueError):
            apply_label_engineering(df_mixed_bool)

        df_strings = _make_synthetic_reviews(5)
        df_strings["Score"] = ["one", "two", "three", "four", "five"]
        with self.assertRaises(ValueError):
            apply_label_engineering(df_strings)

    def test_missing_columns_and_target_column_conflicts(self) -> None:
        df_no_score = _make_synthetic_reviews(5).drop(columns=["Score"])
        with self.assertRaises(ValueError):
            apply_label_engineering(df_no_score)

        df_no_text = _make_synthetic_reviews(5).drop(columns=["Text"])
        with self.assertRaises(ValueError):
            apply_label_engineering(df_no_text)

        df_conflict = _make_synthetic_reviews(5).assign(sentiment="Positive")
        with self.assertRaises(ValueError):
            apply_label_engineering(df_conflict, config=LabelEngineeringConfig(allow_overwrite=False))

        res_overwrite = apply_label_engineering(
            df_conflict, config=LabelEngineeringConfig(allow_overwrite=True)
        )
        self.assertTrue(res_overwrite.validation.is_valid)

    def test_empty_and_missing_text_policies(self) -> None:
        df = _make_synthetic_reviews(6)
        df["Text"] = pd.Series(
            ["Good product", "", "   ", None, "Okay quality", "Terrible item"],
            dtype="object",
        )
        with self.assertRaises(ValueError):
            apply_label_engineering(df, config=LabelEngineeringConfig(empty_text_policy="raise"))

        res_excl = apply_label_engineering(
            df, config=LabelEngineeringConfig(empty_text_policy="exclude")
        )
        self.assertEqual(len(res_excl.df), 3)
        self.assertEqual(len(res_excl.excluded_df), 3)
        self.assertEqual(res_excl.validation.stats["excluded_rows"], 3)

        res_keep = apply_label_engineering(
            df, config=LabelEngineeringConfig(empty_text_policy="keep")
        )
        self.assertEqual(len(res_keep.df), 6)

    def test_validate_labels_detects_corrupted_labels_and_modified_scores(self) -> None:
        cfg = LabelEngineeringConfig()
        df = _make_synthetic_reviews(5)
        df["Score"] = [1, 2, 3, 4, 5]
        labeled = apply_label_engineering(df, config=cfg).df

        corrupted_label = labeled.copy()
        corrupted_label.loc[0, "sentiment"] = "InvalidClass"
        val_res = validate_labels(corrupted_label, config=cfg)
        self.assertFalse(val_res.is_valid)
        self.assertTrue(any("Unexpected sentiment" in e for e in val_res.errors))

        mismatched_id = labeled.copy()
        mismatched_id.loc[0, "label"] = 2
        val_mismatch = validate_labels(mismatched_id, config=cfg)
        self.assertFalse(val_mismatch.is_valid)
        self.assertTrue(any("does not match" in e for e in val_mismatch.errors))

        modified_score = labeled.copy()
        modified_score.loc[0, "Score"] = 5
        val_mod = validate_labels(modified_score, config=cfg, original_df=df)
        self.assertFalse(val_mod.is_valid)

    def test_invalid_label_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LabelEngineeringConfig(preserve_source_column=False)
        with self.assertRaises(ValueError):
            LabelEngineeringConfig(invalid_score_policy="ignore")
        with self.assertRaises(ValueError):
            LabelEngineeringConfig(label_encoding={"Negative": 0, "Neutral": 0, "Positive": 2})
        with self.assertRaises(ValueError):
            LabelEngineeringConfig(label_encoding={"Negative": 0, "Positive": 2})

    def test_inspect_score_column_is_read_only(self) -> None:
        df = _make_synthetic_reviews(5)
        df["Score"] = [1, 2, 3, 4, 5]
        info = inspect_score_column(df)
        self.assertEqual(info["valid_score_rows"], 5)
        self.assertEqual(info["missing_count"], 0)
        self.assertEqual(info["unique_valid_scores"], [1, 2, 3, 4, 5])

    def test_f05_stringified_numeric_ratings_explicit_policy(self) -> None:
        # Well-formed numeric strings: rejected by default (allow_string_scores=False)
        df_num_str = _make_synthetic_reviews(5)
        df_num_str["Score"] = pd.Series(["1", " 2 ", "3.0", "4", "5"], dtype="object")
        with self.assertRaises(ValueError):
            apply_label_engineering(df_num_str, config=LabelEngineeringConfig(allow_string_scores=False))

        # Accepted explicitly when allow_string_scores=True
        res_allow = apply_label_engineering(
            df_num_str, config=LabelEngineeringConfig(allow_string_scores=True)
        )
        self.assertTrue(res_allow.validation.is_valid)
        self.assertEqual(
            res_allow.df["sentiment"].tolist(),
            ["Negative", "Negative", "Neutral", "Positive", "Positive"],
        )
        self.assertEqual(res_allow.validation.stats["string_score_count"], 5)
        # Original Score values preserved untouched
        self.assertEqual(res_allow.df["Score"].tolist(), ["1", " 2 ", "3.0", "4", "5"])

        # Malformed strings, floats, NaN, out-of-range strings are ALWAYS rejected even when allow_string_scores=True
        df_malformed = _make_synthetic_reviews(10)
        df_malformed["Score"] = pd.Series(
            ["5", "five", "5 stars", "2.5", "nan", "1e0", "0", "6", np.nan, 4.0],
            dtype="object",
        )
        with self.assertRaises(ValueError):
            apply_label_engineering(
                df_malformed,
                config=LabelEngineeringConfig(allow_string_scores=True, invalid_score_policy="raise"),
            )

        res_excl = apply_label_engineering(
            df_malformed,
            config=LabelEngineeringConfig(allow_string_scores=True, invalid_score_policy="exclude"),
        )
        # Only "5" and 4.0 are valid
        self.assertEqual(len(res_excl.df), 2)
        self.assertEqual(len(res_excl.excluded_df), 8)
        self.assertEqual(res_excl.validation.stats["missing_score_count"], 1)
        self.assertEqual(res_excl.validation.stats["invalid_score_count"], 7)

        # Mixed ints + numeric strings under allow_string_scores=False + exclude policy
        df_mixed = _make_synthetic_reviews(4)
        df_mixed["Score"] = pd.Series([1, "5", 3, 4], dtype="object")
        res_reject_str = apply_label_engineering(
            df_mixed,
            config=LabelEngineeringConfig(allow_string_scores=False, invalid_score_policy="exclude"),
        )
        self.assertEqual(len(res_reject_str.df), 3)
        self.assertEqual(len(res_reject_str.excluded_df), 1)
        self.assertEqual(res_reject_str.validation.stats["string_score_count"], 1)

    def test_f01_non_unique_index_labels_in_labeling_and_validation(self) -> None:
        df = _make_synthetic_reviews(12, seed=31)
        df["Score"] = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 99, 5]
        df.loc[11, "Text"] = "   "
        # Deliberately assign duplicate index labels
        df.index = [0, 0, 1, 1, 2, 2, 0, 1, 2, 3, 3, 3]
        snapshot = df.copy(deep=True)

        res = apply_label_engineering(
            df,
            config=LabelEngineeringConfig(
                invalid_score_policy="exclude",
                empty_text_policy="exclude",
            ),
        )
        assert_frame_equal(df, snapshot, check_dtype=True, check_exact=True)
        self.assertTrue(res.validation.is_valid)
        self.assertEqual(res.validation.status, "PASSED_WITH_WARNINGS")
        self.assertEqual(len(res.df), 10)
        self.assertEqual(len(res.excluded_df), 2)
        self.assertEqual(res.df["Id"].tolist(), list(range(1, 11)))
        self.assertEqual(res.df.index.tolist(), [0, 0, 1, 1, 2, 2, 0, 1, 2, 3])
        self.assertEqual(
            res.df["sentiment"].tolist(),
            [
                "Negative", "Negative", "Neutral", "Positive", "Positive",
                "Negative", "Negative", "Neutral", "Positive", "Positive",
            ],
        )


class TestDataSplitting(unittest.TestCase):
    """Unit tests for leakage-safe group-aware splitting and leakage validation."""

    def test_approximate_ratios_stratification_and_reproducibility(self) -> None:
        raw_df = _make_synthetic_reviews(200, seed=123)
        labeled_df = apply_label_engineering(raw_df).df

        cfg_42 = SplittingConfig(random_seed=42)
        res_a = split_dataset(labeled_df, config=cfg_42)
        res_b = split_dataset(labeled_df, config=cfg_42)

        self.assertTrue(res_a.validation.is_valid)
        self.assertEqual(res_a.train_df["Id"].tolist(), res_b.train_df["Id"].tolist())
        self.assertEqual(res_a.val_df["Id"].tolist(), res_b.val_df["Id"].tolist())
        self.assertEqual(res_a.test_df["Id"].tolist(), res_b.test_df["Id"].tolist())

        # Ratios ~ 70 / 15 / 15
        self.assertAlmostEqual(len(res_a.train_df) / 200, 0.70, delta=0.03)
        self.assertAlmostEqual(len(res_a.val_df) / 200, 0.15, delta=0.03)
        self.assertAlmostEqual(len(res_a.test_df) / 200, 0.15, delta=0.03)

        # Stratification drift stays tightly bounded
        self.assertLess(res_a.summary["max_class_drift_pct_points"], 3.0)

        # Different seed produces different split assignments
        res_99 = split_dataset(labeled_df, config=SplittingConfig(random_seed=99))
        self.assertNotEqual(res_a.train_df["Id"].tolist(), res_99.train_df["Id"].tolist())

    def test_duplicate_text_normalization_and_no_leakage(self) -> None:
        df = _make_synthetic_reviews(60, seed=5)
        # Inject normalized-text duplicates (case, extra spaces, NFKC full-width)
        # and ensure punctuation differences stay distinct
        df.loc[0, "Text"] = "Great coffee taste!"
        df.loc[1, "Text"] = "  great   coffee\ttaste! "
        df.loc[2, "Text"] = "Ｇｒｅａｔ coffee taste!"  # NFKC normalizes fullwidth ASCII
        df.loc[3, "Text"] = "Great coffee taste"  # different punctuation -> separate group

        labeled = apply_label_engineering(df).df
        res = split_dataset(labeled, config=SplittingConfig(random_seed=42))
        self.assertTrue(res.validation.is_valid)

        # Rows 0, 1, 2 must all land in the exact same split
        split_map = {}
        for name, sdf in [("train", res.train_df), ("val", res.val_df), ("test", res.test_df)]:
            for row_id in sdf["Id"].tolist():
                split_map[row_id] = name
        self.assertEqual(split_map[1], split_map[2])
        self.assertEqual(split_map[2], split_map[3])
        self.assertEqual(res.validation.checks["normalized_text_overlap_count"], 0)
        self.assertEqual(res.validation.checks["group_id_overlap_count"], 0)
        # Verify original Text column was NOT mutated
        self.assertEqual(
            pd.concat([res.train_df, res.val_df, res.test_df]).sort_values("Id")["Text"].tolist(),
            df["Text"].tolist(),
        )

    def test_missing_and_empty_texts_do_not_merge_into_shared_group(self) -> None:
        df = _make_synthetic_reviews(24, seed=11)
        df["Score"] = [1] * 6 + [3] * 6 + [5] * 12
        df["Text"] = df["Text"].astype("object")
        df.loc[0:5, "Text"] = ["", "   ", None, "", "\t\n", None]
        labeled = apply_label_engineering(
            df, config=LabelEngineeringConfig(empty_text_policy="keep")
        ).df

        group_ids, isolated_cnt, _ = build_group_keys(labeled["Text"])
        self.assertEqual(isolated_cnt, 6)
        # First 6 rows must each have 6 distinct group IDs
        self.assertEqual(len(set(group_ids[:6].tolist())), 6)

        res = split_dataset(labeled)
        self.assertTrue(res.validation.is_valid)
        self.assertEqual(res.summary["group_statistics"]["isolated_missing_or_empty_text_rows"], 6)

    def test_conflicting_label_duplicate_group_kept_intact_and_reported(self) -> None:
        df = _make_synthetic_reviews(40, seed=19)
        df["Score"] = [1] * 10 + [3] * 8 + [5] * 22
        # Create a 4-row duplicate group with conflicting Scores (1, 3, 5, 5)
        for idx, sc in zip([0, 1, 2, 3], [1, 3, 5, 5]):
            df.loc[idx, "Text"] = "Identical review text with mixed scores."
            df.loc[idx, "Score"] = sc

        labeled = apply_label_engineering(df).df
        res = split_dataset(labeled, config=SplittingConfig(random_seed=42))
        self.assertTrue(res.validation.is_valid)
        self.assertEqual(res.validation.status, "PASSED_WITH_WARNINGS")
        self.assertTrue(any("conflicting sentiment labels" in w for w in res.validation.warnings))
        self.assertEqual(res.validation.checks["conflicting_label_groups"], 1)
        self.assertEqual(res.validation.checks["conflicting_label_rows"], 4)
        gstats = res.summary["group_statistics"]
        self.assertGreaterEqual(gstats["conflicting_label_groups"], 1)
        self.assertGreaterEqual(gstats["conflicting_score_groups"], 1)
        self.assertEqual(gstats["conflicting_label_rows"], 4)

        # Confirm all 4 conflicting rows remained in the same split with original labels intact
        containing_splits = [
            name
            for name, sdf in [("train", res.train_df), ("val", res.val_df), ("test", res.test_df)]
            if set([1, 2, 3, 4]).issubset(set(sdf["Id"].tolist()))
        ]
        self.assertEqual(len(containing_splits), 1)
        # Verify original conflicting labels were neither removed nor relabeled
        combined_ids = pd.concat([res.train_df, res.val_df, res.test_df])
        conflict_subset = combined_ids[combined_ids["Id"].isin([1, 2, 3, 4])].sort_values("Id")
        self.assertEqual(conflict_subset["Score"].tolist(), [1, 3, 5, 5])
        self.assertEqual(
            conflict_subset["sentiment"].tolist(),
            ["Negative", "Neutral", "Positive", "Positive"],
        )

    def test_small_dataset_rare_classes_and_large_group(self) -> None:
        # Minimum 3 groups with 1 row per class: impossible under require_all_classes_in_splits=True,
        # permitted with explicit missing-class warnings under require_all_classes_in_splits=False
        tiny = _make_synthetic_reviews(3)
        tiny["Score"] = [1, 3, 5]
        tiny_labeled = apply_label_engineering(tiny).df
        with self.assertRaises(ValueError):
            split_dataset(tiny_labeled, config=SplittingConfig(require_all_classes_in_splits=True))

        tiny_res = split_dataset(
            tiny_labeled, config=SplittingConfig(require_all_classes_in_splits=False)
        )
        self.assertTrue(tiny_res.validation.is_valid)
        self.assertEqual(tiny_res.validation.status, "PASSED_WITH_WARNINGS")
        self.assertEqual(len(tiny_res.train_df), 1)
        self.assertEqual(len(tiny_res.val_df), 1)
        self.assertEqual(len(tiny_res.test_df), 1)

        # Feasible rare class (3 Neutral groups out of 60): all 3 classes represented in all 3 splits!
        rare_df = _make_synthetic_reviews(60, seed=2)
        rare_df["Score"] = [5] * 50 + [1] * 7 + [3] * 3
        rare_labeled = apply_label_engineering(rare_df).df
        rare_res = split_dataset(
            rare_labeled, config=SplittingConfig(require_all_classes_in_splits=True)
        )
        self.assertTrue(rare_res.validation.is_valid)
        self.assertTrue(rare_res.validation.checks["all_source_classes_present_in_all_splits"])
        for split_df in (rare_res.train_df, rare_res.val_df, rare_res.test_df):
            self.assertEqual(set(split_df["sentiment"].unique()), {"Negative", "Neutral", "Positive"})
        self.assertEqual(
            len(rare_res.train_df) + len(rare_res.val_df) + len(rare_res.test_df), 60
        )

        # Large group (25 identical rows out of 50 = 50% in one group)
        large_grp_df = _make_synthetic_reviews(50, seed=3)
        large_grp_df.loc[0:24, "Text"] = "Mass-duplicated template review across products."
        large_grp_df.loc[0:24, "Score"] = 5
        # Ensure at least 3 distinct groups per class so 3-class coverage is feasible
        large_grp_df.loc[25:27, "Score"] = 1
        large_grp_df.loc[28:30, "Score"] = 3
        large_grp_df.loc[31:49, "Score"] = 5
        large_labeled = apply_label_engineering(large_grp_df).df
        large_res = split_dataset(large_labeled)
        self.assertTrue(large_res.validation.is_valid)
        self.assertEqual(large_res.validation.checks["normalized_text_overlap_count"], 0)
        # All 25 rows of the large group must be in a single split
        in_train = (large_res.train_df["Text"] == "Mass-duplicated template review across products.").sum()
        in_val = (large_res.val_df["Text"] == "Mass-duplicated template review across products.").sum()
        in_test = (large_res.test_df["Text"] == "Mass-duplicated template review across products.").sum()
        self.assertEqual(sorted([int(in_train), int(in_val), int(in_test)]), [0, 0, 25])

    def test_f01_non_unique_index_in_splitting_and_validation(self) -> None:
        df_a = _make_synthetic_reviews(30, seed=41)
        df_b = _make_synthetic_reviews(30, seed=42)
        df_b["Id"] = np.arange(31, 61, dtype=np.int64)
        df_b["Text"] = [f"Second batch distinct review {i}." for i in range(30)]
        # Concatenate without ignore_index -> duplicate index labels 0..29 appear twice!
        dup_idx_df = pd.concat([df_a, df_b], ignore_index=False)
        self.assertFalse(dup_idx_df.index.is_unique)

        labeled = apply_label_engineering(dup_idx_df).df
        self.assertFalse(labeled.index.is_unique)

        res = split_dataset(labeled, config=SplittingConfig(random_seed=42))
        self.assertTrue(res.validation.is_valid)
        self.assertEqual(res.validation.status, "PASSED_WITH_WARNINGS")
        self.assertFalse(res.validation.checks["input_index_is_unique"])
        self.assertEqual(res.validation.checks["positional_row_overlap_count"], 0)
        self.assertEqual(res.validation.checks["id_overlap_count"], 0)
        self.assertEqual(len(res.train_df) + len(res.val_df) + len(res.test_df), 60)

        # Verify StratifiedGroupKFold also handles duplicate indices cleanly
        res_kf = split_dataset(
            labeled,
            config=SplittingConfig(
                strategy="stratified_group_kfold",
                n_splits_kfold=5,
                kfold_allocation=(3, 1, 1),
                train_ratio=0.60,
                val_ratio=0.20,
                test_ratio=0.20,
                require_all_classes_in_splits=False,
            ),
        )
        self.assertTrue(res_kf.validation.is_valid)
        self.assertEqual(res_kf.validation.checks["positional_row_overlap_count"], 0)

        # Verify actual row leakage IS still caught on a duplicate-index DataFrame
        full_with_grp = pd.concat([res.train_df, res.val_df, res.test_df])
        leaked_val = pd.concat([res.val_df, res.train_df.iloc[[0]]])
        bad_res = validate_splits(
            full_with_grp, res.train_df, leaked_val, res.test_df, config=SplittingConfig()
        )
        self.assertFalse(bad_res.is_valid)
        self.assertGreater(bad_res.checks["id_overlap_count"], 0)

    def test_f02_empty_text_keep_policy_with_duplicate_metadata_and_leakage_protection(self) -> None:
        df = _make_synthetic_reviews(45, seed=55)
        # Ensure balanced classes across normal reviews
        df["Score"] = [1] * 10 + [3] * 10 + [5] * 25

        # Case 1: Identical non-ID metadata with empty string "" (rows 0, 1, 2)
        for idx in (1, 2):
            for col in ("ProductId", "UserId", "ProfileName", "Time", "Summary", "Score"):
                df.loc[idx, col] = df.loc[0, col]
        df["Text"] = df["Text"].astype("object")
        df.loc[[0, 1, 2], "Text"] = ""

        # Case 2: Identical non-ID metadata with whitespace-only "   " (rows 10, 11)
        for col in ("ProductId", "UserId", "ProfileName", "Time", "Summary", "Score"):
            df.loc[11, col] = df.loc[10, col]
        df.loc[[10, 11], "Text"] = "   "

        # Case 3: Identical non-ID metadata with missing None (rows 20, 21)
        for col in ("ProductId", "UserId", "ProfileName", "Time", "Summary", "Score"):
            df.loc[21, col] = df.loc[20, col]
        df.loc[[20, 21], "Text"] = None

        # Case 4: Unrelated empty-text rows with distinct metadata (rows 30, 31)
        df.loc[30, "Text"] = ""
        df.loc[31, "Text"] = None

        labeled = apply_label_engineering(
            df, config=LabelEngineeringConfig(empty_text_policy="keep")
        ).df
        res = split_dataset(labeled, config=SplittingConfig(random_seed=42))

        self.assertTrue(res.validation.is_valid)
        self.assertEqual(res.validation.checks["exact_non_id_record_overlap_count"], 0)
        self.assertEqual(res.validation.checks["group_id_overlap_count"], 0)
        self.assertEqual(res.summary["group_statistics"]["empty_or_missing_text_rows"], 9)
        self.assertEqual(res.summary["group_statistics"]["isolated_missing_or_empty_text_rows"], 2)
        self.assertEqual(res.summary["group_statistics"]["grouped_duplicate_empty_text_rows"], 7)

        # Verify each identical-metadata empty group landed atomically in a single split
        split_lookup = {}
        for sname, sdf in [("train", res.train_df), ("val", res.val_df), ("test", res.test_df)]:
            for rid in sdf["Id"].tolist():
                split_lookup[rid] = sname
        self.assertEqual(len({split_lookup[1], split_lookup[2], split_lookup[3]}), 1)
        self.assertEqual(split_lookup[11], split_lookup[12])
        self.assertEqual(split_lookup[21], split_lookup[22])

        # Verify exact-record overlap validation is STILL active (manually splitting an identical empty row fails)
        full_with_grp = pd.concat([res.train_df, res.val_df, res.test_df]).sort_index()
        # Move row Id=1 (from the 3-row identical empty group) into another split without changing total count
        target_sname = split_lookup[1]
        other_sname = "val" if target_sname != "val" else "test"
        smap = {"train": res.train_df.copy(), "val": res.val_df.copy(), "test": res.test_df.copy()}
        moved_row = smap[target_sname][smap[target_sname]["Id"] == 1].copy()
        moved_row["text_group_id"] = 999999  # bypass group_id check to prove exact-record check catches it
        smap[target_sname] = smap[target_sname][smap[target_sname]["Id"] != 1]
        smap[other_sname] = pd.concat([smap[other_sname], moved_row])
        bad_exact = validate_splits(
            full_with_grp, smap["train"], smap["val"], smap["test"], config=SplittingConfig()
        )
        self.assertFalse(bad_exact.is_valid)
        self.assertGreater(bad_exact.checks["exact_non_id_record_overlap_count"], 0)

    def test_f03_stratification_feasibility_single_class_absent_class_and_kfold_checks(self) -> None:
        # 1. Single-class dataset works cleanly under both proportional and K-Fold strategies
        single_df = _make_synthetic_reviews(30, seed=71)
        single_df["Score"] = 5
        single_labeled = apply_label_engineering(single_df).df
        res_single_prop = split_dataset(
            single_labeled, config=SplittingConfig(require_all_classes_in_splits=True)
        )
        self.assertTrue(res_single_prop.validation.is_valid)
        self.assertTrue(res_single_prop.validation.checks["all_source_classes_present_in_all_splits"])

        res_single_kf = split_dataset(
            single_labeled,
            config=SplittingConfig(
                strategy="stratified_group_kfold",
                n_splits_kfold=10,
                kfold_allocation=(7, 2, 1),
                train_ratio=0.70,
                val_ratio=0.20,
                test_ratio=0.10,
                require_all_classes_in_splits=True,
            ),
        )
        self.assertTrue(res_single_kf.validation.is_valid)

        # 2. Two-class dataset (Neutral absent from source): does NOT require Neutral
        two_cls_df = _make_synthetic_reviews(40, seed=72)
        two_cls_df["Score"] = [1] * 12 + [5] * 28
        two_cls_labeled = apply_label_engineering(two_cls_df).df
        res_two = split_dataset(
            two_cls_labeled, config=SplittingConfig(require_all_classes_in_splits=True)
        )
        self.assertTrue(res_two.validation.is_valid)
        self.assertEqual(set(res_two.train_df["sentiment"].unique()), {"Negative", "Positive"})
        self.assertEqual(set(res_two.val_df["sentiment"].unique()), {"Negative", "Positive"})
        self.assertEqual(set(res_two.test_df["sentiment"].unique()), {"Negative", "Positive"})

        # 3. One-member class: impossible under require_all_classes_in_splits=True, allowed with warning when False
        one_member_df = _make_synthetic_reviews(30, seed=73)
        one_member_df["Score"] = [5] * 20 + [1] * 9 + [3] * 1
        one_member_labeled = apply_label_engineering(one_member_df).df
        with self.assertRaises(ValueError) as ctx:
            split_dataset(one_member_labeled, config=SplittingConfig(require_all_classes_in_splits=True))
        self.assertIn("Neutral", str(ctx.exception))

        res_one_perm = split_dataset(
            one_member_labeled, config=SplittingConfig(require_all_classes_in_splits=False)
        )
        self.assertTrue(res_one_perm.validation.is_valid)
        self.assertEqual(res_one_perm.validation.status, "PASSED_WITH_WARNINGS")
        self.assertFalse(res_one_perm.validation.checks["all_source_classes_present_in_all_splits"])
        self.assertTrue(len(res_one_perm.validation.checks["missing_classes_by_split"]) >= 2)

        # 4. Insufficient groups per class for StratifiedGroupKFold detected BEFORE execution
        few_cls_df = _make_synthetic_reviews(40, seed=74)
        few_cls_df["Score"] = [5] * 24 + [1] * 12 + [3] * 4  # only 4 Neutral groups for 10 folds
        few_cls_labeled = apply_label_engineering(few_cls_df).df
        with self.assertRaises(ValueError) as kf_ctx:
            split_dataset(
                few_cls_labeled,
                config=SplittingConfig(
                    strategy="stratified_group_kfold",
                    n_splits_kfold=10,
                    kfold_allocation=(7, 2, 1),
                    train_ratio=0.70,
                    val_ratio=0.20,
                    test_ratio=0.10,
                    require_all_classes_in_splits=True,
                ),
            )
        self.assertIn("infeasible", str(kf_ctx.exception).lower())
        self.assertIn("Neutral", str(kf_ctx.exception))

        # 5. Missing class in val/test caught explicitly by validate_splits() under require_all_classes_in_splits=True
        base_res = split_dataset(
            few_cls_labeled, config=SplittingConfig(require_all_classes_in_splits=True)
        )
        full_with_grp = pd.concat([base_res.train_df, base_res.val_df, base_res.test_df]).sort_index()
        # Move all Neutral rows from val into train -> val now misses Neutral while preserving row counts/groups
        val_neutrals = base_res.val_df[base_res.val_df["sentiment"] == "Neutral"]
        tr_plus = pd.concat([base_res.train_df, val_neutrals])
        va_minus = base_res.val_df[base_res.val_df["sentiment"] != "Neutral"]
        strict_val = validate_splits(
            full_with_grp,
            tr_plus,
            va_minus,
            base_res.test_df,
            config=SplittingConfig(require_all_classes_in_splits=True),
        )
        self.assertFalse(strict_val.is_valid)
        self.assertEqual(strict_val.status, "FAILED")
        self.assertEqual(strict_val.checks["missing_classes_by_split"], {"val": ["Neutral"]})

        perm_val = validate_splits(
            full_with_grp,
            tr_plus,
            va_minus,
            base_res.test_df,
            config=SplittingConfig(require_all_classes_in_splits=False),
        )
        self.assertTrue(perm_val.is_valid)
        self.assertEqual(perm_val.status, "PASSED_WITH_WARNINGS")

    def test_stratified_group_kfold_strategy_and_too_few_groups_error(self) -> None:
        df = _make_synthetic_reviews(120, seed=21)
        # Ensure >= 10 groups per class so 10-fold stratification is feasible
        df["Score"] = [1] * 20 + [3] * 20 + [5] * 80
        labeled = apply_label_engineering(df).df
        cfg_kf = SplittingConfig(
            strategy="stratified_group_kfold",
            n_splits_kfold=10,
            kfold_allocation=(7, 2, 1),
            train_ratio=0.70,
            val_ratio=0.20,
            test_ratio=0.10,
            require_all_classes_in_splits=True,
        )
        res_kf = split_dataset(labeled, config=cfg_kf)
        self.assertTrue(res_kf.validation.is_valid)
        self.assertEqual(res_kf.validation.checks["normalized_text_overlap_count"], 0)
        self.assertTrue(res_kf.validation.checks["all_source_classes_present_in_all_splits"])

        # Fewer than 3 groups raises ValueError
        too_few = _make_synthetic_reviews(4)
        too_few["Text"] = ["same a", "same a", "same b", "same b"]
        too_few_labeled = apply_label_engineering(too_few).df
        with self.assertRaises(ValueError):
            split_dataset(too_few_labeled)

        # Fewer groups than n_splits_kfold raises ValueError (no silent fallback)
        with self.assertRaises(ValueError):
            split_dataset(
                too_few_labeled,
                config=SplittingConfig(
                    strategy="stratified_group_kfold",
                    n_splits_kfold=20,
                    kfold_allocation=(14, 3, 3),
                ),
            )

    def test_invalid_split_config_and_missing_columns(self) -> None:
        for kwargs in [
            {"train_ratio": 0.8, "val_ratio": 0.2, "test_ratio": 0.2},
            {"train_ratio": 0.0, "val_ratio": 0.5, "test_ratio": 0.5},
            {"train_ratio": -0.1, "val_ratio": 0.6, "test_ratio": 0.5},
            {"strategy": "random_split"},
        ]:
            with self.assertRaises(ValueError):
                SplittingConfig(**kwargs)

        with self.assertRaises(ValueError):
            NormalizationConfig(unicode_form="BAD")
        with self.assertRaises(ValueError):
            NormalizationConfig(preserve_punctuation=False)

        df = _make_synthetic_reviews(10)
        labeled = apply_label_engineering(df).df
        with self.assertRaises(ValueError):
            split_dataset(labeled.drop(columns=["Text"]))
        with self.assertRaises(ValueError):
            split_dataset(labeled.drop(columns=["sentiment"]))

    def test_validate_splits_catches_leakage_and_accounting_errors(self) -> None:
        df = _make_synthetic_reviews(30)
        labeled = apply_label_engineering(df).df
        cfg = SplittingConfig()
        res = split_dataset(labeled, config=cfg)

        full_with_grp = pd.concat([res.train_df, res.val_df, res.test_df]).sort_index()
        # Inject row overlap between train and val
        leaked_val = pd.concat([res.val_df, res.train_df.iloc[[0]]])
        bad_val_res = validate_splits(
            full_with_grp, res.train_df, leaked_val, res.test_df, config=cfg
        )
        self.assertFalse(bad_val_res.is_valid)
        self.assertGreater(bad_val_res.checks["row_index_overlap_count"], 0)
        self.assertGreater(bad_val_res.checks["normalized_text_overlap_count"], 0)


class TestPhase03IntegrationAndConfig(unittest.TestCase):
    """Integration tests covering end-to-end Phase 03 execution and artifact loading."""

    def test_project_config_loads_cleanly(self) -> None:
        lbl_cfg = load_label_config()
        spl_cfg = load_splitting_config()
        self.assertEqual(lbl_cfg.source_column, "Score")
        self.assertEqual(lbl_cfg.target_column, "sentiment")
        self.assertEqual(lbl_cfg.encoded_target_column, "label")
        self.assertEqual(lbl_cfg.label_encoding, {"Negative": 0, "Neutral": 1, "Positive": 2})
        self.assertFalse(lbl_cfg.allow_string_scores)
        self.assertTrue(spl_cfg.require_all_classes_in_splits)
        self.assertAlmostEqual(spl_cfg.train_ratio + spl_cfg.val_ratio + spl_cfg.test_ratio, 1.0)
        self.assertEqual(spl_cfg.random_seed, 42)

    def test_end_to_end_pipeline_with_exclusions_and_artifact_reload(self) -> None:
        df = _make_synthetic_reviews(80, seed=42)
        # Add 2 invalid/missing score rows and 3 duplicate text groups (including a conflict)
        df.loc[0, "Score"] = 99  # invalid score -> excluded under policy="exclude"
        df.loc[1, "Text"] = "Shared duplicate review across products."
        df.loc[2, "Text"] = "  shared duplicate review across products. "
        df.loc[2, "Score"] = 1
        df.loc[1, "Score"] = 5

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            lbl_cfg = LabelEngineeringConfig(
                invalid_score_policy="exclude",
                output_path="DataSet/processed/labeled_reviews.parquet",
                metrics_path="reports/metrics/phase03_label_summary.json",
            )
            spl_cfg = SplittingConfig(
                random_seed=42,
                output_dir="DataSet/processed",
                metrics_path="reports/metrics/phase03_split_summary.json",
            )

            res = run_phase03_pipeline(
                df=df,
                project_root=tmp_root,
                label_config=lbl_cfg,
                split_config=spl_cfg,
                validate_input=False,  # synthetic df has Score=99 intentionally
                save_outputs=True,
            )

            self.assertTrue(res.labeling_result.validation.is_valid)
            self.assertTrue(res.split_result.validation.is_valid)
            self.assertEqual(len(res.labeling_result.df), 79)
            self.assertEqual(res.split_result.summary["excluded_before_splitting"], 1)

            for p in res.output_paths.values():
                self.assertTrue(p.exists(), msg=f"Missing saved output: {p}")

            # Verify JSON outputs are valid and dynamically populated
            split_json = json.loads(res.output_paths["split_metrics"].read_text(encoding="utf-8"))
            self.assertEqual(split_json["excluded_before_splitting"], 1)
            self.assertEqual(split_json["splits"]["full"]["row_count"], 79)

            # Verify downstream helper loads exact persisted DataFrames
            cfg_file = tmp_root / "cfg.yaml"
            cfg_file.write_text(
                "\n".join(
                    [
                        "huggingface:",
                        "  repo_id: 'dummy'",
                        "label_engineering:",
                        "  output_path: 'DataSet/processed/labeled_reviews.parquet'",
                        "splitting:",
                        "  output_dir: 'DataSet/processed'",
                    ]
                ),
                encoding="utf-8",
            )
            reloaded_labeled = load_phase03_labeled_data(config_path=cfg_file, project_root=tmp_root)
            tr, va, te = load_phase03_splits(config_path=cfg_file, project_root=tmp_root)

            self.assertEqual(len(reloaded_labeled), 79)
            self.assertEqual(len(tr) + len(va) + len(te), 79)
            self.assertIn("sentiment", tr.columns)
            self.assertIn("label", tr.columns)
            self.assertIn("text_group_id", tr.columns)
            self.assertIn("Score", tr.columns)

    def test_f01_end_to_end_pipeline_with_non_unique_index(self) -> None:
        df = _make_synthetic_reviews(60, seed=88)
        df["Score"] = [1] * 15 + [3] * 12 + [5] * 33
        df.index = [i % 15 for i in range(60)]
        self.assertFalse(df.index.is_unique)

        res = run_phase03_pipeline(
            df=df,
            label_config=LabelEngineeringConfig(),
            split_config=SplittingConfig(random_seed=42),
            validate_input=False,
            save_outputs=False,
        )
        self.assertTrue(res.labeling_result.validation.is_valid)
        self.assertTrue(res.split_result.validation.is_valid)
        self.assertEqual(
            len(res.split_result.train_df)
            + len(res.split_result.val_df)
            + len(res.split_result.test_df),
            60,
        )


if __name__ == "__main__":
    unittest.main()
