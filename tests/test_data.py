"""Unit tests for data loading configuration and data validation utilities.

All tests run on small synthetic DataFrames and temporary files without
downloading the full Hugging Face dataset. Compatible with both ``unittest``
and ``pytest``.
"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.data.loader import (
    compute_file_sha256,
    get_dataset_metadata,
    load_data_config,
    verify_file_checksum,
)
from src.data.validation import (
    ValidationResult,
    analyze_duplicates,
    analyze_missing_values,
    build_validation_checks_table,
    check_required_columns,
    validate_dataset,
    validate_helpfulness,
    validate_id_column,
    validate_numeric_non_negative,
    validate_score_column,
    validate_time_column,
)


def _make_valid_df() -> pd.DataFrame:
    """Create a small, clean synthetic Amazon Reviews DataFrame."""
    return pd.DataFrame(
        {
            "Id": [1, 2, 3, 4, 5],
            "ProductId": ["P001", "P002", "P003", "P004", "P005"],
            "UserId": ["U001", "U002", "U003", "U004", "U005"],
            "ProfileName": ["Alice", "Bob", "Carol", "Dave", "Eve"],
            "HelpfulnessNumerator": [0, 1, 2, 0, 5],
            "HelpfulnessDenominator": [0, 2, 2, 1, 5],
            "Score": [1, 2, 3, 4, 5],
            "Time": [1303862400, 1303948800, 1304035200, 1304121600, 1304208000],
            "Summary": [
                "Bad taste",
                "Below average",
                "Okay product",
                "Pretty good",
                "Excellent quality",
            ],
            "Text": [
                "Did not like this item at all.",
                "Not great, probably would not buy again.",
                "It is decent for the price.",
                "Good flavor and fast shipping.",
                "Amazing quality, highly recommended!",
            ],
        }
    )


class TestDataValidation(unittest.TestCase):
    """Tests covering validation rules, policy tiers, edge cases, and immutability."""

    def test_valid_dataframe_passes_cleanly(self) -> None:
        df = _make_valid_df()
        result = validate_dataset(df, config_path=None)

        self.assertIsInstance(result, ValidationResult)
        self.assertTrue(result.is_valid, msg=result.summary())
        self.assertFalse(result.has_warnings)
        self.assertEqual(result.status, "PASSED")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.warnings, [])
        self.assertEqual(result.stats["structure"]["n_rows"], 5)
        self.assertEqual(result.stats["structure"]["n_columns"], 10)
        self.assertTrue(result.stats["id"]["is_unique"])
        self.assertEqual(result.stats["score"]["unique_valid_values"], [1, 2, 3, 4, 5])
        self.assertEqual(result.stats["helpfulness"]["zero_denominator_count"], 1)
        self.assertIn("PASSED (0 errors, 0 warnings)", result.summary())
        serialized = result.to_dict()
        self.assertEqual(serialized["status"], "PASSED")
        self.assertFalse(serialized["has_warnings"])

    def test_non_dataframe_empty_and_duplicate_column_names_fail(self) -> None:
        res_not_df = validate_dataset([{"Id": 1}], config_path=None)
        self.assertFalse(res_not_df.is_valid)
        self.assertEqual(res_not_df.status, "FAILED")
        self.assertTrue(any("Expected a pandas DataFrame" in e for e in res_not_df.errors))

        empty_df = _make_valid_df().iloc[0:0]
        res_empty = validate_dataset(empty_df, config_path=None)
        self.assertFalse(res_empty.is_valid)
        self.assertEqual(res_empty.status, "FAILED")
        self.assertTrue(any("empty" in e.lower() for e in res_empty.errors))

        dup_col_df = pd.DataFrame([[1, 2]], columns=["Id", "Id"])
        res_dup_col = validate_dataset(dup_col_df, config_path=None)
        self.assertFalse(res_dup_col.is_valid)
        self.assertTrue(any("Duplicate column names" in e for e in res_dup_col.errors))

    def test_missing_required_columns_and_extra_columns(self) -> None:
        df = _make_valid_df().drop(columns=["Score", "Text"])
        result = validate_dataset(df, config_path=None)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.status, "FAILED")
        self.assertEqual(result.stats["columns"]["missing_columns"], ["Score", "Text"])
        self.assertTrue(any("Missing required columns" in e for e in result.errors))

        df_extra = _make_valid_df().assign(ExtraCol=1)
        errs, warns, stats = check_required_columns(df_extra)
        self.assertEqual(errs, [])
        self.assertEqual(stats["extra_columns"], ["ExtraCol"])
        self.assertEqual(len(warns), 1)

        res_extra = validate_dataset(df_extra, config_path=None)
        self.assertTrue(res_extra.is_valid)
        self.assertTrue(res_extra.has_warnings)
        self.assertEqual(res_extra.status, "PASSED_WITH_WARNINGS")

    def test_missing_values_critical_vs_optional(self) -> None:
        # Missing in optional columns (Summary, ProfileName) -> warnings only, structurally valid
        df_opt = _make_valid_df()
        df_opt.loc[0, "Summary"] = None
        df_opt.loc[1, "ProfileName"] = np.nan
        res_opt = validate_dataset(df_opt, config_path=None)
        self.assertTrue(res_opt.is_valid, msg=res_opt.summary())
        self.assertTrue(res_opt.has_warnings)
        self.assertEqual(res_opt.status, "PASSED_WITH_WARNINGS")
        self.assertEqual(res_opt.stats["missing_values"]["per_column"]["Summary"]["missing_count"], 1)
        self.assertEqual(
            res_opt.stats["missing_values"]["per_column"]["ProfileName"]["missing_count"], 1
        )
        self.assertTrue(any("Summary" in w for w in res_opt.warnings))
        self.assertTrue(any("ProfileName" in w for w in res_opt.warnings))

        # Missing in critical columns (Text, ProductId, UserId) -> hard errors
        df_crit = _make_valid_df()
        df_crit.loc[2, "Text"] = None
        df_crit.loc[3, "ProductId"] = None
        df_crit.loc[4, "UserId"] = None
        res_crit = validate_dataset(df_crit, config_path=None)
        self.assertFalse(res_crit.is_valid)
        self.assertEqual(res_crit.status, "FAILED")
        self.assertTrue(any("Text" in e for e in res_crit.errors))
        self.assertTrue(any("ProductId" in e for e in res_crit.errors))
        self.assertTrue(any("UserId" in e for e in res_crit.errors))

    def test_missing_score_values_cause_error(self) -> None:
        df_missing_score = _make_valid_df()
        df_missing_score["Score"] = [1.0, np.nan, 3.0, 4.0, 5.0]
        result = validate_dataset(df_missing_score, config_path=None)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.status, "FAILED")
        self.assertEqual(result.stats["score"]["missing_count"], 1)
        self.assertEqual(result.stats["missing_values"]["per_column"]["Score"]["missing_count"], 1)
        self.assertTrue(any("Score" in e and "missing" in e for e in result.errors))

    def test_invalid_score_values(self) -> None:
        # Out of range (0 and 6)
        df_range = _make_valid_df()
        df_range.loc[0, "Score"] = 0
        df_range.loc[1, "Score"] = 6
        res_range = validate_dataset(df_range, config_path=None)
        self.assertFalse(res_range.is_valid)
        self.assertEqual(res_range.stats["score"]["out_of_range_count"], 2)

        # Non-integer float score
        df_float = _make_valid_df()
        df_float["Score"] = [1.0, 2.5, 3.0, 4.0, 5.0]
        res_float = validate_dataset(df_float, config_path=None)
        self.assertFalse(res_float.is_valid)
        self.assertEqual(res_float.stats["score"]["non_integer_count"], 1)

        # Non-numeric, boolean, and infinite scores
        df_mixed = _make_valid_df()
        df_mixed["Score"] = pd.Series([1, "five", True, np.inf, 5], dtype="object")
        errs, _, stats = validate_score_column(df_mixed)
        self.assertGreater(len(errs), 0)
        self.assertEqual(stats["non_numeric_count"], 3)

        # Pure boolean dtype Score column
        df_bool = _make_valid_df()
        df_bool["Score"] = [True, False, True, True, False]
        res_bool = validate_dataset(df_bool, config_path=None)
        self.assertFalse(res_bool.is_valid)
        self.assertEqual(res_bool.stats["score"]["non_numeric_count"], 5)

    def test_duplicate_and_missing_ids(self) -> None:
        df_dup = _make_valid_df()
        df_dup.loc[1, "Id"] = 1
        result = validate_dataset(df_dup, config_path=None)

        self.assertFalse(result.is_valid)
        self.assertFalse(result.stats["id"]["is_unique"])
        self.assertEqual(result.stats["id"]["duplicate_count"], 1)
        self.assertTrue(any("not unique" in e for e in result.errors))

        df_null_id = _make_valid_df()
        df_null_id["Id"] = [1.0, np.nan, 3.0, 4.0, 5.0]
        res_null = validate_dataset(df_null_id, config_path=None)
        self.assertFalse(res_null.is_valid)
        self.assertFalse(res_null.stats["id"]["is_unique"])
        self.assertEqual(res_null.stats["id"]["missing_count"], 1)

    def test_duplicate_rows_cross_product_and_conflicting_scores(self) -> None:
        df_base = _make_valid_df()
        # Exact duplicate row -> duplicate Id error + exact duplicate warning
        df_exact = pd.concat([df_base, df_base.iloc[[0]]], ignore_index=True)
        res_exact = validate_dataset(df_exact, config_path=None)
        self.assertFalse(res_exact.is_valid)
        self.assertEqual(res_exact.stats["duplicates"]["exact_duplicate_rows"], 1)
        self.assertTrue(any("exact duplicate" in w.lower() for w in res_exact.warnings))

        # Construct controlled same-product (1) + cross-product (2) duplicates on identical (UserId, Time, Text)
        # Row 0: U001, P001, T0, Text0
        # Row 5: U001, P001, T0, Text0 -> same-product duplicate
        # Row 6: U001, P998, T0, Text0 -> cross-product duplicate #1
        # Row 7: U001, P999, T0, Text0 -> cross-product duplicate #2 (with conflicting Score)
        extra_rows = pd.DataFrame(
            {
                "Id": [6, 7, 8],
                "ProductId": ["P001", "P998", "P999"],
                "UserId": ["U001", "U001", "U001"],
                "ProfileName": ["Alice", "Alice", "Alice"],
                "HelpfulnessNumerator": [0, 0, 0],
                "HelpfulnessDenominator": [0, 0, 0],
                "Score": [1, 1, 4],
                "Time": [1303862400, 1303862400, 1303862400],
                "Summary": ["Bad taste", "Bad taste", "Bad taste"],
                "Text": [
                    df_base.loc[0, "Text"],
                    df_base.loc[0, "Text"],
                    df_base.loc[0, "Text"],
                ],
            }
        )
        df_multi = pd.concat([df_base, extra_rows], ignore_index=True)
        res_multi = validate_dataset(df_multi, config_path=None)

        self.assertTrue(res_multi.is_valid, msg=res_multi.summary())
        self.assertEqual(res_multi.status, "PASSED_WITH_WARNINGS")
        dstats = res_multi.stats["duplicates"]
        self.assertEqual(dstats["exact_duplicate_rows"], 0)
        self.assertEqual(dstats["composite_duplicate_rows"], 1)  # same-product
        self.assertEqual(dstats["duplicate_user_time_text_rows"], 3)  # total (UserId, Time, Text)
        self.assertEqual(dstats["cross_product_duplicate_rows"], 2)  # 3 - 1 = 2 cross-product
        self.assertEqual(dstats["cross_product_review_groups"], 1)
        self.assertEqual(dstats["conflicting_score_text_count"], 1)
        self.assertTrue(any("conflicting" in w.lower() or "multiple distinct" in w.lower() for w in res_multi.warnings))

    def test_helpfulness_policy_warning_vs_strict_error_and_hard_errors(self) -> None:
        # Numerator > Denominator under default policy (strict_helpfulness=False):
        # structurally valid with explicit data-quality warning
        df_gt = _make_valid_df()
        df_gt.loc[0, "HelpfulnessNumerator"] = 3
        df_gt.loc[0, "HelpfulnessDenominator"] = 1

        res_default = validate_dataset(df_gt, config_path=None)
        self.assertTrue(res_default.is_valid, msg=res_default.summary())
        self.assertTrue(res_default.has_warnings)
        self.assertEqual(res_default.status, "PASSED_WITH_WARNINGS")
        self.assertEqual(res_default.errors, [])
        self.assertEqual(res_default.stats["helpfulness"]["numerator_gt_denominator_count"], 1)
        self.assertTrue(
            any("HelpfulnessNumerator > HelpfulnessDenominator" in w for w in res_default.warnings)
        )

        # Same DataFrame under strict_helpfulness=True -> hard Error (is_valid=False)
        res_strict = validate_dataset(df_gt, config_path=None, strict_helpfulness=True)
        self.assertFalse(res_strict.is_valid)
        self.assertEqual(res_strict.status, "FAILED")
        self.assertTrue(
            any("HelpfulnessNumerator > HelpfulnessDenominator" in e for e in res_strict.errors)
        )

        # Negative, missing, or non-numeric helpfulness counts are ALWAYS hard errors
        df_neg = _make_valid_df()
        df_neg.loc[1, "HelpfulnessNumerator"] = -1
        df_neg.loc[2, "HelpfulnessDenominator"] = -2
        res_neg = validate_dataset(df_neg, config_path=None, strict_helpfulness=False)
        self.assertFalse(res_neg.is_valid)
        self.assertEqual(res_neg.stats["helpfulness"]["numerator_negative"], 1)
        self.assertEqual(res_neg.stats["helpfulness"]["denominator_negative"], 1)

        df_null_help = _make_valid_df()
        df_null_help["HelpfulnessDenominator"] = [0.0, np.nan, 2.0, 1.0, 5.0]
        errs_null, _, stats_null = validate_helpfulness(df_null_help, strict_helpfulness=False)
        self.assertGreater(len(errs_null), 0)
        self.assertEqual(stats_null["denominator_missing"], 1)

    def test_empty_whitespace_and_malformed_text(self) -> None:
        df = _make_valid_df()
        df["Text"] = pd.Series(
            ["", "   \t\n  ", 12345, "Valid review text.", "Another review."],
            dtype="object",
        )
        df.loc[0, "Summary"] = "   "

        errs, warns, stats = analyze_missing_values(df)
        self.assertEqual(errs, [])
        text_stats = stats["per_column"]["Text"]
        self.assertEqual(text_stats["missing_count"], 0)
        self.assertEqual(text_stats["empty_string_count"], 1)
        self.assertEqual(text_stats["whitespace_only_count"], 1)
        self.assertEqual(text_stats["non_string_value_count"], 1)
        self.assertEqual(stats["per_column"]["Summary"]["whitespace_only_count"], 1)
        self.assertTrue(any("non-string" in w for w in warns))
        self.assertTrue(any("empty or whitespace-only" in w for w in warns))

        # Verify via validate_dataset: structurally valid with warnings
        res = validate_dataset(df, config_path=None)
        self.assertTrue(res.is_valid)
        self.assertEqual(res.status, "PASSED_WITH_WARNINGS")

    def test_time_and_negative_numeric_edge_cases(self) -> None:
        df_bad_time = _make_valid_df()
        df_bad_time.loc[0, "Time"] = 0
        errs_t, warns_t, stats_t = validate_time_column(df_bad_time)
        self.assertEqual(errs_t, [])
        self.assertEqual(stats_t["non_positive_count"], 1)
        self.assertEqual(len(warns_t), 1)

        df_neg_id = _make_valid_df()
        df_neg_id.loc[0, "Id"] = -5
        errs_neg, _, stats_neg = validate_numeric_non_negative(df_neg_id)
        self.assertGreater(len(errs_neg), 0)
        self.assertEqual(stats_neg["negative_counts"]["Id"], 1)

    def test_dynamic_checks_table_reflects_input_changes(self) -> None:
        clean_res = validate_dataset(_make_valid_df(), config_path=None)
        clean_table = build_validation_checks_table(clean_res)
        score_row_clean = clean_table.loc[clean_table["Check"].str.startswith("Score Integrity")].iloc[0]
        self.assertEqual(score_row_clean["Classification"], "Pass")

        bad_df = _make_valid_df()
        bad_df.loc[0, "Score"] = 9
        bad_df.loc[1, "Summary"] = None
        bad_res = validate_dataset(bad_df, config_path=None)
        bad_table = build_validation_checks_table(bad_res)
        score_row_bad = bad_table.loc[bad_table["Check"].str.startswith("Score Integrity")].iloc[0]
        opt_row_bad = bad_table.loc[bad_table["Check"].str.startswith("Missing Optional")].iloc[0]
        self.assertEqual(score_row_bad["Classification"], "Error")
        self.assertIn("out-of-range=1", score_row_bad["Result"])
        self.assertEqual(opt_row_bad["Classification"], "Warning")
        self.assertIn("Summary: 1", opt_row_bad["Result"])

    def test_input_dataframe_is_not_modified(self) -> None:
        df = _make_valid_df()
        df.loc[0, "Summary"] = None
        df.loc[1, "Text"] = "   "
        df.loc[2, "HelpfulnessNumerator"] = 5
        df.loc[2, "HelpfulnessDenominator"] = 2
        snapshot = df.copy(deep=True)

        _ = validate_dataset(df, config_path=None)
        _ = validate_dataset(df, config_path=None, strict_helpfulness=True)

        assert_frame_equal(df, snapshot, check_dtype=True, check_exact=True)


class TestDataConfigLoader(unittest.TestCase):
    """Tests for configuration loading without network calls."""

    def test_load_project_data_config(self) -> None:
        cfg = load_data_config()
        self.assertIn("huggingface", cfg)
        hf = cfg["huggingface"]
        self.assertEqual(hf["repo_id"], "nadammdouh/amazon-reviews-dataset")
        self.assertEqual(hf["filename"], "Amazon Customer Reviews.csv")
        self.assertRegex(hf["revision"], r"^[0-9a-fA-F]{40}$")
        self.assertIn("sha256", hf)
        self.assertIn("strict_helpfulness", cfg["validation"])
        self.assertFalse(cfg["validation"]["strict_helpfulness"])

        meta = get_dataset_metadata()
        self.assertEqual(meta["revision"], hf["revision"])

    def test_checksum_helpers_on_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sample = Path(tmpdir) / "sample.csv"
            payload = b"Id,Score,Text\n1,5,Great\n"
            sample.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()

            self.assertEqual(compute_file_sha256(sample), expected)
            self.assertTrue(verify_file_checksum(sample, expected))
            self.assertFalse(verify_file_checksum(sample, "0" * 64))

    def test_missing_huggingface_section_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_cfg = Path(tmpdir) / "bad.yaml"
            bad_cfg.write_text("other: 123\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_data_config(bad_cfg)


if __name__ == "__main__":
    unittest.main()
