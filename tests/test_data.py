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
    check_required_columns,
    validate_dataset,
    validate_helpfulness,
    validate_id_column,
    validate_score_column,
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
    """Tests covering all requirements of ``src.data.validation``."""

    def test_valid_dataframe_passes(self) -> None:
        df = _make_valid_df()
        result = validate_dataset(df, config_path=None)

        self.assertIsInstance(result, ValidationResult)
        self.assertTrue(result.is_valid, msg=result.summary())
        self.assertEqual(result.errors, [])
        self.assertEqual(result.warnings, [])
        self.assertEqual(result.stats["structure"]["n_rows"], 5)
        self.assertEqual(result.stats["structure"]["n_columns"], 10)
        self.assertTrue(result.stats["id"]["is_unique"])
        self.assertEqual(result.stats["score"]["unique_valid_values"], [1, 2, 3, 4, 5])
        self.assertEqual(result.stats["helpfulness"]["zero_denominator_count"], 1)
        self.assertIn("PASSED", result.summary())

    def test_non_dataframe_and_empty_dataframe_fail(self) -> None:
        res_not_df = validate_dataset([{"Id": 1}], config_path=None)
        self.assertFalse(res_not_df.is_valid)
        self.assertTrue(any("Expected a pandas DataFrame" in e for e in res_not_df.errors))

        empty_df = _make_valid_df().iloc[0:0]
        res_empty = validate_dataset(empty_df, config_path=None)
        self.assertFalse(res_empty.is_valid)
        self.assertTrue(any("empty" in e.lower() for e in res_empty.errors))

    def test_missing_required_columns(self) -> None:
        df = _make_valid_df().drop(columns=["Score", "Text"])
        result = validate_dataset(df, config_path=None)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.stats["columns"]["missing_columns"], ["Score", "Text"])
        self.assertTrue(any("Missing required columns" in e for e in result.errors))

        errs, warns, stats = check_required_columns(
            _make_valid_df().assign(ExtraCol=1),
        )
        self.assertEqual(errs, [])
        self.assertEqual(stats["extra_columns"], ["ExtraCol"])
        self.assertEqual(len(warns), 1)

    def test_missing_values_critical_vs_optional(self) -> None:
        # Missing in optional columns (Summary, ProfileName) -> warnings only
        df_opt = _make_valid_df()
        df_opt.loc[0, "Summary"] = None
        df_opt.loc[1, "ProfileName"] = np.nan
        res_opt = validate_dataset(df_opt, config_path=None)
        self.assertTrue(res_opt.is_valid, msg=res_opt.summary())
        self.assertEqual(res_opt.stats["missing_values"]["per_column"]["Summary"]["missing_count"], 1)
        self.assertEqual(
            res_opt.stats["missing_values"]["per_column"]["ProfileName"]["missing_count"], 1
        )
        self.assertTrue(any("Summary" in w for w in res_opt.warnings))

        # Missing in critical column (Text, ProductId) -> errors
        df_crit = _make_valid_df()
        df_crit.loc[2, "Text"] = None
        df_crit.loc[3, "ProductId"] = None
        res_crit = validate_dataset(df_crit, config_path=None)
        self.assertFalse(res_crit.is_valid)
        self.assertTrue(any("Text" in e for e in res_crit.errors))
        self.assertTrue(any("ProductId" in e for e in res_crit.errors))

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

        # Non-numeric and boolean scores
        df_mixed = _make_valid_df()
        df_mixed["Score"] = pd.Series([1, "five", True, 4, 5], dtype="object")
        errs, _, stats = validate_score_column(df_mixed)
        self.assertGreater(len(errs), 0)
        self.assertEqual(stats["non_numeric_count"], 2)

    def test_duplicate_ids(self) -> None:
        df = _make_valid_df()
        df.loc[1, "Id"] = 1
        result = validate_dataset(df, config_path=None)

        self.assertFalse(result.is_valid)
        self.assertFalse(result.stats["id"]["is_unique"])
        self.assertEqual(result.stats["id"]["duplicate_count"], 1)
        self.assertTrue(any("not unique" in e for e in result.errors))

    def test_duplicate_rows_and_duplicate_text(self) -> None:
        df_base = _make_valid_df()
        # Exact duplicate row (also triggers duplicate Id error and exact duplicate warning)
        df_exact = pd.concat([df_base, df_base.iloc[[0]]], ignore_index=True)
        res_exact = validate_dataset(df_exact, config_path=None)
        self.assertFalse(res_exact.is_valid)  # duplicate Id
        self.assertEqual(res_exact.stats["duplicates"]["exact_duplicate_rows"], 1)
        self.assertTrue(any("exact duplicate" in w.lower() for w in res_exact.warnings))

        # Unique Id, identical Text across different products -> warning, still structurally valid
        df_dup_text = _make_valid_df()
        df_dup_text.loc[4, "Text"] = df_dup_text.loc[0, "Text"]
        res_text = validate_dataset(df_dup_text, config_path=None)
        self.assertTrue(res_text.is_valid, msg=res_text.summary())
        self.assertEqual(res_text.stats["duplicates"]["duplicate_text_rows"], 1)
        self.assertTrue(any("duplicate 'text'" in w.lower() for w in res_text.warnings))

    def test_invalid_helpfulness_relationships(self) -> None:
        # Numerator > Denominator
        df_gt = _make_valid_df()
        df_gt.loc[0, "HelpfulnessNumerator"] = 3
        df_gt.loc[0, "HelpfulnessDenominator"] = 1
        res_gt = validate_dataset(df_gt, config_path=None)
        self.assertFalse(res_gt.is_valid)
        self.assertEqual(res_gt.stats["helpfulness"]["numerator_gt_denominator_count"], 1)
        self.assertTrue(any("HelpfulnessNumerator > HelpfulnessDenominator" in e for e in res_gt.errors))

        # Negative helpfulness counts
        df_neg = _make_valid_df()
        df_neg.loc[1, "HelpfulnessNumerator"] = -1
        df_neg.loc[2, "HelpfulnessDenominator"] = -2
        errs, _, stats = validate_helpfulness(df_neg)
        self.assertGreater(len(errs), 0)
        self.assertEqual(stats["numerator_negative"], 1)
        self.assertEqual(stats["denominator_negative"], 1)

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

    def test_input_dataframe_is_not_modified(self) -> None:
        df = _make_valid_df()
        df.loc[0, "Summary"] = None
        df.loc[1, "Text"] = "   "
        df.loc[2, "HelpfulnessNumerator"] = 5
        df.loc[2, "HelpfulnessDenominator"] = 2
        snapshot = df.copy(deep=True)

        _ = validate_dataset(df, config_path=None)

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
