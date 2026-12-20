"""Unit tests for Phase 09 Comprehensive Error Analysis (metrics, calibration, length buckets, disagreement)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluation.error_analysis import (
    analyze_cross_model_disagreements,
    analyze_single_model_errors,
    run_phase09_error_analysis,
)
from src.evaluation.metrics import (
    build_unified_prediction_records,
    compute_confidence_and_calibration_summary,
)


class TestPhase09ErrorAnalysis(unittest.TestCase):
    """Tests for unified prediction schema, empirical class difficulty, calibration, and ID-aligned disagreement."""

    def test_unified_schema_per_class_difficulty_confidence_and_length_buckets(self) -> None:
        ids = np.arange(100, 112)
        # Neutral (1) intentionally gets 0/4 right (100% error rate), Negative (0) gets 3/4, Positive (2) gets 4/4
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
        y_pred = np.array([0, 0, 0, 1, 2, 2, 0, 2, 2, 2, 2, 2], dtype=np.int64)
        probs = np.array(
            [
                [0.90, 0.05, 0.05],
                [0.85, 0.10, 0.05],
                [0.70, 0.20, 0.10],
                [0.20, 0.75, 0.05],  # wrong low-conf
                [0.05, 0.10, 0.85],  # wrong high-conf!
                [0.05, 0.05, 0.90],  # wrong high-conf!
                [0.82, 0.10, 0.08],  # wrong high-conf!
                [0.15, 0.25, 0.60],  # wrong low-conf
                [0.02, 0.03, 0.95],
                [0.05, 0.05, 0.90],
                [0.10, 0.15, 0.75],
                [0.05, 0.10, 0.85],
            ],
            dtype=np.float64,
        )
        texts = ["short review " * (i + 1) for i in range(12)]
        df = build_unified_prediction_records(
            sample_ids=ids,
            y_true=y_true,
            y_pred=y_pred,
            model_name="TestNeuralModel",
            probabilities=probs,
            texts=texts,
        )
        self.assertIn("Id", df.columns)
        self.assertIn("confidence", df.columns)
        self.assertNotIn("UserId", df.columns)
        self.assertNotIn("ProfileName", df.columns)

        rep = analyze_single_model_errors(df, high_conf_threshold=0.80)
        self.assertEqual(rep["total_errors"], 5)
        # Empirically proved hardest class is Neutral (100% error rate, F1=0.0)
        self.assertEqual(rep["per_class_analysis"]["empirically_hardest_class_by_error_rate"], "Neutral")
        self.assertEqual(rep["per_class_analysis"]["empirically_hardest_class_by_f1"], "Neutral")

        cal = rep["confidence_and_calibration"]
        self.assertTrue(cal["probability_available"])
        self.assertEqual(cal["quadrant_counts"]["incorrect_high_confidence"], 3)
        self.assertEqual(cal["quadrant_counts"]["incorrect_low_confidence"], 2)
        self.assertEqual(cal["quadrant_counts"]["correct_high_confidence"], 5)
        self.assertEqual(cal["quadrant_counts"]["correct_low_confidence"], 2)
        self.assertGreaterEqual(cal["expected_calibration_error_ece"], 0.0)

        # Non-probabilistic model (e.g. LinearSVC) handled gracefully without fabricating probabilities
        df_margin = build_unified_prediction_records(ids, y_true, y_pred, model_name="MarginSVC", probabilities=None)
        cal_margin = compute_confidence_and_calibration_summary(df_margin)
        self.assertFalse(cal_margin["probability_available"])

    def test_cross_model_disagreement_and_full_phase09_runner(self) -> None:
        ids = np.array([1, 2, 3, 4, 5, 6])
        y_true = np.array([0, 1, 2, 0, 1, 2])
        df_trad = build_unified_prediction_records(
            ids, y_true, np.array([0, 2, 2, 0, 2, 2]), model_name="Phase05_LinearSVC", texts=["a b"] * 6
        )
        probs_trf = np.tile(np.array([[0.1, 0.2, 0.7]]), (6, 1))
        df_trf = build_unified_prediction_records(
            ids, y_true, np.array([0, 1, 2, 1, 1, 2]), model_name="Phase08_DistilBERT", probabilities=probs_trf, texts=["a b"] * 6
        )

        dis = analyze_cross_model_disagreements(
            {"Phase05_LinearSVC": df_trad, "Phase08_DistilBERT": df_trf},
            family_tags={"Phase05_LinearSVC": "traditional_ml", "Phase08_DistilBERT": "transformer"},
        )
        self.assertTrue(dis["available"])
        self.assertEqual(dis["aligned_sample_count"], 6)
        cmp_pair = dis["cross_family_comparisons"]["traditional_ml_vs_transformer"]
        # ID 4: trad=0 (right), trf=1 (wrong) -> traditional wins 1
        # IDs 2, 5: trf=1 (right), trad=2 (wrong) -> transformer wins 2
        self.assertEqual(cmp_pair["traditional_correct_transformer_wrong_count"], 1)
        self.assertEqual(cmp_pair["transformer_correct_traditional_wrong_count"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            out = run_phase09_error_analysis(
                project_root=tmp_root,
                predictions_by_model={"Phase05_LinearSVC": df_trad, "Phase08_DistilBERT": df_trf},
                family_tags={"Phase05_LinearSVC": "traditional_ml", "Phase08_DistilBERT": "transformer"},
                save_outputs=True,
            )
            self.assertTrue(out["output_paths"]["summary_json"].exists())
            self.assertTrue(out["output_paths"]["figure_confusion_grid"].exists())
            self.assertTrue(out["output_paths"]["figure_disagreement"].exists())


if __name__ == "__main__":
    unittest.main()
