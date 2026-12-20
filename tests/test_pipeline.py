"""Comprehensive unit and application-level tests for Phase 10 Final Evaluation & Unified Inference."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.data.loader import PROJECT_ROOT
from src.pipeline.inference import UnifiedSentimentPredictor
from src.pipeline.train import run_phase10_final_evaluation, select_final_project_model


class TestPhase10FinalEvaluationAndUnifiedInference(unittest.TestCase):
    """Tests validation-only final selection, non-equivalent scope handling, manifest reload, and edge cases."""

    def test_validation_only_selection_and_scope_separation(self) -> None:
        # Candidate A: full_dataset, val_f1=0.71, higher test_f1=0.60
        # Candidate B: full_dataset, val_f1=0.73, lower test_f1=0.99 (test must NEVER be used!)
        # Candidate C: controlled_sample, val_f1=0.80 -> separated by data_scope when prefer_full_dataset_scope=True
        entries = [
            {
                "phase": "Phase 05",
                "model_family": "traditional_ml",
                "model_id": "lr_full",
                "model_name": "LogisticRegression",
                "is_phase_winner": True,
                "data_scope": "full_dataset",
                "val_samples": 85268,
                "val_f1_macro": 0.71,
                "val_f1_weighted": 0.87,
                "val_accuracy": 0.88,
                "test_f1_macro": 0.99,
                "val_predict_time_sec": 0.04,
                "reloadable_artifact_ready": True,
                "artifact_references": {},
            },
            {
                "phase": "Phase 05",
                "model_family": "traditional_ml",
                "model_id": "svc_full",
                "model_name": "LinearSVC",
                "is_phase_winner": True,
                "data_scope": "full_dataset",
                "val_samples": 85268,
                "val_f1_macro": 0.73,
                "val_f1_weighted": 0.88,
                "val_accuracy": 0.885,
                "test_f1_macro": 0.50,
                "val_predict_time_sec": 0.05,
                "reloadable_artifact_ready": True,
                "artifact_references": {},
            },
            {
                "phase": "Phase 08",
                "model_family": "transformer",
                "model_id": "distilbert_sample",
                "model_name": "DistilBERT Sample",
                "is_phase_winner": True,
                "data_scope": "controlled_sample",
                "val_samples": 5000,
                "val_f1_macro": 0.80,
                "val_f1_weighted": 0.89,
                "val_accuracy": 0.89,
                "test_f1_macro": None,
                "val_predict_time_sec": 4.5,
                "reloadable_artifact_ready": True,
                "artifact_references": {},
            },
        ]
        winner, rationale = select_final_project_model(entries, prefer_full_dataset_scope=True)
        self.assertEqual(winner["model_id"], "svc_full")
        self.assertFalse(rationale["test_metrics_used_in_selection"])
        self.assertTrue(rationale["non_equivalent_scopes_detected"])
        self.assertEqual(rationale["leaders_by_scope"]["controlled_sample"]["model_id"], "distilbert_sample")

    def test_end_to_end_manifest_export_reload_and_application_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            p04_dir = tmp_root / "DataSet" / "processed" / "phase04"
            models_dir = tmp_root / "reports" / "models"
            p04_dir.mkdir(parents=True)
            models_dir.mkdir(parents=True)

            train_texts = [
                "terrible awful stale broken waste",
                "bad horrible defective disappointed",
                "okay average ordinary acceptable",
                "decent moderate fine standard",
                "amazing delicious fresh great love",
                "excellent wonderful fantastic perfect",
            ]
            y_train = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
            vec = TfidfVectorizer().fit(train_texts)
            X_tr = sp.csr_matrix(vec.transform(train_texts))
            clf = LogisticRegression(max_iter=200, random_state=42).fit(X_tr, y_train)

            joblib.dump(vec, p04_dir / "tfidf_vectorizer.joblib")
            sp.save_npz(p04_dir / "X_test_tfidf.npz", X_tr)
            np.save(p04_dir / "y_test.npy", y_train)
            joblib.dump(clf, models_dir / "best_traditional_ml_model.joblib")
            (models_dir / "best_model_metadata.json").write_text(
                json.dumps({"selected_run_id": "logistic_regression__tuned", "class_names": {"0": "Negative", "1": "Neutral", "2": "Positive"}}),
                encoding="utf-8",
            )

            synthetic_entry = [
                {
                    "phase": "Phase 05",
                    "model_family": "traditional_ml",
                    "model_id": "logistic_regression__tuned",
                    "model_name": "Logistic Regression (tuned)",
                    "is_phase_winner": True,
                    "data_scope": "full_dataset",
                    "val_samples": 6,
                    "val_f1_macro": 0.90,
                    "val_f1_weighted": 0.90,
                    "val_accuracy": 0.90,
                    "val_f1_negative": 0.90,
                    "val_f1_neutral": 0.90,
                    "val_f1_positive": 0.90,
                    "test_f1_macro": None,
                    "test_f1_weighted": None,
                    "test_accuracy": None,
                    "parameter_count": None,
                    "train_time_sec": 0.1,
                    "val_predict_time_sec": 0.01,
                    "model_size_mb": 0.05,
                    "device": "cpu",
                    "reloadable_artifact_ready": True,
                    "artifact_references": {
                        "model_path": "reports/models/best_traditional_ml_model.joblib",
                        "vectorizer_path": "DataSet/processed/phase04/tfidf_vectorizer.joblib",
                        "metadata_path": "reports/models/best_model_metadata.json",
                        "data_config_path": "configs/data_config.yaml",
                    },
                    "status": "COMPLETED",
                }
            ]

            p10_out = run_phase10_final_evaluation(
                project_root=tmp_root,
                entries_override=synthetic_entry,
                save_outputs=True,
            )
            manifest_path = p10_out["output_paths"]["manifest_json"]
            self.assertTrue(manifest_path.exists())
            self.assertTrue(p10_out["output_paths"]["comparison_csv"].exists())

            # Reload UnifiedSentimentPredictor solely from manifest and test all Section 11.5 inputs
            predictor = UnifiedSentimentPredictor.from_final_manifest(manifest_path=manifest_path, project_root=tmp_root)
            test_cases = [
                "Terrible awful broken stale waste of money!",  # clearly negative
                "Okay average ordinary item, nothing special.",  # clearly neutral
                "Amazing delicious fresh coffee, love it!",  # clearly positive
                "",  # empty string
                "   \t\n  ",  # whitespace-only
                "ok",  # very short
                " ".join(["great fresh delicious coffee"] * 120),  # long review
            ]
            batch_out = predictor.predict(test_cases)
            self.assertEqual(batch_out["n_samples"], 7)
            self.assertFalse(batch_out["single_input"])
            for idx, rec in enumerate(batch_out["records"]):
                self.assertIn(rec["predicted_class"], (0, 1, 2))
                self.assertIn(rec["predicted_label"], ("Negative", "Neutral", "Positive"))
                self.assertIsNotNone(rec["confidence"])
                if idx in (3, 4):
                    self.assertTrue(rec["is_empty_or_whitespace"])
                else:
                    self.assertFalse(rec["is_empty_or_whitespace"])

            # Single-string prediction
            single_out = predictor.predict("Amazing delicious fresh!")
            self.assertTrue(single_out["single_input"])
            self.assertEqual(single_out["n_samples"], 1)

            # Invalid inputs raise clear errors
            with self.assertRaises(ValueError):
                predictor.predict([])
            with self.assertRaises(TypeError):
                predictor.predict(None)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                predictor.predict(["valid", 999])  # type: ignore[list-item]

            # Missing manifest gives actionable FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                UnifiedSentimentPredictor.from_final_manifest(manifest_path=tmp_root / "missing.json", project_root=tmp_root)

            # CLI predict.py test
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.pipeline.predict",
                    "--project-root",
                    str(tmp_root),
                    "--manifest",
                    str(manifest_path),
                    "--text",
                    "Amazing delicious fresh coffee!",
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            cli_payload = json.loads(proc.stdout)
            self.assertEqual(len(cli_payload["records"]), 1)


if __name__ == "__main__":
    unittest.main()
