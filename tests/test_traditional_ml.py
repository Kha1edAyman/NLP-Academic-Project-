"""Automated unit, leakage-proof, CLI, and integration tests for Phase 05 Traditional ML."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.data.loader import PROJECT_ROOT, compute_file_sha256
from src.features.vectorizer import TfidfConfig, save_sparse_matrix, save_vectorizer
from src.models.model_evaluation import (
    build_comparison_table,
    evaluate_predictions,
    summarize_error_patterns,
)
from src.models.model_selection import select_best_model, tune_model
from src.models.model_training import (
    DEFAULT_MODEL_CONFIG_PATH,
    ArtifactConfig,
    BaselineConfig,
    DataIntegrationConfig,
    ModelSpecConfig,
    Phase05Config,
    Phase05DataBundle,
    ReportsConfig,
    TrainedModelResult,
    TrainingConfig,
    load_model_config,
    train_and_evaluate_model,
    train_baseline_model,
    train_default_models,
    validate_phase05_data,
)
from src.models.traditional_ml import (
    TraditionalMLPredictor,
    load_phase05_artifacts,
    load_selected_model,
    predict_cleaned_texts,
    run_phase05_pipeline,
    save_phase05_metrics_reports,
    save_selected_model_artifacts,
)
from src.preprocessing.text_processor import Phase04Config, run_phase04_pipeline


def _make_synthetic_text_splits(n_per_class_train: int = 30, n_per_class_eval: int = 12) -> tuple[
    list[str], list[str], list[str], np.ndarray, np.ndarray, np.ndarray
]:
    """Create deterministic, separable 3-class cleaned text splits for fast unit tests."""
    neg_phrases = [
        "terrible product broken awful waste money never buy again",
        "horrible taste stale damaged package disappointed bad quality",
        "worst purchase do not recommend completely useless defective",
    ]
    neu_phrases = [
        "average item okay nothing special decent acceptable price",
        "it is fine moderate quality works as expected ordinary",
        "mediocre flavor neither great nor terrible standard product",
    ]
    pos_phrases = [
        "excellent quality delicious fresh love this product highly recommend",
        "amazing taste wonderful value best purchase happy customer",
        "great flavor fast shipping fantastic item five stars perfect",
    ]

    def _build(n_per_cls: int, offset: int, phrase_shift: int = 0) -> tuple[list[str], np.ndarray]:
        texts: list[str] = []
        labels: list[int] = []
        for idx in range(n_per_cls):
            tag = f"doc{offset + idx}"
            p_idx = idx + phrase_shift
            texts.append(f"{neg_phrases[p_idx % len(neg_phrases)]} {tag} neg{p_idx % 5}")
            labels.append(0)
            texts.append(f"{neu_phrases[p_idx % len(neu_phrases)]} {tag} neu{p_idx % 5}")
            labels.append(1)
            texts.append(f"{pos_phrases[p_idx % len(pos_phrases)]} {tag} pos{p_idx % 5}")
            labels.append(2)
        return texts, np.asarray(labels, dtype=np.int64)

    tr_texts, y_train = _build(n_per_class_train, offset=0, phrase_shift=0)
    va_texts, y_val = _build(n_per_class_eval, offset=1000, phrase_shift=0)
    te_texts, y_test = _build(n_per_class_eval, offset=2000, phrase_shift=1)
    return tr_texts, va_texts, te_texts, y_train, y_val, y_test


def _make_synthetic_bundle(
    n_per_class_train: int = 30,
    n_per_class_eval: int = 12,
) -> Phase05DataBundle:
    """Create a validated synthetic Phase 05 sparse CSR data bundle."""
    tr_texts, va_texts, te_texts, y_train, y_val, y_test = _make_synthetic_text_splits(
        n_per_class_train=n_per_class_train,
        n_per_class_eval=n_per_class_eval,
    )
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, dtype=np.float32)
    X_train = sp.csr_matrix(vec.fit_transform(tr_texts))
    X_val = sp.csr_matrix(vec.transform(va_texts))
    X_test = sp.csr_matrix(vec.transform(te_texts))
    val_summary = validate_phase05_data(X_train, X_val, X_test, y_train, y_val, y_test, vec)
    return Phase05DataBundle(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        vectorizer=vec,
        validation_summary=val_summary,
    )


def _make_fast_phase05_config(search_strategy: str = "validation") -> Phase05Config:
    """Build a small, fast Phase05Config for synthetic unit tests."""
    return Phase05Config(
        random_seed=42,
        data=DataIntegrationConfig(),
        training=TrainingConfig(
            primary_metric="f1_macro",
            search_strategy=search_strategy,
            cv_folds=3,
            n_jobs=1,
            max_search_candidates_per_model=8,
            refit_on_train_val=False,
        ),
        baseline=BaselineConfig(enabled=True, strategy="most_frequent"),
        models={
            "multinomial_nb": ModelSpecConfig(
                model_key="multinomial_nb",
                display_name="Multinomial Naive Bayes",
                enabled=True,
                default_params={"alpha": 1.0, "fit_prior": True},
                tune=True,
                param_grid={"alpha": [0.5, 1.0], "fit_prior": [True, False]},
            ),
            "complement_nb": ModelSpecConfig(
                model_key="complement_nb",
                display_name="Complement Naive Bayes",
                enabled=True,
                default_params={"alpha": 1.0, "norm": False},
                tune=True,
                param_grid={"alpha": [0.5, 1.0]},
            ),
            "logistic_regression": ModelSpecConfig(
                model_key="logistic_regression",
                display_name="Logistic Regression",
                enabled=True,
                default_params={"C": 1.0, "solver": "lbfgs", "max_iter": 200},
                tune=True,
                param_grid={"C": [0.5, 1.0], "class_weight": [None, "balanced"]},
            ),
            "linear_svc": ModelSpecConfig(
                model_key="linear_svc",
                display_name="Linear SVM (LinearSVC)",
                enabled=True,
                default_params={"C": 1.0, "max_iter": 1000, "dual": "auto"},
                tune=True,
                param_grid={"C": [0.5, 1.0], "class_weight": [None, "balanced"]},
            ),
        },
        artifacts=ArtifactConfig(),
        reports=ReportsConfig(),
    )


class TestPhase05DataValidationAndConfig(unittest.TestCase):
    """Tests for YAML config validation and Phase 04 sparse data validation."""

    def test_load_default_model_config_is_valid(self) -> None:
        cfg = load_model_config(DEFAULT_MODEL_CONFIG_PATH)
        self.assertEqual(cfg.random_seed, 42)
        self.assertEqual(cfg.training.primary_metric, "f1_macro")
        self.assertFalse(cfg.training.refit_on_train_val)
        self.assertEqual(cfg.data.expected_classes, (0, 1, 2))
        self.assertIn("multinomial_nb", cfg.models)
        self.assertIn("logistic_regression", cfg.models)
        self.assertIn("linear_svc", cfg.models)

    def test_invalid_config_rejections(self) -> None:
        with self.assertRaises(ValueError):
            TrainingConfig(refit_on_train_val=True).validate()
        with self.assertRaises(ValueError):
            TrainingConfig(primary_metric="not_a_metric").validate()
        with self.assertRaises(ValueError):
            TrainingConfig(search_strategy="random_leak").validate()
        with self.assertRaises(ValueError):
            ModelSpecConfig(model_key="unknown_algo", display_name="Bad").validate()

    def test_validate_phase05_data_accepts_valid_sparse_csr(self) -> None:
        bundle = _make_synthetic_bundle()
        summary = bundle.validation_summary
        self.assertTrue(summary["is_valid"])
        self.assertEqual(summary["status"], "PASSED")
        self.assertEqual(summary["vocabulary_size"], len(bundle.vectorizer.vocabulary_))
        self.assertEqual(summary["splits"]["train"]["format"], "csr")
        self.assertEqual(summary["splits"]["val"]["format"], "csr")
        self.assertEqual(summary["splits"]["test"]["format"], "csr")

    def test_validate_phase05_data_rejects_dense_and_corrupted_inputs(self) -> None:
        bundle = _make_synthetic_bundle()

        # 1. Dense matrix must be rejected
        with self.assertRaisesRegex(ValueError, "csr_matrix"):
            validate_phase05_data(
                bundle.X_train.toarray(),
                bundle.X_val,
                bundle.X_test,
                bundle.y_train,
                bundle.y_val,
                bundle.y_test,
                bundle.vectorizer,
            )

        # 2. Label row mismatch
        with self.assertRaisesRegex(ValueError, "Row mismatch"):
            validate_phase05_data(
                bundle.X_train,
                bundle.X_val,
                bundle.X_test,
                bundle.y_train[:-1],
                bundle.y_val,
                bundle.y_test,
                bundle.vectorizer,
            )

        # 3. Unexpected class label
        bad_y = bundle.y_val.copy()
        bad_y[0] = 99
        with self.assertRaisesRegex(ValueError, "unexpected class"):
            validate_phase05_data(
                bundle.X_train,
                bundle.X_val,
                bundle.X_test,
                bundle.y_train,
                bad_y,
                bundle.y_test,
                bundle.vectorizer,
            )

        # 4. Negative TF-IDF feature value
        neg_val = bundle.X_val.copy()
        neg_val.data[0] = -0.5
        with self.assertRaisesRegex(ValueError, "negative values"):
            validate_phase05_data(
                bundle.X_train,
                neg_val,
                bundle.X_test,
                bundle.y_train,
                bundle.y_val,
                bundle.y_test,
                bundle.vectorizer,
            )

        # 5. NaN in feature matrix
        nan_val = bundle.X_val.copy()
        nan_val.data[0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_phase05_data(
                bundle.X_train,
                nan_val,
                bundle.X_test,
                bundle.y_train,
                bundle.y_val,
                bundle.y_test,
                bundle.vectorizer,
            )

        # 6. Feature dimension mismatch
        wrong_dim = sp.csr_matrix(
            (np.array([1.0], dtype=np.float32), (np.array([0]), np.array([0]))),
            shape=(bundle.X_val.shape[0], bundle.X_val.shape[1] + 2),
            dtype=np.float32,
        )
        with self.assertRaisesRegex(ValueError, "feature count|Inconsistent feature dimensions"):
            validate_phase05_data(
                bundle.X_train,
                wrong_dim,
                bundle.X_test,
                bundle.y_train,
                bundle.y_val,
                bundle.y_test,
                bundle.vectorizer,
            )

        # 7. Aliased / duplicate splits
        with self.assertRaisesRegex(ValueError, "distinct objects|Duplicate split"):
            validate_phase05_data(
                bundle.X_train,
                bundle.X_train,
                bundle.X_test,
                bundle.y_train,
                bundle.y_train,
                bundle.y_test,
                bundle.vectorizer,
            )


class TestPhase05TrainingAndEvaluation(unittest.TestCase):
    """Tests for baseline, supported classifiers, metrics, and failure handling."""

    def test_all_supported_models_fit_predict_sparse_valid_classes(self) -> None:
        bundle = _make_synthetic_bundle()
        cfg = _make_fast_phase05_config()

        baseline = train_baseline_model(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val, cfg)
        defaults = train_default_models(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val, cfg)

        self.assertEqual(set(defaults.keys()), {"multinomial_nb", "complement_nb", "logistic_regression", "linear_svc"})
        for res in [baseline, *defaults.values()]:
            self.assertTrue(set(res.y_val_pred.tolist()).issubset({0, 1, 2}))
            self.assertEqual(len(res.y_val_pred), len(bundle.y_val))
            self.assertGreaterEqual(res.train_time_sec, 0.0)
            self.assertGreaterEqual(res.predict_time_sec, 0.0)
            self.assertEqual(res.fitted_on, "train_only")
            cm = np.asarray(res.val_metrics["confusion_matrix"])
            self.assertEqual(cm.shape, (3, 3))
            self.assertEqual(int(cm.sum()), len(bundle.y_val))

        # Every ML classifier should outperform DummyClassifier on separable synthetic text
        for mkey, res in defaults.items():
            self.assertGreater(
                res.val_metrics["f1_macro"],
                baseline.val_metrics["f1_macro"],
                f"{mkey} should beat DummyClassifier on separable synthetic text",
            )

    def test_evaluation_metrics_exact_macro_vs_weighted_f1(self) -> None:
        # 8 class-2 (all right), 1 class-0 (wrong -> pred 2), 1 class-1 (wrong -> pred 2)
        y_true = np.array([2, 2, 2, 2, 2, 2, 2, 2, 0, 1], dtype=np.int64)
        y_pred = np.array([2, 2, 2, 2, 2, 2, 2, 2, 2, 2], dtype=np.int64)
        metrics = evaluate_predictions(y_true, y_pred)

        # Accuracy = 8/10 = 0.8; F1(class 2) = 2 * (0.8 * 1.0) / 1.8 = 8/9 = 0.888889
        # Macro F1 = (0 + 0 + 8/9) / 3 = 8/27 = 0.296296
        # Weighted F1 = 0.8 * (8/9) = 0.711111
        self.assertAlmostEqual(metrics["accuracy"], 0.8, places=5)
        self.assertAlmostEqual(metrics["f1_macro"], 8.0 / 27.0, places=5)
        self.assertAlmostEqual(metrics["f1_weighted"], 0.8 * (8.0 / 9.0), places=5)
        self.assertEqual(len(metrics["confusion_matrix"]), 3)
        self.assertEqual(len(metrics["confusion_matrix"][0]), 3)

        err = summarize_error_patterns(y_true, y_pred)
        self.assertEqual(err["total_errors"], 2)
        self.assertEqual(err["total_correct"], 8)
        self.assertEqual(sum(p["count"] for p in err["top_confusion_pairs"]), 2)

    def test_training_failure_raises_with_context_and_convergence_warning_recorded(self) -> None:
        bundle = _make_synthetic_bundle()
        with self.assertRaises(ValueError):
            train_and_evaluate_model(
                model_key="multinomial_nb",
                display_name="Invalid Param Test",
                params={"nonexistent_param": 123},
                X_train=bundle.X_train,
                y_train=bundle.y_train,
                X_val=bundle.X_val,
                y_val=bundle.y_val,
            )

        # Invalid runtime hyperparameter value (alpha < 0) should raise RuntimeError from fit()
        with self.assertRaisesRegex(RuntimeError, "Training failed"):
            train_and_evaluate_model(
                model_key="multinomial_nb",
                display_name="Negative Alpha",
                params={"alpha": -1.0},
                X_train=bundle.X_train,
                y_train=bundle.y_train,
                X_val=bundle.X_val,
                y_val=bundle.y_val,
            )

        # Force a ConvergenceWarning with max_iter=1 on LogisticRegression
        lr_res = train_and_evaluate_model(
            model_key="logistic_regression",
            display_name="Under-iterated LR",
            params={"C": 10.0, "solver": "lbfgs", "max_iter": 1},
            X_train=bundle.X_train,
            y_train=bundle.y_train,
            X_val=bundle.X_val,
            y_val=bundle.y_val,
        )
        self.assertFalse(lr_res.converged)
        self.assertTrue(any("ConvergenceWarning" in w for w in lr_res.warnings))


class TestPhase05SelectionAndLeakagePrevention(unittest.TestCase):
    """Tests for validation-only selection, tie breaking, reproducibility, and zero test leakage."""

    def test_selection_uses_validation_f1_macro_not_accuracy(self) -> None:
        # Model A: higher accuracy (0.85) & higher weighted F1 (0.82), lower macro F1 (0.55)
        # Model B: lower accuracy (0.78), higher macro F1 (0.74) -> MUST WIN!
        def _fake_result(
            run_id: str,
            key: str,
            f1_mac: float,
            f1_wgt: float,
            acc: float,
            tr_time: float,
            stage: str = "tuned",
            params: dict[str, Any] | None = None,
        ) -> TrainedModelResult:
            return TrainedModelResult(
                run_id=run_id,
                model_key=key,
                display_name=key,
                stage=stage,
                estimator=MultinomialNB(),
                params=dict(params or {}),
                val_metrics={
                    "accuracy": acc,
                    "precision_macro": f1_mac,
                    "recall_macro": f1_mac,
                    "f1_macro": f1_mac,
                    "f1_weighted": f1_wgt,
                    "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    "per_class": {},
                },
                y_val_pred=np.array([0, 1, 2], dtype=np.int64),
                train_time_sec=tr_time,
                predict_time_sec=0.01,
            )

        res_a = _fake_result("model_a__tuned", "model_a", f1_mac=0.55, f1_wgt=0.82, acc=0.85, tr_time=0.5)
        res_b = _fake_result("model_b__tuned", "model_b", f1_mac=0.74, f1_wgt=0.76, acc=0.78, tr_time=1.5)
        selection = select_best_model([res_a, res_b], primary_metric="f1_macro")
        self.assertEqual(selection.selected_result.run_id, "model_b__tuned")
        self.assertFalse(selection.ties_detected)

        # Test deterministic tie-breaking independent of wall-clock train_time_sec:
        # identical metrics -> broken by model_key, then canonical params, then run_id.
        tie_a_slow = _fake_result(
            "alpha_model__tuned", "alpha_model", f1_mac=0.80, f1_wgt=0.81, acc=0.82, tr_time=9.5, params={"alpha": 0.5}
        )
        tie_b_fast = _fake_result(
            "beta_model__tuned", "beta_model", f1_mac=0.80, f1_wgt=0.81, acc=0.82, tr_time=0.1, params={"alpha": 0.5}
        )
        sel_tie_1 = select_best_model([tie_a_slow, tie_b_fast], primary_metric="f1_macro")
        sel_tie_2 = select_best_model([tie_b_fast, tie_a_slow], primary_metric="f1_macro")
        self.assertTrue(sel_tie_1.ties_detected)
        self.assertEqual(sel_tie_1.selected_result.run_id, "alpha_model__tuned")
        self.assertEqual(sel_tie_2.selected_result.run_id, "alpha_model__tuned")

        # Same model_key & metrics, different train_time_sec -> canonical params decide winner deterministically
        param_tie_false_slow = _fake_result(
            "mnb__cand_2", "multinomial_nb", f1_mac=0.80, f1_wgt=0.81, acc=0.82, tr_time=5.0,
            params={"alpha": 0.5, "fit_prior": False},
        )
        param_tie_true_fast = _fake_result(
            "mnb__cand_1", "multinomial_nb", f1_mac=0.80, f1_wgt=0.81, acc=0.82, tr_time=0.05,
            params={"alpha": 0.5, "fit_prior": True},
        )
        sel_param_1 = select_best_model([param_tie_false_slow, param_tie_true_fast], primary_metric="f1_macro")
        sel_param_2 = select_best_model([param_tie_true_fast, param_tie_false_slow], primary_metric="f1_macro")
        self.assertEqual(sel_param_1.selected_result.params, {"alpha": 0.5, "fit_prior": False})
        self.assertEqual(sel_param_2.selected_result.params, {"alpha": 0.5, "fit_prior": False})

        comp_df = build_comparison_table([res_a.to_summary_dict(), res_b.to_summary_dict()], primary_metric="f1_macro")
        self.assertEqual(comp_df.iloc[0]["run_id"], "model_b__tuned")

        comp_tie_df = build_comparison_table(
            [param_tie_true_fast.to_summary_dict(), param_tie_false_slow.to_summary_dict()],
            primary_metric="f1_macro",
        )
        self.assertEqual(comp_tie_df.iloc[0]["run_id"], "mnb__cand_2")

    def test_test_split_never_influences_tuning_or_selection(self) -> None:
        bundle_1 = _make_synthetic_bundle()
        # Mutate ONLY y_test (permuting labels completely) while keeping X_train/y_train/X_val/y_val identical
        rng = np.random.default_rng(999)
        y_test_corrupted = rng.permutation(bundle_1.y_test)
        bundle_2 = Phase05DataBundle(
            X_train=bundle_1.X_train,
            X_val=bundle_1.X_val,
            X_test=bundle_1.X_test,
            y_train=bundle_1.y_train,
            y_val=bundle_1.y_val,
            y_test=y_test_corrupted,
            vectorizer=bundle_1.vectorizer,
            validation_summary=bundle_1.validation_summary,
        )
        cfg = _make_fast_phase05_config(search_strategy="validation")
        out_1 = run_phase05_pipeline(phase05_config=cfg, data_bundle=bundle_1, save_outputs=False)
        out_2 = run_phase05_pipeline(phase05_config=cfg, data_bundle=bundle_2, save_outputs=False)

        self.assertEqual(out_1.selection.selected_result.run_id, out_2.selection.selected_result.run_id)
        self.assertEqual(out_1.selection.selected_result.params, out_2.selection.selected_result.params)
        self.assertEqual(
            out_1.selection.selected_result.val_metrics["f1_macro"],
            out_2.selection.selected_result.val_metrics["f1_macro"],
        )
        self.assertFalse(out_1.summary["test_set_touched"])
        self.assertTrue(np.array_equal(out_1.selection.selected_result.y_val_pred, out_2.selection.selected_result.y_val_pred))

    def test_grid_cv_tuning_reproducible_and_respects_candidate_limit(self) -> None:
        bundle = _make_synthetic_bundle()
        cfg = _make_fast_phase05_config(search_strategy="grid_cv")
        spec = cfg.models["multinomial_nb"]

        t1 = tune_model(spec, bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val, cfg)
        t2 = tune_model(spec, bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val, cfg)

        self.assertEqual(t1.best_result.params, t2.best_result.params)
        self.assertEqual(t1.best_primary_score, t2.best_primary_score)
        self.assertIsNotNone(t1.best_result.cv_mean_score)

        # Exceeding candidate limit must raise ValueError
        tight_cfg = Phase05Config(
            random_seed=42,
            training=TrainingConfig(max_search_candidates_per_model=2),
            models={"multinomial_nb": spec},
        )
        with self.assertRaisesRegex(ValueError, "exceeding"):
            tune_model(spec, bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val, tight_cfg)


class TestPhase05PersistenceAndInference(unittest.TestCase):
    """Tests for joblib roundtrips, vectorizer compatibility, and predict_proba vs decision_function."""

    def test_persistence_roundtrip_and_probability_vs_decision_scores(self) -> None:
        bundle = _make_synthetic_bundle()
        vec = bundle.vectorizer
        vocab_before = dict(vec.vocabulary_)
        idf_before = vec.idf_.copy()

        # 1. Estimator WITH predict_proba (LogisticRegression)
        lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200, random_state=42)
        lr.fit(bundle.X_train, bundle.y_train)
        samples = [
            "excellent quality delicious fresh love this product",
            "terrible product broken awful waste money",
        ]
        res_lr = predict_cleaned_texts(samples, model=lr, vectorizer=vec)
        self.assertTrue(res_lr["supports_predict_proba"])
        self.assertEqual(res_lr["score_type"], "predict_proba")
        self.assertIsNotNone(res_lr["probabilities"])
        self.assertEqual(len(res_lr["probabilities"]), 2)
        for prob_dict in res_lr["probabilities"]:
            self.assertAlmostEqual(sum(prob_dict.values()), 1.0, places=4)
        self.assertEqual(res_lr["predicted_labels"][0], "Positive")
        self.assertEqual(res_lr["predicted_labels"][1], "Negative")

        # 2. Estimator WITHOUT predict_proba (LinearSVC) -> must NOT fabricate probabilities
        svc = LinearSVC(C=1.0, random_state=42, dual="auto")
        svc.fit(bundle.X_train, bundle.y_train)
        res_svc = predict_cleaned_texts(samples, model=svc, vectorizer=vec)
        self.assertFalse(res_svc["supports_predict_proba"])
        self.assertEqual(res_svc["score_type"], "decision_function")
        self.assertIsNone(res_svc["probabilities"])
        self.assertIsNotNone(res_svc["decision_scores"])
        self.assertIn("predict_proba", res_svc["probability_note"])

        # Vectorizer must NEVER have been refitted during inference
        self.assertEqual(vec.vocabulary_, vocab_before)
        self.assertTrue(np.array_equal(vec.idf_, idf_before))

        # 3. Full save/load roundtrip via TraditionalMLPredictor
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _make_fast_phase05_config()
            out = run_phase05_pipeline(
                phase05_config=cfg,
                project_root=tmp_path,
                data_bundle=bundle,
                save_outputs=True,
            )
            vec_path = save_vectorizer(vec, tmp_path / "tfidf_vectorizer.joblib")
            loaded_model = load_selected_model(out.output_paths["best_model"])
            reloaded_preds = loaded_model.predict(bundle.X_val)
            self.assertTrue(np.array_equal(reloaded_preds, out.selection.selected_result.y_val_pred))

            predictor = TraditionalMLPredictor.from_artifacts(
                model_path=out.output_paths["best_model"],
                vectorizer_path=vec_path,
                metadata_path=out.output_paths["best_model_metadata"],
            )
            single_pred = predictor.predict("amazing taste wonderful value best purchase")
            self.assertTrue(single_pred["single_input"])
            self.assertEqual(single_pred["n_samples"], 1)
            self.assertEqual(single_pred["predicted_labels"][0], "Positive")

            # Verify Phase 06 artifact loader
            cfg_yaml_path = tmp_path / "model_config.yaml"
            cfg_yaml_path.write_text(yaml.safe_dump({"phase05": cfg.to_dict()}), encoding="utf-8")
            p05_artifacts = load_phase05_artifacts(config_path=cfg_yaml_path, project_root=tmp_path)
            self.assertEqual(p05_artifacts["metadata"]["selected_run_id"], out.selection.selected_result.run_id)
            self.assertTrue(np.array_equal(p05_artifacts["val_predictions"], out.selection.selected_result.y_val_pred))
            self.assertIsNotNone(p05_artifacts["comparison_df"])

            # Verify shared save_phase05_metrics_reports helper (used by notebook Cell 17 and CLI)
            nb_root = tmp_path / "notebook_mirror"
            save_selected_model_artifacts(
                selection=out.selection,
                config=cfg,
                vectorizer=vec,
                error_analysis=out.error_analysis,
                project_root=nb_root,
                vectorizer_path=vec_path,
            )
            rep_paths, _ = save_phase05_metrics_reports(
                all_results=out.all_evaluated_results,
                comparison_df=out.comparison_df,
                tuning_summaries=out.tuning_summaries,
                selection=out.selection,
                error_analysis=out.error_analysis,
                data_validation=out.data_validation,
                config=cfg,
                project_root=nb_root,
            )
            self.assertEqual(
                set(rep_paths.keys()),
                {"comparison_csv", "summary_json", "tuning_json", "classification_reports_json"},
            )
            for p in rep_paths.values():
                self.assertTrue(p.exists() and p.stat().st_size > 0)
            nb_loaded = load_phase05_artifacts(config_path=cfg_yaml_path, project_root=nb_root)
            self.assertIsNotNone(nb_loaded["comparison_df"])
            self.assertIsNotNone(nb_loaded["summary"])
            self.assertIsNotNone(nb_loaded["tuning_results"])

    def test_inference_invalid_inputs_and_mismatched_vectorizer(self) -> None:
        bundle = _make_synthetic_bundle()
        nb = MultinomialNB().fit(bundle.X_train, bundle.y_train)

        with self.assertRaises(ValueError):
            predict_cleaned_texts([], model=nb, vectorizer=bundle.vectorizer)
        with self.assertRaises(TypeError):
            predict_cleaned_texts(None, model=nb, vectorizer=bundle.vectorizer)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            predict_cleaned_texts(["valid text", 123], model=nb, vectorizer=bundle.vectorizer)  # type: ignore[list-item]

        unfitted_vec = TfidfVectorizer()
        with self.assertRaisesRegex(ValueError, "fitted"):
            predict_cleaned_texts("good product", model=nb, vectorizer=unfitted_vec)

        different_vec = TfidfVectorizer().fit(["completely tiny vocab"])
        with self.assertRaisesRegex(ValueError, "Feature dimension mismatch"):
            predict_cleaned_texts("tiny vocab", model=nb, vectorizer=different_vec)


class TestPhase05CLIAndPhase04Integration(unittest.TestCase):
    """End-to-end integration tests connecting Phase 04 -> Phase 05 and testing the CLI."""

    def _create_temp_phase04_workspace(self, tmp_root: Path) -> tuple[Path, Path, dict[str, str]]:
        """Run Phase 04 on synthetic splits inside ``tmp_root`` and write a small model_config.yaml."""
        tr_texts, va_texts, te_texts, y_train, y_val, y_test = _make_synthetic_text_splits(
            n_per_class_train=20,
            n_per_class_eval=8,
        )
        label_to_sent = {0: "Negative", 1: "Neutral", 2: "Positive"}

        def _make_df(texts: list[str], labels: np.ndarray, start_id: int) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "Id": np.arange(start_id, start_id + len(texts), dtype=np.int64),
                    "Score": [1 if y == 0 else (3 if y == 1 else 5) for y in labels],
                    "Text": texts,
                    "sentiment": [label_to_sent[int(y)] for y in labels],
                    "label": labels,
                    "text_group_id": [f"g_{start_id + i}" for i in range(len(texts))],
                }
            )

        tr_df = _make_df(tr_texts, y_train, 1)
        va_df = _make_df(va_texts, y_val, 1000)
        te_df = _make_df(te_texts, y_test, 2000)

        # Write minimal Phase 04 data_config.yaml inside tmp_root
        data_cfg_path = tmp_root / "configs" / "data_config.yaml"
        data_cfg_path.parent.mkdir(parents=True, exist_ok=True)
        p04_cfg = Phase04Config(
            tfidf=TfidfConfig(ngram_range=(1, 2), min_df=1, max_df=1.0, max_features=500, dtype="float32"),
            output_dir="DataSet/processed/phase04",
            metrics_path="reports/metrics/phase04_preprocessing_summary.json",
            compute_token_stats=False,
        )
        raw_data_yaml = {
            "huggingface": {"repo_id": "synthetic", "filename": "synthetic.csv"},
            "preprocessing": {
                "id_column": p04_cfg.id_column,
                "target_column": p04_cfg.target_column,
                "encoded_target_column": p04_cfg.encoded_target_column,
                "score_column": p04_cfg.score_column,
                "group_column": p04_cfg.group_column,
                "compute_token_stats": False,
                "cleaning": p04_cfg.cleaning.to_dict(),
                "tokenizer": p04_cfg.tokenizer.to_dict(),
            },
            "feature_engineering": {
                "output_dir": p04_cfg.output_dir,
                "train_tfidf_filename": p04_cfg.train_tfidf_filename,
                "val_tfidf_filename": p04_cfg.val_tfidf_filename,
                "test_tfidf_filename": p04_cfg.test_tfidf_filename,
                "y_train_filename": p04_cfg.y_train_filename,
                "y_val_filename": p04_cfg.y_val_filename,
                "y_test_filename": p04_cfg.y_test_filename,
                "vectorizer_filename": p04_cfg.vectorizer_filename,
                "metadata_filename": p04_cfg.metadata_filename,
                "metrics_path": p04_cfg.metrics_path,
                "tfidf": p04_cfg.tfidf.to_dict(),
            },
        }
        data_cfg_path.write_text(yaml.safe_dump(raw_data_yaml), encoding="utf-8")

        p04_res = run_phase04_pipeline(
            train_df=tr_df,
            val_df=va_df,
            test_df=te_df,
            config_path=data_cfg_path,
            project_root=tmp_root,
            phase04_config=p04_cfg,
            save_outputs=True,
        )

        p05_cfg = _make_fast_phase05_config(search_strategy="validation")
        model_cfg_path = tmp_root / "configs" / "model_config.yaml"
        model_cfg_path.write_text(yaml.safe_dump({"phase05": p05_cfg.to_dict()}), encoding="utf-8")

        p04_hashes = {
            k: compute_file_sha256(p04_res.output_paths[k])
            for k in ("X_train_tfidf", "X_val_tfidf", "X_test_tfidf", "tfidf_vectorizer")
        }
        return data_cfg_path, model_cfg_path, p04_hashes

    def test_cli_help_works(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "run_phase05.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--config", proc.stdout)
        self.assertIn("--project-root", proc.stdout)
        self.assertIn("--no-save", proc.stdout)

    def test_cli_no_save_and_full_save_integration_with_phase04(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            _, model_cfg_path, p04_hashes_before = self._create_temp_phase04_workspace(tmp_root)

            # 1. Dry-run (--no-save) must succeed without creating reports/models/
            proc_dry = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "run_phase05.py"),
                    "--config",
                    str(model_cfg_path),
                    "--project-root",
                    str(tmp_root),
                    "--no-save",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_dry.returncode, 0, msg=proc_dry.stderr)
            self.assertIn("Dry-run mode (--no-save)", proc_dry.stdout)
            self.assertFalse((tmp_root / "reports" / "models").exists())

            # 2. Full save mode must produce model, metadata, CSV/JSON metrics, and 4 PNG figures
            proc_save = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "run_phase05.py"),
                    "--config",
                    str(model_cfg_path),
                    "--project-root",
                    str(tmp_root),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_save.returncode, 0, msg=proc_save.stderr)
            self.assertIn("Phase 05 Traditional Machine Learning Completed", proc_save.stdout)

            expected_files = [
                tmp_root / "reports" / "models" / "best_traditional_ml_model.joblib",
                tmp_root / "reports" / "models" / "best_model_metadata.json",
                tmp_root / "reports" / "models" / "best_model_config.json",
                tmp_root / "reports" / "models" / "best_model_val_predictions.npy",
                tmp_root / "reports" / "metrics" / "phase05_model_comparison.csv",
                tmp_root / "reports" / "metrics" / "phase05_traditional_ml_summary.json",
                tmp_root / "reports" / "metrics" / "phase05_tuning_results.json",
                tmp_root / "reports" / "metrics" / "phase05_classification_reports.json",
                tmp_root / "reports" / "figures" / "05_macro_f1_comparison.png",
                tmp_root / "reports" / "figures" / "05_training_time_comparison.png",
                tmp_root / "reports" / "figures" / "05_validation_confusion_matrices.png",
                tmp_root / "reports" / "figures" / "05_hyperparameter_tuning_comparison.png",
            ]
            for fpath in expected_files:
                self.assertTrue(fpath.exists(), f"Missing expected Phase 05 output: {fpath}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty Phase 05 output: {fpath}")

            # Verify Phase 04 artifacts remain 100% unchanged
            p04_dir = tmp_root / "DataSet" / "processed" / "phase04"
            self.assertEqual(compute_file_sha256(p04_dir / "X_train_tfidf.npz"), p04_hashes_before["X_train_tfidf"])
            self.assertEqual(compute_file_sha256(p04_dir / "X_val_tfidf.npz"), p04_hashes_before["X_val_tfidf"])
            self.assertEqual(compute_file_sha256(p04_dir / "X_test_tfidf.npz"), p04_hashes_before["X_test_tfidf"])
            self.assertEqual(
                compute_file_sha256(p04_dir / "tfidf_vectorizer.joblib"),
                p04_hashes_before["tfidf_vectorizer"],
            )

            # Verify saved metadata confirms test_set_touched == False
            meta = json.loads((tmp_root / "reports" / "models" / "best_model_metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["training_info"]["test_set_touched"])
            self.assertEqual(meta["training_info"]["fitted_on"], "train_only")

    def test_real_phase04_artifacts_compatibility_when_present(self) -> None:
        """Integration check verifying Phase 04 real disk artifacts load and validate cleanly if generated."""
        p04_dir = PROJECT_ROOT / "DataSet" / "processed" / "phase04"
        required = [
            p04_dir / "X_train_tfidf.npz",
            p04_dir / "X_val_tfidf.npz",
            p04_dir / "X_test_tfidf.npz",
            p04_dir / "y_train.npy",
            p04_dir / "y_val.npy",
            p04_dir / "y_test.npy",
            p04_dir / "tfidf_vectorizer.joblib",
        ]
        if not all(p.exists() for p in required):
            self.skipTest("Real Phase 04 disk artifacts not generated locally; skipping disk artifact compatibility check.")

        # Validate metadata and lightweight shape/format compatibility without loading full 568K matrix into every unit run
        meta_path = p04_dir / "phase04_metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            dims = meta["dimensions"]
            self.assertEqual(dims["X_train_shape"], [397918, 100000])
            self.assertEqual(dims["X_val_shape"], [85268, 100000])
            self.assertEqual(dims["X_test_shape"], [85268, 100000])
            self.assertEqual(dims["sparse_format"], "csr_matrix")

        y_train = np.load(p04_dir / "y_train.npy")
        y_val = np.load(p04_dir / "y_val.npy")
        y_test = np.load(p04_dir / "y_test.npy")
        self.assertEqual(set(np.unique(y_train).tolist()), {0, 1, 2})
        self.assertEqual(set(np.unique(y_val).tolist()), {0, 1, 2})
        self.assertEqual(set(np.unique(y_test).tolist()), {0, 1, 2})
        self.assertEqual(len(y_train), 397918)
        self.assertEqual(len(y_val), 85268)
        self.assertEqual(len(y_test), 85268)


if __name__ == "__main__":
    unittest.main()
