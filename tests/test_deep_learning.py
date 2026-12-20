"""Comprehensive unit, leakage-prevention, persistence, CLI, and integration tests for Phase 06 Deep Learning."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data.loader import PROJECT_ROOT
from src.models.deep_learning import (
    DEFAULT_DL_CONFIG_PATH,
    DLModelSpec,
    DeepLearningPredictor,
    Phase06Config,
    compare_with_phase05,
    compute_balanced_class_weights,
    load_dl_config,
    run_phase06_pipeline,
    save_dl_artifacts,
    select_best_dl_model,
    select_device,
    train_single_dl_model,
)
from src.models.dl_architectures import (
    SUPPORTED_DL_ARCHITECTURES,
    build_dl_model,
    count_trainable_parameters,
)
from src.models.dl_data import (
    SequenceVocabulary,
    create_dataloaders,
    estimate_dl_memory_mb,
    prepare_dl_data_bundle_from_dataframes,
    validate_dl_split_dataframes,
)


def _make_synthetic_dfs(
    n_per_class_train: int = 24,
    n_per_class_eval: int = 9,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    neg = [
        "terrible product broken awful waste money never buy again",
        "horrible taste stale damaged package disappointed bad quality",
        "worst purchase do not recommend completely useless defective",
    ]
    neu = [
        "average item okay nothing special decent acceptable price",
        "it is fine moderate quality works as expected ordinary",
        "mediocre flavor neither great nor terrible standard product",
    ]
    pos = [
        "excellent quality delicious fresh love this product highly recommend",
        "amazing taste wonderful value best purchase happy customer",
        "great flavor fast shipping fantastic item five stars perfect",
    ]

    def _build(n_per_cls: int, offset: int) -> pd.DataFrame:
        rows = []
        idx = offset
        for i in range(n_per_cls):
            for lbl, phrases in ((0, neg), (1, neu), (2, pos)):
                rows.append(
                    {
                        "Id": idx,
                        "cleaned_text": f"{phrases[i % len(phrases)]} tok{idx}",
                        "label": lbl,
                        "text_group_id": f"grp_{idx}",
                    }
                )
                idx += 1
        return pd.DataFrame(rows)

    return _build(n_per_class_train, 1), _build(n_per_class_eval, 1000), _build(n_per_class_eval, 2000)


def _make_fast_dl_config(epochs: int = 2, early_stopping_patience: int = 2) -> Phase06Config:
    return Phase06Config(
        random_seed=42,
        device="cpu",
        max_vocab_size=2000,
        min_freq=1,
        max_seq_len=32,
        batch_size=16,
        eval_batch_size=32,
        epochs=epochs,
        learning_rate=0.005,
        early_stopping_patience=early_stopping_patience,
        models={
            "embedding_avg_mlp": DLModelSpec(
                model_key="embedding_avg_mlp",
                display_name="Embedding Pooling MLP",
                enabled=True,
                params={"embedding_dim": 16, "hidden_dim": 16, "dropout": 0.1},
            ),
            "text_cnn": DLModelSpec(
                model_key="text_cnn",
                display_name="TextCNN",
                enabled=True,
                params={"embedding_dim": 16, "num_filters": 8, "kernel_sizes": [2, 3], "dropout": 0.1},
            ),
            "bigru": DLModelSpec(
                model_key="bigru",
                display_name="BiGRU",
                enabled=True,
                params={"embedding_dim": 16, "hidden_dim": 12, "num_layers": 1, "rnn_type": "gru", "dropout": 0.1},
            ),
        },
    )


class TestPhase06DataPipeline(unittest.TestCase):
    """Tests for vocabulary train-only fitting, padding/truncation, OOV, and leakage checks."""

    def test_load_default_dl_config_is_valid(self) -> None:
        cfg = load_dl_config(DEFAULT_DL_CONFIG_PATH)
        self.assertEqual(cfg.framework, "pytorch")
        self.assertEqual(cfg.primary_metric, "f1_macro")
        self.assertEqual(cfg.expected_classes, (0, 1, 2))
        self.assertIn("embedding_avg_mlp", cfg.models)
        self.assertIn("text_cnn", cfg.models)
        self.assertIn("bigru", cfg.models)

    def test_vocabulary_train_only_padding_truncation_oov_and_missing(self) -> None:
        vocab = SequenceVocabulary(max_vocab_size=50, min_freq=1, max_seq_len=5).fit(
            ["great coffee fresh", "terrible broken"]
        )
        # Val/test-only word must NEVER be in vocabulary and must encode as <UNK> (idx=1)
        self.assertNotIn("secretvalword", vocab.token_to_idx)
        ids, length, oov = vocab.encode_text("great secretvalword")
        self.assertEqual(len(ids), 5)
        self.assertEqual(length, 2)
        self.assertEqual(oov, 1)
        self.assertEqual(ids[1], vocab.unk_idx)
        self.assertEqual(ids[2:], [vocab.pad_idx, vocab.pad_idx, vocab.pad_idx])

        # Truncation at max_seq_len=5
        ids_long, len_long, _ = vocab.encode_text("great coffee fresh terrible broken extra words")
        self.assertEqual(len(ids_long), 5)
        self.assertEqual(len_long, 5)

        # Missing / NaN / empty text handled safely without crashing
        ids_mat, lens, stats = vocab.encode_corpus([None, float("nan"), "", "great coffee"])
        self.assertEqual(ids_mat.shape, (4, 5))
        self.assertEqual(lens.tolist(), [0, 0, 0, 2])
        self.assertEqual(stats["empty_sequences"], 3)

    def test_split_validation_detects_id_group_leakage_and_invalid_labels(self) -> None:
        tr, va, te = _make_synthetic_dfs(6, 4)
        # Valid splits pass
        res = validate_dl_split_dataframes(tr, va, te)
        self.assertEqual(res["status"], "PASSED")

        # Overlapping Id raises ValueError
        va_leak_id = va.copy()
        va_leak_id.iloc[0, va_leak_id.columns.get_loc("Id")] = tr.iloc[0]["Id"]
        with self.assertRaisesRegex(ValueError, "overlapping 'Id'"):
            validate_dl_split_dataframes(tr, va_leak_id, te)

        # Overlapping text_group_id raises ValueError
        va_leak_grp = va.copy()
        va_leak_grp.iloc[0, va_leak_grp.columns.get_loc("text_group_id")] = tr.iloc[0]["text_group_id"]
        with self.assertRaisesRegex(ValueError, "overlapping 'text_group_id'"):
            validate_dl_split_dataframes(tr, va_leak_grp, te)

        # Invalid class label raises ValueError
        te_bad_lbl = te.copy()
        te_bad_lbl.iloc[0, te_bad_lbl.columns.get_loc("label")] = 9
        with self.assertRaisesRegex(ValueError, "unexpected class labels"):
            validate_dl_split_dataframes(tr, va, te_bad_lbl)

    def test_memory_estimate_returns_positive_breakdown(self) -> None:
        est = estimate_dl_memory_mb(1000, 200, 200, max_seq_len=128, vocab_size=10000, embedding_dim=96, batch_size=64)
        self.assertGreater(est["estimated_total_mb"], 0.0)
        self.assertGreater(est["sequence_tensors_mb"], 0.0)


class TestPhase06ModelsAndTraining(unittest.TestCase):
    """Tests for PyTorch architectures, forward/backward passes, early stopping, and determinism."""

    def test_all_architectures_forward_backward_and_empty_sequence_safety(self) -> None:
        vocab_size = 100
        batch_ids = torch.tensor(
            [
                [2, 5, 8, 0, 0, 0],
                [3, 4, 5, 6, 7, 8],
                [0, 0, 0, 0, 0, 0],  # empty sequence edge case
                [1, 9, 0, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        lengths = torch.tensor([3, 6, 0, 2], dtype=torch.long)
        targets = torch.tensor([0, 1, 2, 1], dtype=torch.long)

        for key in SUPPORTED_DL_ARCHITECTURES:
            params = {"embedding_dim": 16, "dropout": 0.1}
            if key == "embedding_avg_mlp":
                params["hidden_dim"] = 16
            elif key == "text_cnn":
                params.update({"num_filters": 8, "kernel_sizes": [2, 3]})
            else:
                params["hidden_dim"] = 12
            model = build_dl_model(key, vocab_size=vocab_size, num_classes=3, params=params)
            self.assertGreater(count_trainable_parameters(model), 0)

            logits = model(batch_ids, lengths)
            self.assertEqual(tuple(logits.shape), (4, 3))
            self.assertTrue(torch.isfinite(logits).all().item(), f"Non-finite logits in {key}")

            loss = nn.CrossEntropyLoss()(logits, targets)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()

    def test_early_stopping_and_checkpointing(self) -> None:
        tr, va, te = _make_synthetic_dfs(12, 6)
        bundle = prepare_dl_data_bundle_from_dataframes(tr, va, te, max_vocab_size=1000, min_freq=1, max_seq_len=24)
        # Set min_delta impossibly high so early stopping must trigger after patience epochs
        cfg = Phase06Config(
            random_seed=42,
            device="cpu",
            epochs=6,
            batch_size=16,
            eval_batch_size=32,
            early_stopping_patience=1,
            early_stopping_min_delta=10.0,
            models={
                "embedding_avg_mlp": DLModelSpec(
                    "embedding_avg_mlp", "MLP", True, {"embedding_dim": 16, "hidden_dim": 16, "dropout": 0.1}
                )
            },
        )
        tr_loader, va_loader, _ = create_dataloaders(bundle, batch_size=16, eval_batch_size=32, random_seed=42)
        res = train_single_dl_model(
            spec=cfg.models["embedding_avg_mlp"],
            vocab_size=len(bundle.vocabulary),
            train_loader=tr_loader,
            val_loader=va_loader,
            y_train=bundle.y_train,
            config=cfg,
            device=select_device("cpu"),
        )
        self.assertTrue(res.early_stopped)
        self.assertLess(res.epochs_ran, cfg.epochs)
        self.assertEqual(res.best_epoch, 1)
        self.assertTrue(len(res.best_state_dict) > 0)

    def test_test_split_never_influences_model_selection(self) -> None:
        tr, va, te = _make_synthetic_dfs(18, 8)
        te_permuted = te.copy()
        te_permuted["label"] = np.random.default_rng(777).permutation(te["label"].to_numpy())

        b1 = prepare_dl_data_bundle_from_dataframes(tr, va, te, max_vocab_size=1000, min_freq=1, max_seq_len=24)
        b2 = prepare_dl_data_bundle_from_dataframes(tr, va, te_permuted, max_vocab_size=1000, min_freq=1, max_seq_len=24)
        cfg = _make_fast_dl_config(epochs=2)

        r1 = run_phase06_pipeline(phase06_config=cfg, data_bundle=b1, save_outputs=False)
        r2 = run_phase06_pipeline(phase06_config=cfg, data_bundle=b2, save_outputs=False)

        self.assertEqual(r1.selected_model.model_key, r2.selected_model.model_key)
        self.assertEqual(
            r1.selected_model.val_metrics["f1_macro"],
            r2.selected_model.val_metrics["f1_macro"],
        )
        self.assertTrue(np.array_equal(r1.selected_model.y_val_pred, r2.selected_model.y_val_pred))
        self.assertFalse(r1.summary["test_used_for_tuning_or_selection"])

    def test_balanced_class_weights_inversely_proportional(self) -> None:
        y = np.array([0, 0, 1, 2, 2, 2, 2, 2, 2, 2], dtype=np.int64)
        w = compute_balanced_class_weights(y, (0, 1, 2))
        self.assertGreater(float(w[1]), float(w[0]))
        self.assertGreater(float(w[0]), float(w[2]))


class TestPhase06PersistenceInferenceAndIntegration(unittest.TestCase):
    """Tests for checkpoint reload consistency, Phase 05 comparison, and CLI."""

    def test_save_reload_inference_consistency_and_invalid_inputs(self) -> None:
        tr, va, te = _make_synthetic_dfs(24, 9)
        bundle = prepare_dl_data_bundle_from_dataframes(tr, va, te, max_vocab_size=1500, min_freq=1, max_seq_len=32)
        cfg = _make_fast_dl_config(epochs=3)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            out = run_phase06_pipeline(
                phase06_config=cfg,
                project_root=tmp_root,
                data_bundle=bundle,
                execution_mode="unit_test",
                save_outputs=True,
            )

            expected_keys = {
                "best_model",
                "vocabulary",
                "best_model_config",
                "best_model_metadata",
                "best_val_predictions",
                "best_test_predictions",
                "comparison_csv",
                "summary_json",
                "phase05_comparison_json",
                "figure_loss_curves",
                "figure_metric_curves",
                "figure_model_comparison",
                "figure_confusion_matrix",
                "figure_training_time",
            }
            self.assertTrue(expected_keys.issubset(set(out.output_paths.keys())))
            for k in expected_keys:
                self.assertTrue(out.output_paths[k].exists() and out.output_paths[k].stat().st_size > 0, f"Missing {k}")

            # Reload predictor and verify exact consistency against pre-save model
            predictor = DeepLearningPredictor.from_artifacts(
                model_path=out.output_paths["best_model"],
                vocab_path=out.output_paths["vocabulary"],
                metadata_path=out.output_paths["best_model_metadata"],
                device="cpu",
            )
            samples = [
                "excellent quality delicious fresh love this product",
                "terrible product broken awful waste money",
            ]
            pred_after = predictor.predict(samples, apply_cleaning=False)
            self.assertEqual(pred_after["n_samples"], 2)
            for p_dict in pred_after["probabilities"]:
                self.assertAlmostEqual(sum(p_dict.values()), 1.0, places=4)

            # Reconstruct pre-save model in memory and check numerical agreement
            pre_model = build_dl_model(
                out.selected_model.model_key,
                vocab_size=len(bundle.vocabulary),
                num_classes=3,
                params=out.selected_model.params,
            )
            pre_model.load_state_dict(out.selected_model.best_state_dict)
            pre_pred = DeepLearningPredictor(pre_model, bundle.vocabulary, device="cpu").predict(
                samples, apply_cleaning=False
            )
            self.assertEqual(pre_pred["predictions"], pred_after["predictions"])
            self.assertTrue(np.allclose(pre_pred["probability_matrix"], pred_after["probability_matrix"], atol=1e-6))

            # Invalid inference inputs raise clear errors
            with self.assertRaises(ValueError):
                predictor.predict([])
            with self.assertRaises(TypeError):
                predictor.predict(None)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                predictor.predict(["ok", 123])  # type: ignore[list-item]

            # Missing Phase 05 artifacts reported honestly (not fabricated)
            self.assertEqual(out.phase05_comparison["status"], "BLOCKED_MISSING_PHASE05_ARTIFACTS")
            self.assertFalse(out.phase05_comparison["fair_comparison_verified"])

    def test_compare_with_phase05_all_branches(self) -> None:
        """Verify VERIFIED, PARTIAL_SPLIT_MISMATCH, INVALID_PHASE05_ARTIFACTS, and missing model file branches."""
        import joblib
        import yaml
        from sklearn.dummy import DummyClassifier

        tr, va, te = _make_synthetic_dfs(12, 6)
        bundle = prepare_dl_data_bundle_from_dataframes(tr, va, te, max_vocab_size=500, min_freq=1, max_seq_len=16)
        cfg = _make_fast_dl_config(epochs=1)
        dl_out = run_phase06_pipeline(phase06_config=cfg, data_bundle=bundle, save_outputs=False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            cfg_dir = tmp_root / "configs"
            models_dir = tmp_root / "reports" / "models"
            metrics_dir = tmp_root / "reports" / "metrics"
            cfg_dir.mkdir(parents=True)
            models_dir.mkdir(parents=True)
            metrics_dir.mkdir(parents=True)

            model_cfg_path = cfg_dir / "model_config.yaml"
            model_cfg_path.write_text(
                (PROJECT_ROOT / "configs" / "model_config.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(tr), 2)), bundle.y_train)
            joblib.dump(dummy, models_dir / "best_traditional_ml_model.joblib")
            (models_dir / "best_model_config.json").write_text("{}", encoding="utf-8")
            np.save(models_dir / "best_model_val_predictions.npy", bundle.y_val.copy())
            valid_meta = {
                "selected_run_id": "linear_svc__tuned",
                "model_key": "linear_svc",
                "display_name": "LinearSVC",
                "class_labels": [0, 1, 2],
                "validation_metrics": {"f1_macro": 0.72, "f1_weighted": 0.80, "accuracy": 0.81},
                "training_info": {"train_time_sec": 1.25},
            }
            (models_dir / "best_model_metadata.json").write_text(json.dumps(valid_meta), encoding="utf-8")

            # 1. VERIFIED compatible full-split comparison
            comp_ok = compare_with_phase05(dl_out.selected_model, bundle, cfg, project_root=tmp_root)
            self.assertEqual(comp_ok["status"], "VERIFIED")
            self.assertTrue(comp_ok["fair_comparison_verified"])
            self.assertIsNotNone(comp_ok["prediction_agreement"])

            # 2. PARTIAL_SPLIT_MISMATCH when validation sample counts differ
            np.save(models_dir / "best_model_val_predictions.npy", bundle.y_val[:-2])
            comp_mismatch = compare_with_phase05(dl_out.selected_model, bundle, cfg, project_root=tmp_root)
            self.assertEqual(comp_mismatch["status"], "PARTIAL_SPLIT_MISMATCH")
            self.assertFalse(comp_mismatch["fair_comparison_verified"])

            # 3. INVALID_PHASE05_ARTIFACTS when metadata JSON is corrupted or missing validation_metrics
            np.save(models_dir / "best_model_val_predictions.npy", bundle.y_val.copy())
            (models_dir / "best_model_metadata.json").write_text("{corrupted_json", encoding="utf-8")
            comp_corrupt = compare_with_phase05(dl_out.selected_model, bundle, cfg, project_root=tmp_root)
            self.assertEqual(comp_corrupt["status"], "INVALID_PHASE05_ARTIFACTS")
            self.assertFalse(comp_corrupt["fair_comparison_verified"])

            (models_dir / "best_model_metadata.json").write_text(json.dumps({"class_labels": [0, 1, 2]}), encoding="utf-8")
            comp_bad_meta = compare_with_phase05(dl_out.selected_model, bundle, cfg, project_root=tmp_root)
            self.assertEqual(comp_bad_meta["status"], "INVALID_PHASE05_ARTIFACTS")

            # 4. BLOCKED_MISSING_PHASE05_ARTIFACTS when model .joblib is missing
            (models_dir / "best_traditional_ml_model.joblib").unlink()
            comp_missing = compare_with_phase05(dl_out.selected_model, bundle, cfg, project_root=tmp_root)
            self.assertEqual(comp_missing["status"], "BLOCKED_MISSING_PHASE05_ARTIFACTS")

    def test_cli_help_smoke_test_and_predict_text(self) -> None:
        script = str(PROJECT_ROOT / "scripts" / "run_phase06.py")
        p_help = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, check=False)
        self.assertEqual(p_help.returncode, 0, msg=p_help.stderr)
        self.assertIn("--smoke-test", p_help.stdout)
        self.assertIn("--predict-text", p_help.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            p_smoke = subprocess.run(
                [sys.executable, script, "--smoke-test", "--project-root", str(tmp_root), "--device", "cpu"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_smoke.returncode, 0, msg=p_smoke.stderr)
            self.assertIn("Phase 06 Deep Learning Completed", p_smoke.stdout)

            p_pred = subprocess.run(
                [
                    sys.executable,
                    script,
                    "--project-root",
                    str(tmp_root),
                    "--device",
                    "cpu",
                    "--predict-text",
                    "amazing taste wonderful value best purchase",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_pred.returncode, 0, msg=p_pred.stderr)
            payload = json.loads(p_pred.stdout)
            self.assertIn(payload["prediction"], (0, 1, 2))
            self.assertIn(payload["predicted_label"], ("Negative", "Neutral", "Positive"))


if __name__ == "__main__":
    unittest.main()
