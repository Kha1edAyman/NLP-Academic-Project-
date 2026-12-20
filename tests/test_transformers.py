"""Unit, strategy, leakage-prevention, and persistence tests for Phase 07 & 08 Transformers.

All unit tests create a tiny local DistilBERT checkpoint + WordPiece vocabulary inside
a temporary directory so tests run 100% offline in seconds with zero external downloads.
"""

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
from transformers import BertTokenizer, DistilBertConfig, DistilBertForSequenceClassification

from src.data.loader import PROJECT_ROOT
from src.models.transformers import (
    DEFAULT_TRANSFORMER_CONFIG_PATH,
    DynamicPaddingCollator,
    TransformerExperimentSpec,
    TransformerReviewDataset,
    TransformerSentimentPredictor,
    apply_finetuning_strategy,
    load_pretrained_tokenizer_and_model,
    load_transformer_yaml,
    prepare_transformer_bundle_from_dataframes,
    prepare_transformer_text,
    run_phase07_baseline,
    run_phase08_finetuning,
)


def _create_tiny_local_distilbert(target_dir: Path) -> Path:
    """Create a tiny 2-layer local DistilBERT + WordPiece tokenizer for fast offline testing."""
    target_dir.mkdir(parents=True, exist_ok=True)
    vocab_tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "great",
        "excellent",
        "amazing",
        "fresh",
        "delicious",
        "love",
        "terrible",
        "awful",
        "broken",
        "stale",
        "worst",
        "waste",
        "average",
        "okay",
        "decent",
        "ordinary",
        "product",
        "coffee",
        "not",
        "good",
        "bad",
        "!",
        ".",
    ]
    vocab_file = target_dir / "vocab.txt"
    vocab_file.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")
    tok = BertTokenizer(vocab_file=str(vocab_file), do_lower_case=True)
    tok.save_pretrained(target_dir)

    cfg = DistilBertConfig(
        vocab_size=len(vocab_tokens),
        dim=32,
        hidden_dim=64,
        n_layers=2,
        n_heads=2,
        dropout=0.1,
        attention_dropout=0.1,
        max_position_embeddings=128,
        num_labels=3,
    )
    torch.manual_seed(42)
    model = DistilBertForSequenceClassification(cfg)
    model.save_pretrained(target_dir)
    return target_dir


def _make_synthetic_transformer_dfs(
    n_per_cls_train: int = 12,
    n_per_cls_eval: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    templates = {
        0: "terrible awful broken stale worst waste product!",
        1: "average okay decent ordinary product.",
        2: "great excellent amazing fresh delicious love coffee!",
    }

    def _build(n_per_cls: int, start_id: int) -> pd.DataFrame:
        rows = []
        rid = start_id
        for _ in range(n_per_cls):
            for lbl, txt in templates.items():
                rows.append(
                    {
                        "Id": rid,
                        "Text": f"<br />{txt}",
                        "label": lbl,
                        "text_group_id": f"tgrp_{rid}",
                    }
                )
                rid += 1
        return pd.DataFrame(rows)

    return _build(n_per_cls_train, 1), _build(n_per_cls_eval, 1000), _build(n_per_cls_eval, 2000)


class TestPhase07And08Transformers(unittest.TestCase):
    """Offline unit tests for Phase 07 baseline and Phase 08 advanced fine-tuning."""

    def test_config_and_html_text_preparation(self) -> None:
        raw = load_transformer_yaml(DEFAULT_TRANSFORMER_CONFIG_PATH)
        self.assertIn("phase07", raw)
        self.assertIn("phase08", raw)
        self.assertEqual(raw["phase07"]["primary_metric"], "f1_macro")
        self.assertEqual(len(raw["phase08"]["experiments"]), 3)

        cleaned = prepare_transformer_text("Great coffee!<br />Not stale &amp; very fresh.")
        self.assertEqual(cleaned, "Great coffee! Not stale & very fresh.")
        self.assertEqual(prepare_transformer_text(None), "")

    def test_tokenizer_dynamic_padding_attention_masks_and_invalid_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_tiny_local_distilbert(Path(tmp) / "tiny_bert")
            tok, model = load_pretrained_tokenizer_and_model(model_dir, num_classes=3, local_files_only=True)

            ds = TransformerReviewDataset(
                texts=["great!", "terrible awful broken stale worst waste product"],
                labels=[2, 0],
                sample_ids=[10, 11],
            )
            collator = DynamicPaddingCollator(tok, max_seq_len=16)
            batch = collator([ds[0], ds[1]])
            self.assertEqual(batch["input_ids"].shape[0], 2)
            self.assertEqual(batch["input_ids"].shape, batch["attention_mask"].shape)
            self.assertLessEqual(batch["input_ids"].shape[1], 16)
            # Shorter sequence must have trailing 0s in attention_mask
            self.assertEqual(int(batch["attention_mask"][0, -1].item()), 0)
            self.assertEqual(int(batch["attention_mask"][1, -1].item()), 1)

            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            self.assertEqual(tuple(logits.shape), (2, 3))

            # Invalid labels rejected during bundle preparation
            tr, va, te = _make_synthetic_transformer_dfs(4, 3)
            bad_va = va.copy()
            bad_va.iloc[0, bad_va.columns.get_loc("label")] = 7
            with self.assertRaisesRegex(ValueError, "unexpected class labels"):
                prepare_transformer_bundle_from_dataframes(tr, bad_va, te)

    def test_finetuning_strategies_parameter_counts_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_tiny_local_distilbert(Path(tmp) / "tiny_bert")
            _, model = load_pretrained_tokenizer_and_model(model_dir, num_classes=3, local_files_only=True)

            s_frozen = apply_finetuning_strategy(model, "frozen_encoder")
            s_partial = apply_finetuning_strategy(model, "partial_last_k", unfreeze_last_k_layers=1)
            s_full = apply_finetuning_strategy(model, "full_finetune")

            self.assertLess(s_frozen["trainable_parameters"], s_partial["trainable_parameters"])
            self.assertLess(s_partial["trainable_parameters"], s_full["trainable_parameters"])
            self.assertEqual(s_full["trainable_parameters"], s_full["total_parameters"])
            self.assertEqual(s_partial["unfrozen_encoder_layers"], [1])

    def test_phase07_and_phase08_end_to_end_offline_and_reload_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            model_dir = _create_tiny_local_distilbert(tmp_root / "tiny_bert")
            tr, va, te = _make_synthetic_transformer_dfs(10, 4)
            bundle = prepare_transformer_bundle_from_dataframes(tr, va, te)

            # Copy config into tmp_root so output paths resolve cleanly inside tmp_root
            cfg_dir = tmp_root / "configs"
            cfg_dir.mkdir(parents=True)
            cfg_copy = cfg_dir / "transformer_config.yaml"
            cfg_copy.write_text(DEFAULT_TRANSFORMER_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")

            p07_spec = TransformerExperimentSpec(
                experiment_id="p07_tiny_baseline",
                display_name="Tiny DistilBERT Baseline",
                pretrained_model_name=str(model_dir),
                strategy="full_finetune",
                max_seq_len=24,
                batch_size=8,
                eval_batch_size=16,
                epochs=2,
                learning_rate=1e-3,
            )
            p07_out = run_phase07_baseline(
                config_path=cfg_copy,
                project_root=tmp_root,
                bundle=bundle,
                spec_override=p07_spec,
                device_override="cpu",
                local_files_only=True,
                save_outputs=True,
            )
            self.assertTrue(p07_out["output_paths"]["summary_json"].exists())
            self.assertTrue(p07_out["output_paths"]["checkpoint_dir"].exists())
            self.assertFalse(p07_out["summary"]["test_used_for_tuning_or_selection"])

            # Run Phase 08 with 2 distinct strategies and verify comparison with Phase 07 + test isolation
            p08_specs = [
                TransformerExperimentSpec(
                    experiment_id="p08_frozen",
                    display_name="Tiny Frozen",
                    pretrained_model_name=str(model_dir),
                    strategy="frozen_encoder",
                    max_seq_len=24,
                    batch_size=8,
                    eval_batch_size=16,
                    epochs=2,
                    learning_rate=2e-3,
                    use_class_weights=True,
                ),
                TransformerExperimentSpec(
                    experiment_id="p08_partial_top1",
                    display_name="Tiny Partial Top-1",
                    pretrained_model_name=str(model_dir),
                    strategy="partial_last_k",
                    unfreeze_last_k_layers=1,
                    max_seq_len=24,
                    batch_size=8,
                    eval_batch_size=16,
                    epochs=2,
                    learning_rate=1e-3,
                    head_lr_multiplier=3.0,
                    lr_scheduler="cosine",
                    grad_accumulation_steps=2,
                    use_class_weights=True,
                ),
            ]
            p08_out = run_phase08_finetuning(
                config_path=cfg_copy,
                project_root=tmp_root,
                bundle=bundle,
                specs_override=p08_specs,
                device_override="cpu",
                local_files_only=True,
                save_outputs=True,
            )
            self.assertEqual(p08_out["phase07_comparison"]["status"], "VERIFIED_EQUIVALENT_SPLIT")
            self.assertEqual(len(p08_out["experiments_df"]), 3)  # 2 Phase 08 runs + 1 Phase 07 baseline

            # Reload saved Phase 08 checkpoint offline and verify prediction schema & invalid inputs
            predictor = TransformerSentimentPredictor.from_artifacts(
                tmp_root / "reports" / "models" / "phase08", device="cpu"
            )
            pred_res = predictor.predict(["great excellent coffee!", "terrible broken product"])
            self.assertEqual(pred_res["n_samples"], 2)
            for p_dict in pred_res["probabilities"]:
                self.assertAlmostEqual(sum(p_dict.values()), 1.0, places=4)
            with self.assertRaises(ValueError):
                predictor.predict([])
            with self.assertRaises(TypeError):
                predictor.predict(None)  # type: ignore[arg-type]

    def test_cli_help_for_phase07_and_phase08(self) -> None:
        for script_name in ("run_phase07.py", "run_phase08.py"):
            proc = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "scripts" / script_name), "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("--predict-text", proc.stdout)


if __name__ == "__main__":
    unittest.main()
