#!/usr/bin/env python3
"""CLI entrypoint for Phase 07 — Transformer Baseline (PyTorch + Hugging Face)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.transformers import (
    DEFAULT_TRANSFORMER_CONFIG_PATH,
    TransformerExperimentSpec,
    TransformerSentimentPredictor,
    load_authoritative_splits_for_transformers,
    load_transformer_yaml,
    run_phase07_baseline,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 07 Transformer Baseline pipeline.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRANSFORMER_CONFIG_PATH)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--model-name", type=str, default=None, help="Override pretrained model ID or local path.")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--predict-text", type=str, default=None, help="Run inference from saved Phase 07 checkpoint.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    cfg_path = args.config if args.config.is_absolute() else (project_root / args.config)

    try:
        raw = load_transformer_yaml(cfg_path)
        common = raw.get("transformer_common", {})
        p07 = raw.get("phase07", {})

        if args.predict_text is not None:
            art_dir = project_root / str(p07.get("artifacts_dir", "reports/models/phase07"))
            pred = TransformerSentimentPredictor.from_artifacts(art_dir, device=args.device or "cpu")
            out = pred.predict(args.predict_text)
            print(
                json.dumps(
                    {
                        "prediction": out["predictions"][0],
                        "predicted_label": out["predicted_labels"][0],
                        "confidence": out["confidences"][0],
                        "probabilities": out["probabilities"][0],
                    },
                    indent=2,
                )
            )
            return 0

        seed = int(common.get("random_seed", 42))
        max_tr = args.max_train_samples if args.max_train_samples is not None else p07.get("max_train_samples")
        max_va = args.max_val_samples if args.max_val_samples is not None else p07.get("max_val_samples")
        max_te = args.max_test_samples if args.max_test_samples is not None else p07.get("max_test_samples")

        bundle = load_authoritative_splits_for_transformers(
            data_config_path=common.get("data_config_path", "configs/data_config.yaml"),
            project_root=project_root,
            preferred_text_column=str(common.get("text_column", "Text")),
            fallback_text_column=str(common.get("fallback_text_column", "cleaned_text")),
            max_train_samples=max_tr,
            max_val_samples=max_va,
            max_test_samples=max_te,
            random_seed=seed,
        )

        spec = TransformerExperimentSpec(
            experiment_id=str(p07.get("experiment_id", "p07_distilbert_baseline")),
            display_name=str(p07.get("display_name", "DistilBERT Baseline")),
            pretrained_model_name=args.model_name or str(p07.get("pretrained_model_name", common.get("pretrained_model_name", "distilbert-base-uncased"))),
            strategy="full_finetune",
            max_seq_len=int(p07.get("max_seq_len", 128)),
            batch_size=int(args.batch_size or p07.get("batch_size", 32)),
            eval_batch_size=int(p07.get("eval_batch_size", 64)),
            epochs=int(args.epochs or p07.get("epochs", 2)),
            learning_rate=float(p07.get("learning_rate", 3e-5)),
            weight_decay=float(p07.get("weight_decay", 0.01)),
            warmup_ratio=float(p07.get("warmup_ratio", 0.06)),
            lr_scheduler=str(p07.get("lr_scheduler", "linear")),
            grad_accumulation_steps=int(p07.get("grad_accumulation_steps", 1)),
            grad_clip_norm=float(p07.get("grad_clip_norm", 1.0)),
            use_class_weights=bool(p07.get("use_class_weights", False)),
            use_amp=bool(p07.get("use_amp", False)),
            early_stopping_patience=int(p07.get("early_stopping_patience", 2)),
            early_stopping_min_delta=float(p07.get("early_stopping_min_delta", 5e-4)),
            primary_metric=str(p07.get("primary_metric", "f1_macro")),
            random_seed=seed,
        )

        out = run_phase07_baseline(
            config_path=cfg_path,
            project_root=project_root,
            bundle=bundle,
            spec_override=spec,
            device_override=args.device,
            local_files_only=args.local_files_only,
            save_outputs=not args.no_save,
        )
    except Exception as exc:
        logging.getLogger(__name__).exception("Phase 07 failed: %s", exc)
        return 1

    r = out["run_result"]
    print("\n=== Phase 07 Transformer Baseline Completed ===")
    print(f"Data Scope   : {out['summary']['data_scope']} ({bundle.validation_summary['effective_split_sizes']})")
    print(f"Device       : {r.device_used}")
    print(f"Val Macro-F1 : {r.val_metrics['f1_macro']:.4f} | Val Acc: {r.val_metrics['accuracy']:.4f}")
    if out["test_metrics"] is not None:
        print(f"Test Macro-F1: {out['test_metrics']['f1_macro']:.4f} | Test Acc: {out['test_metrics']['accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
