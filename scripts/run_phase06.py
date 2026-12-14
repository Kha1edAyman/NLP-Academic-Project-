#!/usr/bin/env python3
"""CLI entrypoint for Phase 06 — Deep Learning (PyTorch).

Usage examples:
    python scripts/run_phase06.py --help
    python scripts/run_phase06.py --smoke-test --no-save
    python scripts/run_phase06.py --config configs/deep_learning_config.yaml --project-root .
    python scripts/run_phase06.py --predict-text "amazing taste and fast shipping"
"""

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

import numpy as np
import pandas as pd

from src.models.deep_learning import (
    DEFAULT_DL_CONFIG_PATH,
    DeepLearningPredictor,
    load_dl_config,
    run_phase06_pipeline,
)
from src.models.dl_data import prepare_dl_data_bundle_from_dataframes
from src.models.model_training import resolve_path


def _make_smoke_dataframes() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic 3-class synthetic splits for self-contained --smoke-test verification."""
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
                        "cleaned_text": f"{phrases[i % len(phrases)]} sample{idx}",
                        "label": lbl,
                        "text_group_id": f"smoke_grp_{idx}",
                    }
                )
                idx += 1
        return pd.DataFrame(rows)

    return _build(36, 1), _build(12, 1000), _build(12, 2000)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 06 Deep Learning (PyTorch): build train-only vocabulary, train neural "
            "classifiers, select best on validation Macro-F1, evaluate test once, compare with Phase 05."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_DL_CONFIG_PATH,
        help="Path to deep_learning_config.yaml (default: configs/deep_learning_config.yaml).",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root used to resolve relative input/output paths.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast synthetic 2-epoch smoke test to verify end-to-end pipeline execution.",
    )
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap on training rows.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap on validation rows.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Optional cap on test rows.")
    parser.add_argument("--epochs", type=int, default=None, help="Override configured maximum training epochs.")
    parser.add_argument("--device", type=str, default=None, help="Override execution device (auto|cpu|cuda|mps).")
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run in dry-run mode without writing model checkpoints, metrics, or figures.",
    )
    parser.add_argument(
        "--predict-text",
        type=str,
        default=None,
        help="Run inference using saved Phase 06 model & vocabulary artifacts on a single review string.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    config_path = args.config if args.config.is_absolute() else (project_root / args.config)

    try:
        cfg = load_dl_config(config_path)

        if args.predict_text is not None:
            models_dir = resolve_path(cfg.models_dir, project_root)
            predictor = DeepLearningPredictor.from_artifacts(
                model_path=models_dir / cfg.best_model_filename,
                vocab_path=models_dir / cfg.vocabulary_filename,
                metadata_path=models_dir / cfg.best_model_metadata_filename,
                device=args.device or "cpu",
            )
            out = predictor.predict(args.predict_text)
            print(
                json.dumps(
                    {
                        "prediction": out["predictions"][0],
                        "predicted_label": out["predicted_labels"][0],
                        "probabilities": out["probabilities"][0],
                    },
                    indent=2,
                )
            )
            return 0

        overrides: dict[str, object] = {}
        if args.max_train_samples is not None:
            overrides["max_train_samples"] = args.max_train_samples
        if args.max_val_samples is not None:
            overrides["max_val_samples"] = args.max_val_samples
        if args.max_test_samples is not None:
            overrides["max_test_samples"] = args.max_test_samples
        if args.epochs is not None:
            overrides["epochs"] = args.epochs
        if args.device is not None:
            overrides["device"] = args.device

        bundle = None
        mode = "standard"
        if args.smoke_test:
            mode = "smoke_test"
            overrides.setdefault("epochs", 2)
            overrides["batch_size"] = 16
            overrides["eval_batch_size"] = 32
            overrides["max_seq_len"] = 32
            overrides["min_freq"] = 1
            cfg = dataclasses.replace(cfg, **overrides)
            tr_df, va_df, te_df = _make_smoke_dataframes()
            bundle = prepare_dl_data_bundle_from_dataframes(
                train_df=tr_df,
                val_df=va_df,
                test_df=te_df,
                max_vocab_size=2000,
                min_freq=1,
                max_seq_len=32,
                random_seed=cfg.random_seed,
                data_source="synthetic_smoke_test",
            )
        elif overrides:
            cfg = dataclasses.replace(cfg, **overrides)

        result = run_phase06_pipeline(
            config_path=config_path,
            project_root=project_root,
            phase06_config=cfg,
            data_bundle=bundle,
            execution_mode=mode,
            save_outputs=not args.no_save,
        )
    except Exception as exc:
        logging.getLogger(__name__).exception("Phase 06 pipeline failed: %s", exc)
        return 1

    print("\n=== Phase 06 Deep Learning Completed ===")
    print(f"Execution Mode      : {result.summary['execution_mode']}")
    print(f"Device Used         : {result.summary['device_used']}")
    print(f"Selected Model      : {result.selected_model.display_name} ({result.selected_model.model_key})")
    print(f"Val Macro F1        : {result.selected_model.val_metrics['f1_macro']:.4f}")
    print(f"Val Accuracy        : {result.selected_model.val_metrics['accuracy']:.4f}")
    if result.test_metrics is not None:
        print(f"Test Macro F1       : {result.test_metrics['f1_macro']:.4f}")
        print(f"Test Accuracy       : {result.test_metrics['accuracy']:.4f}")
    print(f"Phase 05 Comparison : {result.phase05_comparison['status']}")
    print("\nValidation Leaderboard:")
    print(
        result.comparison_df[
            ["rank", "model_key", "f1_macro", "f1_weighted", "accuracy", "best_epoch", "train_time_sec"]
        ].to_string(index=False)
    )
    if args.no_save:
        print("\nDry-run mode (--no-save): no artifacts written.")
    else:
        print(f"\nSaved {len(result.output_paths)} artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
