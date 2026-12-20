#!/usr/bin/env python3
"""CLI entrypoint for Phase 08 — Advanced Transformer Fine-Tuning."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.transformers import (
    DEFAULT_TRANSFORMER_CONFIG_PATH,
    TransformerSentimentPredictor,
    load_authoritative_splits_for_transformers,
    load_transformer_yaml,
    run_phase08_finetuning,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 08 Advanced Transformer Fine-Tuning experiments.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRANSFORMER_CONFIG_PATH)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--predict-text", type=str, default=None, help="Run inference from saved Phase 08 winner.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    cfg_path = args.config if args.config.is_absolute() else (project_root / args.config)

    try:
        raw = load_transformer_yaml(cfg_path)
        common = raw.get("transformer_common", {})
        p08 = raw.get("phase08", {})

        if args.predict_text is not None:
            art_dir = project_root / str(p08.get("artifacts_dir", "reports/models/phase08"))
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
        max_tr = args.max_train_samples if args.max_train_samples is not None else p08.get("max_train_samples")
        max_va = args.max_val_samples if args.max_val_samples is not None else p08.get("max_val_samples")
        max_te = args.max_test_samples if args.max_test_samples is not None else p08.get("max_test_samples")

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

        out = run_phase08_finetuning(
            config_path=cfg_path,
            project_root=project_root,
            bundle=bundle,
            device_override=args.device,
            local_files_only=args.local_files_only,
            save_outputs=not args.no_save,
        )
    except Exception as exc:
        logging.getLogger(__name__).exception("Phase 08 failed: %s", exc)
        return 1

    win = out["winner"]
    print("\n=== Phase 08 Advanced Transformer Fine-Tuning Completed ===")
    print(f"Data Scope   : {out['summary']['data_scope']} ({bundle.validation_summary['effective_split_sizes']})")
    print(f"Winner       : {win.spec.experiment_id} ({win.spec.strategy}, trainable={win.strategy_info['trainable_pct']:.2f}%)")
    print(f"Val Macro-F1 : {win.val_metrics['f1_macro']:.4f} | Val Acc: {win.val_metrics['accuracy']:.4f}")
    if out["test_metrics"] is not None:
        print(f"Test Macro-F1: {out['test_metrics']['f1_macro']:.4f} | Test Acc: {out['test_metrics']['accuracy']:.4f}")
    print("\nExperiment Leaderboard:")
    print(
        out["experiments_df"][
            ["rank", "experiment_id", "strategy", "trainable_pct", "val_f1_macro", "f1_neutral", "val_accuracy", "train_time_sec"]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
