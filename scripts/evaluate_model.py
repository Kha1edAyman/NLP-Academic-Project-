#!/usr/bin/env python3
"""CLI entrypoint for Phase 10 — Final Model Comparison, Selection, Test Evaluation & Smoke Inference."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.inference import UnifiedSentimentPredictor
from src.pipeline.train import DEFAULT_EXPERIMENT_CONFIG_PATH, run_phase10_final_evaluation


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 10 Final Evaluation, Model Selection & Manifest Export.")
    parser.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENT_CONFIG_PATH)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args(argv)
    project_root = args.project_root.resolve()

    try:
        out = run_phase10_final_evaluation(
            config_path=args.config,
            project_root=project_root,
            save_outputs=not args.no_save,
        )
    except Exception as exc:
        logging.getLogger(__name__).exception("Phase 10 evaluation failed: %s", exc)
        return 1

    win = out["winner"]
    tm = out["final_test_metrics"]
    print("\n=== Phase 10 Final Evaluation & Model Selection Completed ===")
    print(f"Selected Final Model : {win['model_name']} [{win['model_id']}] ({win['model_family']})")
    print(f"Data Scope           : {win['data_scope']} (val_samples={win['val_samples']:,})")
    print(f"Validation Macro-F1  : {win['val_f1_macro']:.4f} | Val Acc: {win['val_accuracy']:.4f}")
    print(f"Final Test Macro-F1  : {tm['f1_macro']:.4f} | Test Weighted-F1: {tm['f1_weighted']:.4f} | Test Acc: {tm['accuracy']:.4f} (n={tm['n_samples']:,})")
    print("\nConsolidated Leaderboard:")
    print(
        out["comparison_df"][
            ["phase", "model_id", "data_scope", "val_f1_macro", "val_accuracy", "test_f1_macro", "selected_for_final_deployment"]
        ].to_string(index=False)
    )

    if not args.no_save:
        predictor = UnifiedSentimentPredictor.from_final_manifest(
            manifest_path=out["output_paths"]["manifest_json"],
            project_root=project_root,
        )
        demo = predictor.predict(
            [
                "Delicious fresh coffee, rich flavor and fast delivery! Will buy again.",
                "Terrible stale taste and broken lid. Complete waste of money.",
                "It is okay, average flavor for the price, nothing special.",
            ]
        )
        print("\nReloaded Unified Predictor Verification:")
        for rec in demo["records"]:
            print(f"  - [{rec['index']}] -> {rec['predicted_label']} (class={rec['predicted_class']}, conf={rec['confidence']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
