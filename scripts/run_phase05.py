"""CLI entrypoint to execute Phase 05: Traditional Machine Learning."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.model_training import DEFAULT_MODEL_CONFIG_PATH
from src.models.traditional_ml import run_phase05_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Phase 05 execution."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 05 Traditional Machine Learning: load Phase 04 TF-IDF artifacts, "
            "train baseline and traditional ML models, perform validation-based hyperparameter "
            "tuning and selection, and save artifacts/reports."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_MODEL_CONFIG_PATH,
        help="Path to model_config.yaml (default: configs/model_config.yaml).",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root used to resolve relative input/output paths.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run pipeline in dry-run mode without writing model artifacts, metrics, or figures.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute Phase 05 pipeline and print a structured validation summary."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    try:
        result = run_phase05_pipeline(
            config_path=args.config,
            project_root=args.project_root,
            save_outputs=not args.no_save,
        )
    except Exception as exc:
        logging.getLogger(__name__).error("Phase 05 pipeline failed: %s", exc)
        return 1

    sel = result.selection
    winner = sel.selected_result
    dv = result.data_validation
    rt = result.summary["runtime_and_memory"]

    print("=== Phase 05 Traditional Machine Learning Completed ===")
    print(f"Data Validation    : {dv['status']} (vocab={dv['vocabulary_size']:,}, sparse_mem={dv['total_sparse_memory_mb']:.2f} MB)")
    for split_name in ("train", "val", "test"):
        sp_info = dv["splits"][split_name]
        print(
            f"  X_{split_name:5s}         : shape={tuple(sp_info['shape'])}, "
            f"format={sp_info['format']}, dtype={sp_info['dtype']}, nnz={sp_info['nnz']:,}"
        )
    print(f"Test Set Touched   : {result.summary['test_set_touched']} (strictly preserved)")
    print(f"Primary Metric     : {sel.primary_metric}")
    print("\nValidation Comparison (Sorted by Primary Metric):")
    display_cols = [
        "rank",
        "model_name",
        "stage",
        "f1_macro",
        "f1_weighted",
        "accuracy",
        "train_time_sec",
        "converged",
    ]
    print(result.comparison_df[display_cols].to_string(index=False))

    print("\nSelected Best Model:")
    print(f"  Run ID           : {winner.run_id}")
    print(f"  Model            : {winner.display_name} ({type(winner.estimator).__name__})")
    print(f"  Validation F1    : macro={winner.val_metrics['f1_macro']:.4f}, weighted={winner.val_metrics['f1_weighted']:.4f}, acc={winner.val_metrics['accuracy']:.4f}")
    print(f"  Hyperparameters  : {winner.params}")
    print(f"  Selection Reason : {sel.selection_reason}")
    print(
        f"  Total Runtime    : {rt['total_pipeline_time_sec']:.2f}s"
        + (f" (peak RSS: {rt['peak_observed_rss_mb']:.1f} MB)" if rt["peak_observed_rss_mb"] is not None else "")
    )

    if result.output_paths:
        print("\nSaved Artifacts:")
        for key, path in result.output_paths.items():
            print(f"  - {key}: {path}")
    else:
        print("\nDry-run mode (--no-save): no files were written.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
