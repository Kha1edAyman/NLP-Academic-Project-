"""CLI entrypoint to execute Phase 03: Label Engineering & Data Splitting."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DEFAULT_CONFIG_PATH
from src.data.phase03_pipeline import run_phase03_pipeline


def parse_args() -> argparse.Namespace:
    """Parse CLI flags for Phase 03 execution."""
    parser = argparse.ArgumentParser(
        description="Run Phase 03 Label Engineering & Leakage-Safe Data Splitting."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to data_config.yaml (default: configs/data_config.yaml).",
    )
    parser.add_argument(
        "--no-verify-checksum",
        action="store_true",
        help="Skip SHA-256 checksum verification when loading raw CSV.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run pipeline in dry-run mode without writing output artifacts.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute Phase 03 pipeline and log a concise summary."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    result = run_phase03_pipeline(
        config_path=args.config,
        project_root=PROJECT_ROOT,
        verify_checksum=not args.no_verify_checksum,
        validate_input=True,
        save_outputs=not args.no_save,
    )

    lbl_stats = result.labeling_result.validation.stats
    spl_summary = result.split_result.summary
    print("=== Phase 03 Completed Successfully ===")
    print(f"Total Labeled Rows : {lbl_stats['total_labeled_rows']:,}")
    print(f"Excluded Rows      : {lbl_stats['excluded_rows']:,}")
    print(f"Class Counts       : {lbl_stats['class_counts']}")
    print(f"Class Percentages  : {lbl_stats['class_percentages']}")
    for split_name in ("train", "val", "test"):
        s = spl_summary["splits"][split_name]
        print(
            f"{split_name.capitalize():5s} Split        : "
            f"{s['row_count']:,} rows ({s['actual_pct_of_total']:.4f}%), "
            f"groups={s['unique_groups']:,}, class%={s['sentiment_percentages']}"
        )
    print(f"Leakage Validation : {result.split_result.validation.status}")
    if result.output_paths:
        print("Saved Artifacts:")
        for key, path in result.output_paths.items():
            print(f"  - {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
