"""CLI entrypoint to execute Phase 04: Text Preprocessing & TF-IDF Feature Engineering."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DEFAULT_CONFIG_PATH
from src.preprocessing.text_processor import run_phase04_pipeline


def parse_args() -> argparse.Namespace:
    """Parse CLI flags for Phase 04 execution."""
    parser = argparse.ArgumentParser(
        description="Run Phase 04 Text Cleaning, Tokenization & Leakage-Safe TF-IDF Vectorization."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to data_config.yaml (default: configs/data_config.yaml).",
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
        help="Run pipeline in dry-run mode without writing output artifacts.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute Phase 04 pipeline and print a concise verification summary."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    result = run_phase04_pipeline(
        config_path=args.config,
        project_root=args.project_root,
        save_outputs=not args.no_save,
    )

    s = result.summary
    tf = s["tfidf_summary"]
    print("=== Phase 04 Completed Successfully ===")
    print(
        f"Input Rows         : train={s['input_rows']['train']:,}, "
        f"val={s['input_rows']['val']:,}, test={s['input_rows']['test']:,}"
    )
    print(
        f"Output Rows        : train={s['output_rows']['train']:,}, "
        f"val={s['output_rows']['val']:,}, test={s['output_rows']['test']:,}"
    )
    print(f"Vocabulary Size    : {tf['vocabulary_size']:,} (fitted on train only)")
    for split_name in ("train", "val", "test"):
        sp_info = tf["splits"][split_name]
        print(
            f"X_{split_name:5s} TF-IDF    : shape={tuple(sp_info['shape'])}, "
            f"format={sp_info['format']}, dtype={sp_info['dtype']}, "
            f"nnz={sp_info['nnz']:,}, sparsity={sp_info['sparsity_pct']:.4f}%"
        )
    print(f"Zero Train Support : {tf['zero_train_support_terms']} leaked terms")
    print(f"Validation Status  : {s['validation']['status']}")
    if result.output_paths:
        print("Saved Artifacts:")
        for key, path in result.output_paths.items():
            print(f"  - {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
