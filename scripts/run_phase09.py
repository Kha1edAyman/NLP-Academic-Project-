#!/usr/bin/env python3
"""CLI entrypoint for Phase 09 — Comprehensive Error Analysis."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.error_analysis import run_phase09_error_analysis


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 09 Comprehensive Error Analysis.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--high-conf-threshold", type=float, default=0.80)
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args(argv)
    try:
        out = run_phase09_error_analysis(
            project_root=args.project_root.resolve(),
            high_conf_threshold=args.high_conf_threshold,
            save_outputs=not args.no_save,
        )
    except Exception as exc:
        logging.getLogger(__name__).exception("Phase 09 failed: %s", exc)
        return 1

    print("\n=== Phase 09 Comprehensive Error Analysis Completed ===")
    for mname, rep in out["model_reports"].items():
        hardest = rep["per_class_analysis"]["empirically_hardest_class_by_error_rate"]
        top_pair = rep["confusion_pairs"][0]
        print(
            f"- {mname}: n={rep['n_samples']:,} | Macro-F1={rep['metrics']['f1_macro']:.4f} | "
            f"ErrRate={rep['overall_error_rate_pct']:.2f}% | HardestClass={hardest} | "
            f"TopConfusion={top_pair['pair']} ({top_pair['count']:,})"
        )
    dis = out["disagreement"]
    if dis.get("available"):
        print(
            f"\nCross-Model Disagreement (Aligned IDs={dis['aligned_sample_count']:,}): "
            f"Unanimous={dis['unanimous_prediction_pct']:.2f}% | "
            f"AllCorrect={dis['all_models_correct_pct']:.2f}% | AllWrong={dis['all_models_wrong_pct']:.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
