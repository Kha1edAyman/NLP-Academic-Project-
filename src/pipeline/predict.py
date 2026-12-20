#!/usr/bin/env python3
"""CLI and programmatic entrypoint for unified sentiment prediction (Phase 10).

Usage examples:
    python -m src.pipeline.predict --text "Delicious coffee, fresh aroma and fast shipping!"
    python -m src.pipeline.predict --family traditional_ml --text "Broken box and stale taste."
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.inference import DEFAULT_FINAL_MANIFEST_PATH, UnifiedSentimentPredictor


def load_predictor(
    family: str = "final_selected",
    project_root: Path = PROJECT_ROOT,
    manifest_path: str | Path = DEFAULT_FINAL_MANIFEST_PATH,
    artifacts_dir: str | Path | None = None,
    device: str = "cpu",
) -> UnifiedSentimentPredictor:
    """Instantiate ``UnifiedSentimentPredictor`` for the requested model family."""
    fam = family.strip().lower()
    if fam == "final_selected":
        return UnifiedSentimentPredictor.from_final_manifest(manifest_path=manifest_path, project_root=project_root, device=device)
    if fam == "traditional_ml":
        return UnifiedSentimentPredictor.from_traditional_ml(project_root=project_root)
    if fam == "deep_learning":
        return UnifiedSentimentPredictor.from_deep_learning(
            project_root=project_root,
            models_dir=artifacts_dir or "reports/models/phase06",
            device=device,
        )
    if fam == "transformer":
        return UnifiedSentimentPredictor.from_transformer(
            artifacts_dir=artifacts_dir or "reports/models/phase08",
            project_root=project_root,
            device=device,
        )
    raise ValueError(f"Unsupported family {family!r}; expected final_selected, traditional_ml, deep_learning, or transformer.")


def predict_reviews(
    texts: str | Sequence[str],
    family: str = "final_selected",
    project_root: Path = PROJECT_ROOT,
    device: str = "cpu",
) -> dict[str, Any]:
    """Convenience function loading the predictor and scoring one or more reviews."""
    predictor = load_predictor(family=family, project_root=project_root, device=device)
    return predictor.predict(texts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict Amazon review sentiment using saved project models.")
    parser.add_argument(
        "--family",
        type=str,
        default="final_selected",
        choices=["final_selected", "traditional_ml", "deep_learning", "transformer"],
        help="Which persisted model family to load (default: final_selected).",
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_FINAL_MANIFEST_PATH)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--text", action="append", default=[], help="Review string(s) to classify (repeatable).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.text:
        print("Error: provide at least one --text argument.", file=sys.stderr)
        return 1
    try:
        predictor = load_predictor(
            family=args.family,
            project_root=args.project_root.resolve(),
            manifest_path=args.manifest,
            artifacts_dir=args.artifacts_dir,
            device=args.device,
        )
        inputs: str | list[str] = args.text[0] if len(args.text) == 1 else args.text
        result = predictor.predict(inputs)
    except Exception as exc:
        print(f"Inference failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "model_identifier": result["model_identifier"],
                "model_family": result["model_family"],
                "score_type": result["score_type"],
                "records": result["records"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
