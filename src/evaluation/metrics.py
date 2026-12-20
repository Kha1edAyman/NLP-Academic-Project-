"""Unified prediction schema, multiclass metrics, and calibration diagnostics (Phase 09)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.models.model_evaluation import DEFAULT_CLASS_NAMES, evaluate_predictions


def build_unified_prediction_records(
    sample_ids: Sequence[Any] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    model_name: str,
    probabilities: np.ndarray | None = None,
    texts: Sequence[Any] | None = None,
    class_names: Mapping[int, str] | None = None,
) -> pd.DataFrame:
    """Build a PII-free, ID-traceable prediction DataFrame for error analysis."""
    ids = np.asarray(sample_ids)
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if not (len(ids) == len(yt) == len(yp)):
        raise ValueError(
            f"Length mismatch in prediction records: ids={len(ids)}, y_true={len(yt)}, y_pred={len(yp)}."
        )
    if len(ids) == 0:
        raise ValueError("Cannot build unified prediction records from empty arrays.")

    label_map = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
    sorted_classes = sorted(label_map.keys())

    if probabilities is not None:
        probs = np.asarray(probabilities, dtype=np.float64)
        if probs.ndim != 2 or probs.shape[0] != len(yt):
            raise ValueError(f"probabilities shape {probs.shape} incompatible with n_samples={len(yt)}.")
        conf = probs.max(axis=1)
        pred_prob = np.array(
            [
                probs[i, sorted_classes.index(int(yp[i]))] if int(yp[i]) in sorted_classes and probs.shape[1] > sorted_classes.index(int(yp[i])) else conf[i]
                for i in range(len(yt))
            ],
            dtype=np.float64,
        )
    else:
        probs = None
        conf = np.full(len(yt), np.nan, dtype=np.float64)
        pred_prob = np.full(len(yt), np.nan, dtype=np.float64)

    df = pd.DataFrame(
        {
            "Id": ids,
            "true_label": yt,
            "true_sentiment": [label_map.get(int(c), f"Class_{int(c)}") for c in yt],
            "predicted_label": yp,
            "predicted_sentiment": [label_map.get(int(c), f"Class_{int(c)}") for c in yp],
            "predicted_probability": np.round(pred_prob, 6),
            "confidence": np.round(conf, 6),
            "is_correct": yt == yp,
            "model_name": str(model_name),
        }
    )

    if probs is not None and probs.shape[1] == len(sorted_classes):
        for col_idx, cls_id in enumerate(sorted_classes):
            cls_lbl = label_map[cls_id].lower()
            df[f"prob_{cls_lbl}"] = np.round(probs[:, col_idx], 6)

    if texts is not None:
        if len(texts) != len(yt):
            raise ValueError(f"texts length ({len(texts)}) != n_samples ({len(yt)}).")
        clean_strs = ["" if (t is None or (isinstance(t, float) and np.isnan(t))) else str(t) for t in texts]
        df["char_length"] = [len(s) for s in clean_strs]
        df["word_length"] = [len(s.split()) for s in clean_strs]
        df["text_snippet"] = [s[:220] + ("..." if len(s) > 220 else "") for s in clean_strs]

    return df


def compute_confidence_and_calibration_summary(
    pred_df: pd.DataFrame,
    high_conf_threshold: float = 0.80,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Analyze prediction confidence quadrants and Expected Calibration Error (ECE).

    Note: Model softmax / ``predict_proba`` outputs are treated as raw confidence
    scores and are NOT assumed calibrated unless ``ece`` demonstrates empirical alignment.
    """
    if "confidence" not in pred_df.columns or pred_df["confidence"].isna().all():
        return {
            "probability_available": False,
            "note": "Model does not expose probability scores (e.g., LinearSVC margin model).",
        }

    valid = pred_df.dropna(subset=["confidence"]).copy()
    n = len(valid)
    conf = valid["confidence"].to_numpy(dtype=np.float64)
    correct = valid["is_correct"].to_numpy(dtype=bool)
    high = conf >= float(high_conf_threshold)

    quadrants = {
        "correct_high_confidence": int((correct & high).sum()),
        "incorrect_high_confidence": int((~correct & high).sum()),
        "correct_low_confidence": int((correct & ~high).sum()),
        "incorrect_low_confidence": int((~correct & ~high).sum()),
    }
    quadrant_pcts = {k: round((v / n) * 100.0, 4) if n else 0.0 for k, v in quadrants.items()}

    # Empirical Expected Calibration Error (ECE) across uniform confidence bins
    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    bins_report: list[dict[str, Any]] = []
    for b_idx in range(int(n_bins)):
        lo, hi = bin_edges[b_idx], bin_edges[b_idx + 1]
        if b_idx == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_report.append(
                {"bin": f"({lo:.1f}, {hi:.1f}]", "count": 0, "mean_confidence": None, "empirical_accuracy": None}
            )
            continue
        b_conf = float(conf[mask].mean())
        b_acc = float(correct[mask].mean())
        ece += (cnt / n) * abs(b_acc - b_conf)
        bins_report.append(
            {
                "bin": f"({lo:.1f}, {hi:.1f}]",
                "count": cnt,
                "mean_confidence": round(b_conf, 4),
                "empirical_accuracy": round(b_acc, 4),
                "calibration_gap": round(b_conf - b_acc, 4),
            }
        )

    mean_conf_correct = float(conf[correct].mean()) if correct.any() else None
    mean_conf_incorrect = float(conf[~correct].mean()) if (~correct).any() else None
    high_conf_total = int(high.sum())
    high_conf_error_rate = float((~correct & high).sum() / high_conf_total) if high_conf_total > 0 else 0.0

    return {
        "probability_available": True,
        "n_evaluated": int(n),
        "high_confidence_threshold": float(high_conf_threshold),
        "mean_confidence_overall": round(float(conf.mean()), 4),
        "mean_confidence_correct": round(mean_conf_correct, 4) if mean_conf_correct is not None else None,
        "mean_confidence_incorrect": round(mean_conf_incorrect, 4) if mean_conf_incorrect is not None else None,
        "high_confidence_error_rate_pct": round(high_conf_error_rate * 100.0, 4),
        "expected_calibration_error_ece": round(float(ece), 6),
        "is_empirically_well_calibrated_ece_lt_0_05": bool(ece < 0.05),
        "overconfident_on_errors": bool(
            mean_conf_incorrect is not None and mean_conf_incorrect > 0.60
        ),
        "quadrant_counts": quadrants,
        "quadrant_percentages": quadrant_pcts,
        "reliability_bins": bins_report,
    }


__all__ = [
    "DEFAULT_CLASS_NAMES",
    "build_unified_prediction_records",
    "compute_confidence_and_calibration_summary",
    "evaluate_predictions",
]
