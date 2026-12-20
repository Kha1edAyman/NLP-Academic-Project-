"""Comprehensive, ID-traceable error analysis and cross-model disagreement pipeline (Phase 09).

Analyzes confusion patterns, empirical per-class difficulty, prediction confidence
and calibration, review-length sensitivity, representative PII-free error cases,
and cross-family model agreements/disagreements aligned strictly by review ``Id``.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.data.loader import PROJECT_ROOT
from src.evaluation.metrics import (
    DEFAULT_CLASS_NAMES,
    build_unified_prediction_records,
    compute_confidence_and_calibration_summary,
    evaluate_predictions,
)
from src.evaluation.visualization import (
    plot_confidence_and_calibration,
    plot_error_analysis_confusion_grid,
    plot_error_rate_by_length,
    plot_model_disagreement_matrix,
    plot_per_class_error_rates,
)
from src.models.model_training import resolve_path

logger = logging.getLogger(__name__)

REPRODUCIBLE_WORD_LENGTH_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("very_short (0-15w)", 0, 15),
    ("short (16-40w)", 16, 40),
    ("medium (41-100w)", 41, 100),
    ("long (101-250w)", 101, 250),
    ("very_long (251+w)", 251, 10_000_000),
)

_PAIR_INTERPRETATIONS: dict[tuple[str, str], str] = {
    ("Negative", "Neutral"): "Softened criticism or polite dissatisfaction misread as neutral.",
    ("Negative", "Positive"): "Severe polarity flip (often sarcasm, negation scope, or praise of packaging before complaint).",
    ("Neutral", "Negative"): "3-star mixed review with explicit caveats classified as negative.",
    ("Neutral", "Positive"): "3-star review containing lukewarm praise absorbed by majority positive prior/lexicon.",
    ("Positive", "Neutral"): "Hedged positive review ('good for the price, though...') pulled toward neutral.",
    ("Positive", "Negative"): "Severe polarity flip (e.g., negated complaints like 'not bad at all' or 'never disappointed').",
}


def analyze_confusion_pairs(
    cm: np.ndarray,
    class_names: Sequence[str] = ("Negative", "Neutral", "Positive"),
) -> list[dict[str, Any]]:
    """Quantify and interpret all 6 off-diagonal directed sentiment confusion pairs."""
    total_errors = int(cm.sum() - np.trace(cm))
    pairs: list[dict[str, Any]] = []
    for i, true_cls in enumerate(class_names):
        row_sum = int(cm[i].sum())
        for j, pred_cls in enumerate(class_names):
            if i == j:
                continue
            cnt = int(cm[i, j])
            pairs.append(
                {
                    "pair": f"{true_cls} -> {pred_cls}",
                    "true_class": true_cls,
                    "predicted_class": pred_cls,
                    "count": cnt,
                    "pct_of_all_errors": round((cnt / total_errors) * 100.0, 4) if total_errors > 0 else 0.0,
                    "pct_of_true_class": round((cnt / row_sum) * 100.0, 4) if row_sum > 0 else 0.0,
                    "interpretation": _PAIR_INTERPRETATIONS.get((true_cls, pred_cls), ""),
                }
            )
    pairs.sort(key=lambda item: (-item["count"], item["pair"]))
    return pairs


def analyze_per_class_errors(
    metrics: Mapping[str, Any],
    cm: np.ndarray,
    class_names: Sequence[str] = ("Negative", "Neutral", "Positive"),
) -> dict[str, Any]:
    """Compute per-class error counts/rates and empirically determine the hardest class."""
    per_cls_metrics = metrics.get("per_class", {})
    classes_out: dict[str, dict[str, Any]] = {}
    for idx, cname in enumerate(class_names):
        support = int(cm[idx].sum())
        correct = int(cm[idx, idx])
        incorrect = support - correct
        m = per_cls_metrics.get(cname, {})
        err_rate = (incorrect / support) * 100.0 if support > 0 else 0.0
        classes_out[cname] = {
            "support": support,
            "correct": correct,
            "incorrect": incorrect,
            "precision": round(float(m.get("precision", 0.0)), 6),
            "recall": round(float(m.get("recall", 0.0)), 6),
            "f1_score": round(float(m.get("f1_score", 0.0)), 6),
            "error_rate_pct": round(float(err_rate), 4),
        }

    populated = [c for c, info in classes_out.items() if info["support"] > 0]
    hardest_by_err = max(populated, key=lambda c: classes_out[c]["error_rate_pct"]) if populated else None
    hardest_by_f1 = min(populated, key=lambda c: classes_out[c]["f1_score"]) if populated else None

    return {
        "classes": classes_out,
        "empirically_hardest_class_by_error_rate": hardest_by_err,
        "empirically_hardest_class_by_f1": hardest_by_f1,
    }


def analyze_errors_by_review_length(
    pred_df: pd.DataFrame,
    buckets: Sequence[tuple[str, int, int]] = REPRODUCIBLE_WORD_LENGTH_BUCKETS,
) -> dict[str, Any]:
    """Analyze misclassification rate across reproducible word-length buckets."""
    if "word_length" not in pred_df.columns:
        return {"available": False, "buckets": []}

    wlen = pred_df["word_length"].to_numpy(dtype=np.int64)
    correct = pred_df["is_correct"].to_numpy(dtype=bool)
    has_conf = "confidence" in pred_df.columns and not pred_df["confidence"].isna().all()
    conf = pred_df["confidence"].to_numpy(dtype=np.float64) if has_conf else None

    bucket_rows: list[dict[str, Any]] = []
    for label, lo, hi in buckets:
        mask = (wlen >= int(lo)) & (wlen <= int(hi))
        n_b = int(mask.sum())
        n_err = int((~correct[mask]).sum()) if n_b > 0 else 0
        mean_c = round(float(np.nanmean(conf[mask])), 4) if (has_conf and n_b > 0 and conf is not None) else None
        bucket_rows.append(
            {
                "bucket_label": label,
                "min_words": int(lo),
                "max_words": int(hi) if hi < 1_000_000 else None,
                "n_samples": n_b,
                "n_errors": n_err,
                "error_rate_pct": round((n_err / n_b) * 100.0, 4) if n_b > 0 else 0.0,
                "mean_confidence": mean_c,
            }
        )

    populated = [b for b in bucket_rows if b["n_samples"] >= 10]
    highest_err_bucket = max(populated, key=lambda b: b["error_rate_pct"])["bucket_label"] if populated else None
    return {
        "available": True,
        "highest_error_bucket_min10": highest_err_bucket,
        "buckets": bucket_rows,
    }


def select_representative_errors(
    pred_df: pd.DataFrame,
    max_per_pair: int = 2,
) -> list[dict[str, Any]]:
    """Select concise, PII-free representative misclassifications across confusion types."""
    errors = pred_df.loc[~pred_df["is_correct"]].copy()
    if errors.empty:
        return []

    has_conf = "confidence" in errors.columns and not errors["confidence"].isna().all()
    if has_conf:
        errors = errors.sort_values(by=["confidence", "Id"], ascending=[False, True], kind="mergesort")
    else:
        errors = errors.sort_values(by=["Id"], ascending=True, kind="mergesort")

    examples: list[dict[str, Any]] = []
    grouped = errors.groupby(["true_sentiment", "predicted_sentiment"], sort=True)
    for (true_s, pred_s), grp in grouped:
        for _, row in grp.head(int(max_per_pair)).iterrows():
            rec: dict[str, Any] = {
                "Id": int(row["Id"]) if isinstance(row["Id"], (int, np.integer)) else str(row["Id"]),
                "true_sentiment": str(true_s),
                "predicted_sentiment": str(pred_s),
                "confusion_pair": f"{true_s} -> {pred_s}",
                "confidence": None if pd.isna(row.get("confidence", np.nan)) else round(float(row["confidence"]), 4),
                "word_length": int(row["word_length"]) if "word_length" in row and not pd.isna(row["word_length"]) else None,
                "text_snippet": str(row.get("text_snippet", "")) if "text_snippet" in row else None,
                "selection_reason": (
                    "Highest-confidence error in confusion pair" if has_conf else "Representative error in confusion pair"
                ),
            }
            examples.append(rec)
    return examples


def analyze_single_model_errors(
    pred_df: pd.DataFrame,
    expected_classes: Sequence[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
    high_conf_threshold: float = 0.80,
    max_examples_per_pair: int = 2,
) -> dict[str, Any]:
    """Run complete Phase 09 error analysis on one model's unified prediction DataFrame."""
    label_map = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
    ordered_ids = [int(c) for c in expected_classes]
    ordered_names = [label_map[c] for c in ordered_ids]

    metrics = evaluate_predictions(
        y_true=pred_df["true_label"].to_numpy(dtype=np.int64),
        y_pred=pred_df["predicted_label"].to_numpy(dtype=np.int64),
        expected_classes=ordered_ids,
        class_names=label_map,
    )
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    pairs = analyze_confusion_pairs(cm, class_names=ordered_names)
    per_cls = analyze_per_class_errors(metrics, cm, class_names=ordered_names)
    calibration = compute_confidence_and_calibration_summary(pred_df, high_conf_threshold=high_conf_threshold)
    length_analysis = analyze_errors_by_review_length(pred_df)
    examples = select_representative_errors(pred_df, max_per_pair=max_examples_per_pair)

    return {
        "model_name": str(pred_df["model_name"].iloc[0]),
        "n_samples": int(len(pred_df)),
        "total_errors": int((~pred_df["is_correct"]).sum()),
        "overall_error_rate_pct": round(float((~pred_df["is_correct"]).mean() * 100.0), 4),
        "metrics": {k: v for k, v in metrics.items() if k != "classification_report_text"},
        "confusion_pairs": pairs,
        "per_class_analysis": per_cls,
        "confidence_and_calibration": calibration,
        "length_analysis": length_analysis,
        "representative_errors": examples,
    }


def analyze_cross_model_disagreements(
    predictions_by_model: Mapping[str, pd.DataFrame],
    family_tags: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compare agreements and disagreements across multiple models aligned strictly by ``Id``."""
    model_keys = list(predictions_by_model.keys())
    if len(model_keys) < 2:
        return {
            "available": False,
            "reason": f"At least 2 models required for disagreement analysis; got {len(model_keys)}.",
        }

    # Align strictly on common Review IDs
    common_ids: set[Any] | None = None
    indexed: dict[str, pd.DataFrame] = {}
    for mk, df in predictions_by_model.items():
        dedup = df.drop_duplicates(subset=["Id"], keep="first").set_index("Id")
        indexed[mk] = dedup
        ids_set = set(dedup.index.tolist())
        common_ids = ids_set if common_ids is None else (common_ids & ids_set)

    if not common_ids:
        return {
            "available": False,
            "reason": "No overlapping review IDs across the provided model prediction tables.",
        }

    ordered_common = sorted(common_ids)
    n_common = len(ordered_common)
    y_true_ref = indexed[model_keys[0]].loc[ordered_common, "true_label"].to_numpy(dtype=np.int64)

    preds_mat: dict[str, np.ndarray] = {}
    correct_mat: dict[str, np.ndarray] = {}
    for mk in model_keys:
        sub = indexed[mk].loc[ordered_common]
        yt = sub["true_label"].to_numpy(dtype=np.int64)
        if not np.array_equal(yt, y_true_ref):
            raise ValueError(f"Ground-truth label mismatch on aligned IDs between {model_keys[0]} and {mk}!")
        yp = sub["predicted_label"].to_numpy(dtype=np.int64)
        preds_mat[mk] = yp
        correct_mat[mk] = yp == y_true_ref

    stacked_preds = np.column_stack([preds_mat[mk] for mk in model_keys])
    stacked_corr = np.column_stack([correct_mat[mk] for mk in model_keys])

    unanimous_pred = np.all(stacked_preds == stacked_preds[:, [0]], axis=1)
    all_correct = np.all(stacked_corr, axis=1)
    all_wrong = np.all(~stacked_corr, axis=1)

    pairwise_pct: dict[str, dict[str, float]] = {m1: {} for m1 in model_keys}
    for m1 in model_keys:
        for m2 in model_keys:
            pairwise_pct[m1][m2] = round(float((preds_mat[m1] == preds_mat[m2]).mean() * 100.0), 4)

    # Family-specific cross-comparisons when tags or standard keys exist
    tags = dict(family_tags or {})
    trad_key = next((k for k in model_keys if tags.get(k) == "traditional_ml" or "trad" in k.lower() or "phase05" in k.lower()), None)
    dl_key = next((k for k in model_keys if tags.get(k) == "deep_learning" or "dl" in k.lower() or "phase06" in k.lower()), None)
    trf_key = next((k for k in reversed(model_keys) if tags.get(k) == "transformer" or "transformer" in k.lower() or "distilbert" in k.lower() or "phase08" in k.lower() or "phase07" in k.lower()), None)

    cross_family: dict[str, Any] = {}
    if trad_key and trf_key and trad_key != trf_key:
        trad_ok_trf_bad = correct_mat[trad_key] & (~correct_mat[trf_key])
        trf_ok_trad_bad = correct_mat[trf_key] & (~correct_mat[trad_key])
        cross_family["traditional_ml_vs_transformer"] = {
            "traditional_ml_model": trad_key,
            "transformer_model": trf_key,
            "traditional_correct_transformer_wrong_count": int(trad_ok_trf_bad.sum()),
            "traditional_correct_transformer_wrong_pct": round(float(trad_ok_trf_bad.mean() * 100.0), 4),
            "transformer_correct_traditional_wrong_count": int(trf_ok_trad_bad.sum()),
            "transformer_correct_traditional_wrong_pct": round(float(trf_ok_trad_bad.mean() * 100.0), 4),
            "sample_ids_traditional_wins": [int(ordered_common[i]) for i in np.flatnonzero(trad_ok_trf_bad)[:8]],
            "sample_ids_transformer_wins": [int(ordered_common[i]) for i in np.flatnonzero(trf_ok_trad_bad)[:8]],
        }
    if dl_key and trad_key and dl_key != trad_key:
        dis = preds_mat[dl_key] != preds_mat[trad_key]
        cross_family["deep_learning_vs_traditional_ml"] = {
            "deep_learning_model": dl_key,
            "traditional_ml_model": trad_key,
            "disagreement_count": int(dis.sum()),
            "disagreement_pct": round(float(dis.mean() * 100.0), 4),
            "dl_correct_traditional_wrong_count": int((correct_mat[dl_key] & (~correct_mat[trad_key])).sum()),
            "traditional_correct_dl_wrong_count": int((correct_mat[trad_key] & (~correct_mat[dl_key])).sum()),
        }
    if dl_key and trf_key and dl_key != trf_key:
        dis = preds_mat[dl_key] != preds_mat[trf_key]
        cross_family["deep_learning_vs_transformer"] = {
            "deep_learning_model": dl_key,
            "transformer_model": trf_key,
            "disagreement_count": int(dis.sum()),
            "disagreement_pct": round(float(dis.mean() * 100.0), 4),
            "dl_correct_transformer_wrong_count": int((correct_mat[dl_key] & (~correct_mat[trf_key])).sum()),
            "transformer_correct_dl_wrong_count": int((correct_mat[trf_key] & (~correct_mat[dl_key])).sum()),
        }

    return {
        "available": True,
        "models_compared": model_keys,
        "aligned_sample_count": int(n_common),
        "unanimous_prediction_count": int(unanimous_pred.sum()),
        "unanimous_prediction_pct": round(float(unanimous_pred.mean() * 100.0), 4),
        "any_disagreement_count": int((~unanimous_pred).sum()),
        "any_disagreement_pct": round(float((~unanimous_pred).mean() * 100.0), 4),
        "all_models_correct_count": int(all_correct.sum()),
        "all_models_correct_pct": round(float(all_correct.mean() * 100.0), 4),
        "all_models_wrong_count": int(all_wrong.sum()),
        "all_models_wrong_pct": round(float(all_wrong.mean() * 100.0), 4),
        "sample_ids_all_models_wrong": [int(ordered_common[i]) for i in np.flatnonzero(all_wrong)[:10]],
        "pairwise_agreement_pct": pairwise_pct,
        "cross_family_comparisons": cross_family,
    }


def collect_project_validation_predictions(
    project_root: Path = PROJECT_ROOT,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Load all persisted validation predictions across Phases 05, 06, 07, and 08 with exact review IDs."""
    val_parquet = project_root / "DataSet" / "processed" / "phase04" / "val_cleaned.parquet"
    if not val_parquet.exists():
        val_parquet = project_root / "DataSet" / "processed" / "val.parquet"
    if not val_parquet.exists():
        raise FileNotFoundError("Validation split Parquet not found under DataSet/processed/.")

    val_df = pd.read_parquet(val_parquet)
    txt_col = "Text" if "Text" in val_df.columns else "cleaned_text"
    id_to_label = dict(zip(val_df["Id"].tolist(), val_df["label"].astype(int).tolist()))
    id_to_text = dict(zip(val_df["Id"].tolist(), val_df[txt_col].tolist()))
    full_ids = val_df["Id"].to_numpy()
    full_y = val_df["label"].to_numpy(dtype=np.int64)
    full_texts = val_df[txt_col].tolist()

    collected: dict[str, pd.DataFrame] = {}
    family_tags: dict[str, str] = {}

    # 1. Phase 05 Traditional ML
    p05_pred_path = project_root / "reports" / "models" / "best_model_val_predictions.npy"
    p05_meta_path = project_root / "reports" / "models" / "best_model_metadata.json"
    if p05_pred_path.exists() and p05_meta_path.exists():
        p05_preds = np.load(p05_pred_path)
        p05_meta = json.loads(p05_meta_path.read_text(encoding="utf-8"))
        if len(p05_preds) == len(full_ids):
            mname = f"Phase05_{p05_meta.get('model_key', 'TraditionalML')}"
            # Compute probabilities if saved estimator supports predict_proba
            probs = None
            p05_model_path = project_root / "reports" / "models" / "best_traditional_ml_model.joblib"
            p04_val_npz = project_root / "DataSet" / "processed" / "phase04" / "X_val_tfidf.npz"
            if p05_meta.get("supports_predict_proba") and p05_model_path.exists() and p04_val_npz.exists():
                import joblib
                import scipy.sparse as sp

                est = joblib.load(p05_model_path)
                X_val = sp.load_npz(p04_val_npz)
                probs = np.asarray(est.predict_proba(X_val), dtype=np.float64)
            collected[mname] = build_unified_prediction_records(
                sample_ids=full_ids,
                y_true=full_y,
                y_pred=p05_preds,
                model_name=mname,
                probabilities=probs,
                texts=full_texts,
            )
            family_tags[mname] = "traditional_ml"

    # 2. Phase 06 Deep Learning
    p06_dir = project_root / "reports" / "models" / "phase06"
    p06_pred_path = p06_dir / "best_dl_val_predictions.npy"
    p06_meta_path = p06_dir / "best_dl_metadata.json"
    if p06_pred_path.exists() and p06_meta_path.exists():
        p06_preds = np.load(p06_pred_path)
        p06_meta = json.loads(p06_meta_path.read_text(encoding="utf-8"))
        p06_prob_path = p06_dir / "best_dl_val_probabilities.npy"
        p06_probs = np.load(p06_prob_path) if p06_prob_path.exists() else None
        p06_ids_path = p06_dir / "val_ids.npy"
        if len(p06_preds) == len(full_ids):
            mname = f"Phase06_{p06_meta.get('model_key', 'DeepLearning')}"
            collected[mname] = build_unified_prediction_records(
                sample_ids=full_ids,
                y_true=full_y,
                y_pred=p06_preds,
                model_name=mname,
                probabilities=p06_probs if (p06_probs is not None and len(p06_probs) == len(full_ids)) else None,
                texts=full_texts,
            )
            family_tags[mname] = "deep_learning"
        elif p06_ids_path.exists():
            sub_ids = np.load(p06_ids_path)
            if len(sub_ids) == len(p06_preds) and all(int(i) in id_to_label for i in sub_ids):
                mname = f"Phase06_{p06_meta.get('model_key', 'DeepLearning')}"
                collected[mname] = build_unified_prediction_records(
                    sample_ids=sub_ids,
                    y_true=[id_to_label[int(i)] for i in sub_ids],
                    y_pred=p06_preds,
                    model_name=mname,
                    probabilities=p06_probs if (p06_probs is not None and len(p06_probs) == len(sub_ids)) else None,
                    texts=[id_to_text[int(i)] for i in sub_ids],
                )
                family_tags[mname] = "deep_learning"

    # 3. Phase 07 & Phase 08 Transformers
    for phase_tag, folder_name in (("Phase07", "phase07"), ("Phase08", "phase08")):
        t_dir = project_root / "reports" / "models" / folder_name
        pred_p = t_dir / "val_predictions.npy"
        ids_p = t_dir / "val_ids.npy"
        meta_p = t_dir / "transformer_metadata.json"
        prob_p = t_dir / "val_probabilities.npy"
        if pred_p.exists() and ids_p.exists() and meta_p.exists():
            t_preds = np.load(pred_p)
            t_ids = np.load(ids_p)
            t_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            t_probs = np.load(prob_p) if prob_p.exists() else None
            if len(t_preds) == len(t_ids) and all(int(i) in id_to_label for i in t_ids):
                mname = f"{phase_tag}_{t_meta.get('experiment_id', 'Transformer')}"
                collected[mname] = build_unified_prediction_records(
                    sample_ids=t_ids,
                    y_true=[id_to_label[int(i)] for i in t_ids],
                    y_pred=t_preds,
                    model_name=mname,
                    probabilities=t_probs,
                    texts=[id_to_text[int(i)] for i in t_ids],
                )
                family_tags[mname] = "transformer"

    return collected, family_tags


def run_phase09_error_analysis(
    project_root: Path = PROJECT_ROOT,
    predictions_by_model: Mapping[str, pd.DataFrame] | None = None,
    family_tags: Mapping[str, str] | None = None,
    high_conf_threshold: float = 0.80,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute complete Phase 09 Error Analysis across all available model predictions."""
    if predictions_by_model is None:
        preds_map, tags_map = collect_project_validation_predictions(project_root=project_root)
    else:
        preds_map = dict(predictions_by_model)
        tags_map = dict(family_tags or {})

    if not preds_map:
        raise RuntimeError("No persisted model predictions found for Phase 09 Error Analysis.")

    model_reports: dict[str, dict[str, Any]] = {}
    for mname, df in preds_map.items():
        model_reports[mname] = analyze_single_model_errors(
            pred_df=df,
            high_conf_threshold=high_conf_threshold,
        )

    disagreement = analyze_cross_model_disagreements(preds_map, family_tags=tags_map)

    output_paths: dict[str, Path] = {}
    if save_outputs:
        metrics_dir = resolve_path("reports/metrics", project_root)
        figures_dir = resolve_path("reports/figures", project_root)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        output_paths["figure_confusion_grid"] = plot_error_analysis_confusion_grid(
            model_reports, figures_dir / "09_confusion_matrices_grid.png"
        )
        output_paths["figure_per_class"] = plot_per_class_error_rates(
            model_reports, figures_dir / "09_per_class_error_and_f1.png"
        )

        # Pick highest-Macro-F1 probabilistic model for confidence & calibration plot
        prob_candidates = [
            (mname, rep)
            for mname, rep in model_reports.items()
            if rep["confidence_and_calibration"].get("probability_available", False)
        ]
        if prob_candidates:
            best_prob_name, best_prob_rep = max(prob_candidates, key=lambda item: item[1]["metrics"]["f1_macro"])
            p_conf = plot_confidence_and_calibration(
                preds_map[best_prob_name],
                best_prob_rep["confidence_and_calibration"],
                best_prob_name,
                figures_dir / "09_confidence_and_calibration.png",
            )
            if p_conf is not None:
                output_paths["figure_confidence"] = p_conf

        p_len = plot_error_rate_by_length(model_reports, figures_dir / "09_error_rate_by_review_length.png")
        if p_len is not None:
            output_paths["figure_length_errors"] = p_len

        p_dis = plot_model_disagreement_matrix(disagreement, figures_dir / "09_model_agreement_matrix.png")
        if p_dis is not None:
            output_paths["figure_disagreement"] = p_dis

        # Export PII-free representative error examples CSV
        all_examples = []
        for mname, rep in model_reports.items():
            for ex in rep["representative_errors"]:
                all_examples.append({"model_name": mname, **ex})
        if all_examples:
            ex_csv = metrics_dir / "phase09_representative_errors.csv"
            pd.DataFrame(all_examples).to_csv(ex_csv, index=False)
            output_paths["representative_errors_csv"] = ex_csv

    summary = {
        "phase": "Phase 09 — Comprehensive Error Analysis",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models_analyzed": list(model_reports.keys()),
        "high_confidence_threshold": float(high_conf_threshold),
        "word_length_buckets_spec": [
            {"label": lbl, "min_words": lo, "max_words": (hi if hi < 1_000_000 else None)}
            for lbl, lo, hi in REPRODUCIBLE_WORD_LENGTH_BUCKETS
        ],
        "per_model_reports": model_reports,
        "cross_model_disagreement": disagreement,
    }

    if save_outputs:
        sum_path = resolve_path("reports/metrics/phase09_error_analysis_summary.json", project_root)
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        output_paths["summary_json"] = sum_path

    return {
        "summary": summary,
        "model_reports": model_reports,
        "disagreement": disagreement,
        "output_paths": output_paths,
    }
