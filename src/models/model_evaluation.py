"""Validation evaluation metrics, model comparison tables, and visualizations (Phase 05).

All evaluation in Phase 05 targets the validation split exclusively; the test
split remains untouched throughout baseline evaluation, model comparison,
hyperparameter tuning, and model selection.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}

SUPPORTED_SELECTION_METRICS: frozenset[str] = frozenset(
    {"f1_macro", "f1_weighted", "accuracy", "precision_macro", "recall_macro"}
)


def _normalize_class_spec(
    expected_classes: Sequence[int] | None = None,
    class_names: Mapping[int, str] | None = None,
) -> tuple[list[int], list[str], dict[int, str]]:
    """Return sorted class integer IDs, aligned display names, and mapping."""
    if expected_classes is None:
        labels = sorted(class_names.keys()) if class_names else [0, 1, 2]
    else:
        labels = [int(c) for c in expected_classes]
    if not labels:
        raise ValueError("expected_classes must contain at least one class label.")

    mapping: dict[int, str] = {}
    for cls_id in labels:
        if class_names and cls_id in class_names:
            mapping[cls_id] = str(class_names[cls_id])
        elif cls_id in DEFAULT_CLASS_NAMES:
            mapping[cls_id] = DEFAULT_CLASS_NAMES[cls_id]
        else:
            mapping[cls_id] = f"Class_{cls_id}"
    names = [mapping[c] for c in labels]
    return labels, names, mapping


def validate_predictions_array(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    expected_classes: Sequence[int] = (0, 1, 2),
) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes, finiteness, and class membership of ``y_true`` and ``y_pred``."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)

    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError(f"y_true and y_pred must be 1D arrays, got shapes {yt.shape} and {yp.shape}.")
    if len(yt) == 0:
        raise ValueError("y_true and y_pred must be non-empty.")
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: len(y_true)={len(yt)} != len(y_pred)={len(yp)}.")
    if not np.all(np.isfinite(yt)) or not np.all(np.isfinite(yp)):
        raise ValueError("y_true and y_pred must contain only finite label values.")

    yt_int = yt.astype(np.int64, copy=False)
    yp_int = yp.astype(np.int64, copy=False)

    allowed = {int(c) for c in expected_classes}
    invalid_true = sorted(set(yt_int.tolist()) - allowed)
    invalid_pred = sorted(set(yp_int.tolist()) - allowed)
    if invalid_true:
        raise ValueError(f"y_true contains unexpected class label(s): {invalid_true}; expected subset of {sorted(allowed)}.")
    if invalid_pred:
        raise ValueError(f"y_pred contains unexpected class label(s): {invalid_pred}; expected subset of {sorted(allowed)}.")
    return yt_int, yp_int


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    expected_classes: Sequence[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Compute multiclass classification metrics, per-class metrics, and confusion matrix."""
    labels, names, label_map = _normalize_class_spec(expected_classes, class_names)
    yt, yp = validate_predictions_array(y_true, y_pred, expected_classes=labels)

    acc = float(accuracy_score(yt, yp))
    prec_macro = float(precision_score(yt, yp, labels=labels, average="macro", zero_division=0))
    rec_macro = float(recall_score(yt, yp, labels=labels, average="macro", zero_division=0))
    f1_mac = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    f1_wgt = float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0))
    prec_wgt = float(precision_score(yt, yp, labels=labels, average="weighted", zero_division=0))
    rec_wgt = float(recall_score(yt, yp, labels=labels, average="weighted", zero_division=0))

    cm = confusion_matrix(yt, yp, labels=labels)
    report_dict = classification_report(
        yt,
        yp,
        labels=labels,
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        yt,
        yp,
        labels=labels,
        target_names=names,
        digits=4,
        zero_division=0,
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for cls_id, cls_name in zip(labels, names):
        entry = report_dict.get(cls_name, {})
        per_class[cls_name] = {
            "class_id": int(cls_id),
            "precision": round(float(entry.get("precision", 0.0)), 6),
            "recall": round(float(entry.get("recall", 0.0)), 6),
            "f1_score": round(float(entry.get("f1-score", 0.0)), 6),
            "support": int(entry.get("support", 0)),
        }

    return {
        "n_samples": int(len(yt)),
        "accuracy": round(acc, 6),
        "precision_macro": round(prec_macro, 6),
        "recall_macro": round(rec_macro, 6),
        "f1_macro": round(f1_mac, 6),
        "f1_weighted": round(f1_wgt, 6),
        "precision_weighted": round(prec_wgt, 6),
        "recall_weighted": round(rec_wgt, 6),
        "labels": [int(c) for c in labels],
        "class_names": {str(k): v for k, v in label_map.items()},
        "per_class": per_class,
        "confusion_matrix": [[int(v) for v in row] for row in cm.tolist()],
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
    }


def evaluate_model(
    model: Any,
    X_eval: sp.spmatrix | np.ndarray,
    y_eval: np.ndarray,
    expected_classes: Sequence[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
) -> tuple[dict[str, Any], np.ndarray, float]:
    """Run timed prediction with ``model`` on ``X_eval`` and compute evaluation metrics."""
    t0 = time.perf_counter()
    y_pred = np.asarray(model.predict(X_eval), dtype=np.int64)
    predict_time_sec = float(time.perf_counter() - t0)

    metrics = evaluate_predictions(
        y_true=y_eval,
        y_pred=y_pred,
        expected_classes=expected_classes,
        class_names=class_names,
    )
    metrics["predict_time_sec"] = round(predict_time_sec, 6)
    return metrics, y_pred, predict_time_sec


def summarize_error_patterns(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    expected_classes: Sequence[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Summarize misclassification counts and top confusion pairs on validation data."""
    labels, names, _ = _normalize_class_spec(expected_classes, class_names)
    yt, yp = validate_predictions_array(y_true, y_pred, expected_classes=labels)
    cm = confusion_matrix(yt, yp, labels=labels)

    total = int(len(yt))
    total_errors = int((yt != yp).sum())
    confusion_pairs: list[dict[str, Any]] = []
    for i, true_name in enumerate(names):
        row_total = int(cm[i].sum())
        for j, pred_name in enumerate(names):
            if i == j:
                continue
            cnt = int(cm[i, j])
            confusion_pairs.append(
                {
                    "true_class": true_name,
                    "predicted_class": pred_name,
                    "count": cnt,
                    "pct_of_all_errors": round((cnt / total_errors) * 100.0, 4) if total_errors else 0.0,
                    "pct_of_true_class": round((cnt / row_total) * 100.0, 4) if row_total else 0.0,
                }
            )
    confusion_pairs.sort(key=lambda item: item["count"], reverse=True)

    per_class_error_rate: dict[str, dict[str, Any]] = {}
    for i, true_name in enumerate(names):
        row_total = int(cm[i].sum())
        correct = int(cm[i, i])
        misclassified = row_total - correct
        per_class_error_rate[true_name] = {
            "support": row_total,
            "correct": correct,
            "misclassified": misclassified,
            "error_rate_pct": round((misclassified / row_total) * 100.0, 4) if row_total else 0.0,
        }

    return {
        "total_samples": total,
        "total_correct": total - total_errors,
        "total_errors": total_errors,
        "overall_error_rate_pct": round((total_errors / total) * 100.0, 4) if total else 0.0,
        "per_class_errors": per_class_error_rate,
        "top_confusion_pairs": confusion_pairs,
    }


def _format_params_summary(params: Mapping[str, Any]) -> str:
    """Format model hyperparameters compactly for comparison tables."""
    if not params:
        return "{}"
    return json.dumps({k: params[k] for k in sorted(params.keys())}, sort_keys=True)


def build_comparison_table(
    records: Sequence[Mapping[str, Any]],
    primary_metric: str = "f1_macro",
) -> pd.DataFrame:
    """Build a sorted validation comparison DataFrame from evaluated model records."""
    if primary_metric not in SUPPORTED_SELECTION_METRICS:
        raise ValueError(
            f"Unsupported primary_metric {primary_metric!r}; expected one of {sorted(SUPPORTED_SELECTION_METRICS)}."
        )
    if not records:
        raise ValueError("Cannot build comparison table from an empty record list.")

    rows: list[dict[str, Any]] = []
    for rec in records:
        metrics = rec["val_metrics"]
        per_cls = metrics.get("per_class", {})
        row: dict[str, Any] = {
            "run_id": str(rec["run_id"]),
            "model_key": str(rec["model_key"]),
            "model_name": str(rec["display_name"]),
            "stage": str(rec["stage"]),
            "accuracy": float(metrics["accuracy"]),
            "precision_macro": float(metrics["precision_macro"]),
            "recall_macro": float(metrics["recall_macro"]),
            "f1_macro": float(metrics["f1_macro"]),
            "f1_weighted": float(metrics["f1_weighted"]),
            "train_time_sec": round(float(rec["train_time_sec"]), 4),
            "predict_time_sec": round(float(rec["predict_time_sec"]), 4),
            "converged": bool(rec.get("converged", True)),
            "warning_count": int(len(rec.get("warnings", []))),
            "params_summary": _format_params_summary(rec.get("params", {})),
        }
        for cls_name in ("Negative", "Neutral", "Positive"):
            if cls_name in per_cls:
                row[f"f1_{cls_name.lower()}"] = float(per_cls[cls_name]["f1_score"])
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=[primary_metric, "f1_weighted", "accuracy", "model_key", "params_summary", "run_id"],
        ascending=[False, False, False, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1, dtype=int))
    return df


def _short_label(model_name: str, stage: str) -> str:
    """Create readable plot labels distinguishing baseline, default, and tuned runs."""
    if stage == "baseline":
        return "Dummy\n(Most Frequent)"
    stage_tag = "Tuned" if stage == "tuned" else "Default"
    clean_name = model_name.replace(" (LinearSVC)", "")
    return f"{clean_name}\n({stage_tag})"


def plot_macro_f1_comparison(
    comparison_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save grouped bar chart comparing Macro-F1, Weighted-F1, and Accuracy."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plot_df = comparison_df.sort_values("f1_macro", ascending=True).reset_index(drop=True)
    labels = [_short_label(r["model_name"], r["stage"]) for _, r in plot_df.iterrows()]
    y_pos = np.arange(len(plot_df))
    bar_h = 0.25

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(11, max(5.5, 0.72 * len(plot_df) + 1.5)))

    b1 = ax.barh(y_pos + bar_h, plot_df["f1_macro"], height=bar_h, label="Macro F1 (Primary)", color="#1f77b4")
    b2 = ax.barh(y_pos, plot_df["f1_weighted"], height=bar_h, label="Weighted F1", color="#2ca02c", alpha=0.85)
    b3 = ax.barh(y_pos - bar_h, plot_df["accuracy"], height=bar_h, label="Accuracy", color="#ff7f0e", alpha=0.80)

    for bars, fw in ((b1, "bold"), (b2, "normal"), (b3, "normal")):
        for bar in bars:
            w = bar.get_width()
            ax.text(
                min(w + 0.008, 0.99),
                bar.get_y() + bar.get_height() / 2.0,
                f"{w:.4f}",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight=fw,
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Validation Score", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Phase 05 — Validation Model Comparison (Macro F1 vs. Weighted F1 & Accuracy)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_time_comparison(
    comparison_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save side-by-side training time and validation prediction time comparison chart."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plot_df = comparison_df.sort_values("train_time_sec", ascending=True).reset_index(drop=True)
    labels = [_short_label(r["model_name"], r["stage"]) for _, r in plot_df.iterrows()]
    y_pos = np.arange(len(plot_df))

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5.0, 0.65 * len(plot_df) + 1.4)), sharey=True)

    bars_tr = axes[0].barh(y_pos, plot_df["train_time_sec"], color="#4c72b0")
    max_tr = max(float(plot_df["train_time_sec"].max()), 0.01)
    axes[0].set_xlim(0.0, max_tr * 1.22)
    for bar in bars_tr:
        w = bar.get_width()
        axes[0].text(w + max_tr * 0.02, bar.get_y() + bar.get_height() / 2.0, f"{w:.3f}s", va="center", fontsize=8.5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].set_xlabel("Training Time (seconds)", fontsize=10, fontweight="bold")
    axes[0].set_title("Training Duration (Train Split Only)", fontsize=11, fontweight="bold")

    bars_pr = axes[1].barh(y_pos, plot_df["predict_time_sec"], color="#55a868")
    max_pr = max(float(plot_df["predict_time_sec"].max()), 0.001)
    axes[1].set_xlim(0.0, max_pr * 1.25)
    for bar in bars_pr:
        w = bar.get_width()
        axes[1].text(w + max_pr * 0.02, bar.get_y() + bar.get_height() / 2.0, f"{w:.4f}s", va="center", fontsize=8.5)
    axes[1].set_xlabel("Validation Prediction Time (seconds)", fontsize=10, fontweight="bold")
    axes[1].set_title("Inference Latency (Validation Split)", fontsize=11, fontweight="bold")

    fig.suptitle("Phase 05 — Computational Cost Comparison Across Traditional ML Models", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_validation_confusion_matrices(
    records: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    class_names: Mapping[int, str] | None = None,
    expected_classes: Sequence[int] = (0, 1, 2),
) -> Path:
    """Plot normalized + raw-count validation confusion matrices for key models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    _, names, _ = _normalize_class_spec(expected_classes, class_names)

    # Select up to 4 representative models: best tuned per model family + baseline if <= 4,
    # otherwise baseline + top 3 non-baseline models by Macro F1.
    ordered = sorted(records, key=lambda r: float(r["val_metrics"]["f1_macro"]), reverse=True)
    selected: list[Mapping[str, Any]] = []
    seen_keys: set[str] = set()
    for rec in ordered:
        if rec["stage"] == "baseline":
            continue
        if rec["model_key"] not in seen_keys:
            selected.append(rec)
            seen_keys.add(rec["model_key"])
        if len(selected) == 3:
            break
    baseline_rec = next((r for r in records if r["stage"] == "baseline"), None)
    if baseline_rec is not None:
        selected.append(baseline_rec)
    if not selected:
        selected = list(ordered[:4])

    n_plots = len(selected)
    ncols = 2 if n_plots > 1 else 1
    nrows = int(np.ceil(n_plots / ncols))

    sns.set_theme(style="white")
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, rec in enumerate(selected):
        ax = axes_flat[idx]
        cm = np.asarray(rec["val_metrics"]["confusion_matrix"], dtype=np.int64)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64) * 100.0
        annot = np.empty_like(cm, dtype=object)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                annot[r, c] = f"{cm_norm[r, c]:.1f}%\n({cm[r, c]:,})"

        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=100.0,
            xticklabels=names,
            yticklabels=names,
            cbar=False,
            ax=ax,
        )
        f1_mac = float(rec["val_metrics"]["f1_macro"])
        stage_lbl = rec["stage"].capitalize()
        ax.set_title(
            f"{rec['display_name']} ({stage_lbl})\nVal Macro F1 = {f1_mac:.4f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Class", fontsize=9.5)
        ax.set_ylabel("True Class", fontsize=9.5)

    for idx in range(n_plots, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(
        "Phase 05 — Validation Confusion Matrices (Row-Normalized % and Counts)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_tuning_and_per_class_comparison(
    comparison_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot Default vs. Tuned Macro-F1 gain and per-class validation F1 breakdown."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    non_base = comparison_df[comparison_df["stage"] != "baseline"].copy()
    if non_base.empty:
        non_base = comparison_df.copy()

    model_keys = list(dict.fromkeys(non_base["model_key"].tolist()))
    default_scores: list[float] = []
    tuned_scores: list[float] = []
    display_labels: list[str] = []
    for mk in model_keys:
        sub = non_base[non_base["model_key"] == mk]
        display_labels.append(str(sub["model_name"].iloc[0]).replace(" (LinearSVC)", ""))
        d_sub = sub[sub["stage"] == "default"]
        t_sub = sub[sub["stage"] == "tuned"]
        d_val = float(d_sub["f1_macro"].iloc[0]) if not d_sub.empty else float(sub["f1_macro"].iloc[0])
        t_val = float(t_sub["f1_macro"].iloc[0]) if not t_sub.empty else d_val
        default_scores.append(d_val)
        tuned_scores.append(t_val)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left panel: Default vs Tuned Macro F1
    x = np.arange(len(model_keys))
    w = 0.34
    b_def = axes[0].bar(x - w / 2, default_scores, width=w, label="Default Config", color="#8da0cb")
    b_tun = axes[0].bar(x + w / 2, tuned_scores, width=w, label="Tuned Config", color="#1b9e77")
    for bars in (b_def, b_tun):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.008, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(display_labels, rotation=15, ha="right", fontsize=9)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Validation Macro F1", fontsize=10, fontweight="bold")
    axes[0].set_title("Default vs. Tuned Validation Macro F1", fontsize=11, fontweight="bold")
    axes[0].legend(frameon=True)

    # Right panel: Per-class F1 for best run per model family (plus baseline)
    best_per_family = (
        comparison_df.sort_values("f1_macro", ascending=False)
        .drop_duplicates(subset=["model_key"], keep="first")
        .reset_index(drop=True)
    )
    has_per_cls = all(col in best_per_family.columns for col in ("f1_negative", "f1_neutral", "f1_positive"))
    if has_per_cls:
        x2 = np.arange(len(best_per_family))
        w2 = 0.25
        axes[1].bar(x2 - w2, best_per_family["f1_negative"], width=w2, label="Negative (0)", color="#d95f02")
        axes[1].bar(x2, best_per_family["f1_neutral"], width=w2, label="Neutral (1)", color="#7570b3")
        axes[1].bar(x2 + w2, best_per_family["f1_positive"], width=w2, label="Positive (2)", color="#1b9e77")
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(
            [str(n).replace(" (LinearSVC)", "").replace("Baseline (Dummy Most Frequent)", "Dummy") for n in best_per_family["model_name"]],
            rotation=15,
            ha="right",
            fontsize=9,
        )
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_ylabel("Per-Class Validation F1", fontsize=10, fontweight="bold")
        axes[1].set_title("Per-Class F1 (Best Config per Model Family)", fontsize=11, fontweight="bold")
        axes[1].legend(frameon=True)
    else:
        axes[1].axis("off")

    fig.suptitle("Phase 05 — Hyperparameter Tuning Impact & Minority-Class Performance", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_phase05_figures(
    comparison_df: pd.DataFrame,
    evaluated_records: Sequence[Mapping[str, Any]],
    figures_dir: str | Path,
    macro_f1_filename: str = "05_macro_f1_comparison.png",
    training_time_filename: str = "05_training_time_comparison.png",
    confusion_matrices_filename: str = "05_validation_confusion_matrices.png",
    tuning_comparison_filename: str = "05_hyperparameter_tuning_comparison.png",
    class_names: Mapping[int, str] | None = None,
    expected_classes: Sequence[int] = (0, 1, 2),
) -> dict[str, Path]:
    """Generate and save all Phase 05 validation comparison figures."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    return {
        "macro_f1_comparison": plot_macro_f1_comparison(comparison_df, fig_dir / macro_f1_filename),
        "training_time_comparison": plot_training_time_comparison(comparison_df, fig_dir / training_time_filename),
        "validation_confusion_matrices": plot_validation_confusion_matrices(
            evaluated_records,
            fig_dir / confusion_matrices_filename,
            class_names=class_names,
            expected_classes=expected_classes,
        ),
        "tuning_comparison": plot_tuning_and_per_class_comparison(comparison_df, fig_dir / tuning_comparison_filename),
    }
