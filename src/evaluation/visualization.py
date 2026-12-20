"""Programmatic visualization suite for Phase 09 Comprehensive Error Analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_error_analysis_confusion_grid(
    model_reports: Mapping[str, Mapping[str, Any]],
    output_path: str | Path,
    class_names: Sequence[str] = ("Negative", "Neutral", "Positive"),
) -> Path:
    """Plot row-normalized + raw-count confusion matrices across analyzed models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    items = list(model_reports.items())
    n = len(items)
    ncols = min(2, max(1, n))
    nrows = int(np.ceil(n / ncols))

    sns.set_theme(style="white")
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.3 * ncols, 5.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, (mname, rep) in enumerate(items):
        ax = axes_flat[idx]
        cm = np.asarray(rep["metrics"]["confusion_matrix"], dtype=np.int64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = (cm / row_sums) * 100.0
        annot = np.array(
            [[f"{cm_norm[r, c]:.1f}%\n({cm[r, c]:,})" for c in range(cm.shape[1])] for r in range(cm.shape[0])]
        )
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="OrRd",
            vmin=0.0,
            vmax=100.0,
            xticklabels=list(class_names),
            yticklabels=list(class_names),
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{mname}\nMacro-F1={rep['metrics']['f1_macro']:.4f}", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Predicted Sentiment")
        ax.set_ylabel("True Sentiment")

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Phase 09 — Confusion Matrices Across Evaluated Models", fontweight="bold", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_class_error_rates(
    model_reports: Mapping[str, Mapping[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot per-class error rate (%) and per-class F1 across models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for mname, rep in model_reports.items():
        for cls_name, info in rep["per_class_analysis"]["classes"].items():
            rows.append(
                {
                    "Model": mname,
                    "Sentiment": cls_name,
                    "Error_Rate_Pct": float(info["error_rate_pct"]),
                    "F1_Score": float(info["f1_score"]),
                }
            )
    df = pd.DataFrame(rows)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    sns.barplot(data=df, x="Sentiment", y="Error_Rate_Pct", hue="Model", ax=axes[0])
    axes[0].set_title("Per-Class Error Rate (%) — Higher = Harder Class", fontweight="bold")
    axes[0].set_ylabel("Error Rate (%)")
    axes[0].set_ylim(0, 105)

    sns.barplot(data=df, x="Sentiment", y="F1_Score", hue="Model", ax=axes[1])
    axes[1].set_title("Per-Class F1-Score Across Models", fontweight="bold")
    axes[1].set_ylabel("F1-Score")
    axes[1].set_ylim(0, 1.05)

    fig.suptitle("Phase 09 — Empirical Per-Class Difficulty & Performance Breakdown", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confidence_and_calibration(
    pred_df: pd.DataFrame,
    calibration_summary: Mapping[str, Any],
    model_name: str,
    output_path: str | Path,
) -> Path | None:
    """Plot confidence distribution (correct vs incorrect) and reliability curve."""
    if not calibration_summary.get("probability_available", False):
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))

    valid = pred_df.dropna(subset=["confidence"])
    corr_conf = valid.loc[valid["is_correct"], "confidence"]
    err_conf = valid.loc[~valid["is_correct"], "confidence"]
    axes[0].hist(corr_conf, bins=20, alpha=0.65, label=f"Correct (n={len(corr_conf):,})", color="#2ca02c", density=True)
    if len(err_conf) > 0:
        axes[0].hist(err_conf, bins=20, alpha=0.65, label=f"Incorrect (n={len(err_conf):,})", color="#d62728", density=True)
    axes[0].axvline(
        float(calibration_summary["high_confidence_threshold"]),
        color="black",
        linestyle="--",
        label="High-Conf Threshold",
    )
    axes[0].set_title(f"Confidence Density — {model_name}", fontweight="bold")
    axes[0].set_xlabel("Predicted Softmax / Probability Confidence")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    bins = [b for b in calibration_summary.get("reliability_bins", []) if b["count"] > 0]
    axes[1].plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    if bins:
        xs = [b["mean_confidence"] for b in bins]
        ys = [b["empirical_accuracy"] for b in bins]
        axes[1].plot(xs, ys, "-o", color="#1f77b4", label=f"{model_name} (ECE={calibration_summary['expected_calibration_error_ece']:.4f})")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Mean Predicted Confidence")
    axes[1].set_ylabel("Empirical Accuracy")
    axes[1].set_title("Reliability Diagram (Calibration Assessment)", fontweight="bold")
    axes[1].legend()

    fig.suptitle("Phase 09 — Prediction Confidence & Calibration Diagnostics", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_error_rate_by_length(
    model_reports: Mapping[str, Mapping[str, Any]],
    output_path: str | Path,
) -> Path | None:
    """Plot error rate (%) across reproducible review word-length buckets."""
    rows = []
    for mname, rep in model_reports.items():
        len_sec = rep.get("length_analysis", {})
        for b in len_sec.get("buckets", []):
            if b["n_samples"] > 0:
                rows.append(
                    {
                        "Model": mname,
                        "Length_Bucket": b["bucket_label"],
                        "Error_Rate_Pct": float(b["error_rate_pct"]),
                        "Samples": int(b["n_samples"]),
                    }
                )
    if not rows:
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.lineplot(data=df, x="Length_Bucket", y="Error_Rate_Pct", hue="Model", marker="o", linewidth=2.2, ax=ax)
    ax.set_title("Phase 09 — Misclassification Rate Across Review Word-Length Buckets", fontweight="bold")
    ax.set_xlabel("Review Length Bucket (Words)", fontweight="bold")
    ax.set_ylabel("Error Rate (%)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_disagreement_matrix(
    disagreement_report: Mapping[str, Any],
    output_path: str | Path,
) -> Path | None:
    """Plot pairwise prediction agreement (%) heatmap across aligned models."""
    matrix_dict = disagreement_report.get("pairwise_agreement_pct")
    if not matrix_dict:
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(matrix_dict)
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    sns.heatmap(df, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=100.0, cbar=True, ax=ax)
    ax.set_title(
        f"Phase 09 — Pairwise Model Prediction Agreement (%)\n(Aligned on {disagreement_report['aligned_sample_count']:,} Common Review IDs)",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
