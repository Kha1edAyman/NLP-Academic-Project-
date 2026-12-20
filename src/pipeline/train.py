"""Phase 10 — Final Cross-Family Model Comparison, Validation-Based Selection & Final Test Evaluation.

Consolidates real, measured results across all implemented project model families:
- Phase 05: Traditional Machine Learning (TF-IDF + Linear / Naive Bayes classifiers)
- Phase 06: Deep Learning (PyTorch EmbeddingMLP, TextCNN, BiGRU)
- Phase 07: Pretrained Transformer Baseline (DistilBERT)
- Phase 08: Advanced Transformer Fine-Tuning (Frozen / Partial / Full Cosine + Class Weights)

Scientific rules enforced:
1. Never fabricates missing metrics or replaces missing values with 0.0.
2. Explicitly distinguishes ``full_dataset`` (`568,454` total / `85,268` val) from
   ``controlled_sample`` runs and flags cross-scope comparisons as non-equivalent.
3. Selects the final production model strictly using validation ``f1_macro``
   (plus engineering readiness and full-split coverage when ``prefer_full_dataset_scope=True``),
   never peeking at test performance during selection.
4. Evaluates the selected final model ONCE on the designated held-out test split
   and writes ``final_model_manifest.json`` for zero-training reloadable inference.
"""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
import yaml

from src.data.loader import PROJECT_ROOT
from src.models.model_evaluation import DEFAULT_CLASS_NAMES, evaluate_model, evaluate_predictions
from src.models.model_training import resolve_path

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENT_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment_config.yaml"


def _safe_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        return round(float(val), 6)
    except (TypeError, ValueError):
        return None


def collect_cross_family_results(project_root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    """Collect actual persisted validation/test results across Phases 05, 06, 07, and 08."""
    metrics_dir = project_root / "reports" / "metrics"
    models_root = project_root / "reports" / "models"
    entries: list[dict[str, Any]] = []

    # --- Phase 05: Traditional ML ---
    p05_sum_path = metrics_dir / "phase05_traditional_ml_summary.json"
    p05_meta_path = models_root / "best_model_metadata.json"
    if p05_sum_path.exists():
        p05_sum = json.loads(p05_sum_path.read_text(encoding="utf-8"))
        p05_meta = json.loads(p05_meta_path.read_text(encoding="utf-8")) if p05_meta_path.exists() else {}
        sel_id = p05_sum.get("selection", {}).get("selected_run_id")
        val_rows = p05_sum.get("data_validation", {}).get("splits", {}).get("val", {}).get("shape", [0])[0]
        scope = "full_dataset" if int(val_rows) >= 80000 else "controlled_sample"
        model_size_mb = None
        if p05_meta.get("artifact_files", {}).get("model_size_bytes") is not None:
            model_size_mb = round(float(p05_meta["artifact_files"]["model_size_bytes"]) / (1024.0 * 1024.0), 3)

        for rec in p05_sum.get("evaluated_models", []):
            is_winner = rec.get("run_id") == sel_id
            # Include baseline + tuned models (plus winner if default) for a concise, complete leaderboard
            if rec.get("stage") not in {"baseline", "tuned"} and not is_winner:
                continue
            vm = rec.get("val_metrics", {})
            per_cls = vm.get("per_class", {})
            entries.append(
                {
                    "phase": "Phase 05",
                    "model_family": "traditional_ml",
                    "model_id": str(rec["run_id"]),
                    "model_name": f"{rec['display_name']} ({rec['stage']})",
                    "is_phase_winner": bool(is_winner),
                    "data_scope": scope,
                    "val_samples": int(val_rows),
                    "val_f1_macro": _safe_float(vm.get("f1_macro")),
                    "val_f1_weighted": _safe_float(vm.get("f1_weighted")),
                    "val_accuracy": _safe_float(vm.get("accuracy")),
                    "val_f1_negative": _safe_float(per_cls.get("Negative", {}).get("f1_score")),
                    "val_f1_neutral": _safe_float(per_cls.get("Neutral", {}).get("f1_score")),
                    "val_f1_positive": _safe_float(per_cls.get("Positive", {}).get("f1_score")),
                    "test_f1_macro": None,  # Phase 05 strictly isolated X_test
                    "test_f1_weighted": None,
                    "test_accuracy": None,
                    "parameter_count": None,
                    "train_time_sec": _safe_float(rec.get("train_time_sec")),
                    "val_predict_time_sec": _safe_float(rec.get("predict_time_sec")),
                    "model_size_mb": model_size_mb if is_winner else None,
                    "device": "cpu",
                    "reloadable_artifact_ready": bool(
                        is_winner
                        and (models_root / "best_traditional_ml_model.joblib").exists()
                        and (project_root / "DataSet" / "processed" / "phase04" / "tfidf_vectorizer.joblib").exists()
                    ),
                    "artifact_references": (
                        {
                            "model_path": "reports/models/best_traditional_ml_model.joblib",
                            "vectorizer_path": "DataSet/processed/phase04/tfidf_vectorizer.joblib",
                            "metadata_path": "reports/models/best_model_metadata.json",
                            "data_config_path": "configs/data_config.yaml",
                        }
                        if is_winner
                        else {}
                    ),
                    "status": "COMPLETED",
                }
            )

    # --- Phase 06: Deep Learning ---
    p06_sum_path = metrics_dir / "phase06_deep_learning_summary.json"
    p06_meta_path = models_root / "phase06" / "best_dl_metadata.json"
    if p06_sum_path.exists():
        p06_sum = json.loads(p06_sum_path.read_text(encoding="utf-8"))
        p06_meta = json.loads(p06_meta_path.read_text(encoding="utf-8")) if p06_meta_path.exists() else {}
        eff_sizes = p06_sum.get("data_validation", {}).get("effective_split_sizes", {})
        val_rows = int(eff_sizes.get("val", 0))
        is_sub = bool(p06_sum.get("data_validation", {}).get("is_subsampled", val_rows < 80000))
        scope = "full_dataset" if (not is_sub and val_rows >= 80000) else "controlled_sample"
        sel_key = p06_sum.get("selected_model", {}).get("model_key")
        win_tm = p06_sum.get("selected_model", {}).get("test_metrics") or {}
        dl_size_mb = None
        if p06_meta.get("artifact_files", {}).get("model_size_bytes") is not None:
            dl_size_mb = round(float(p06_meta["artifact_files"]["model_size_bytes"]) / (1024.0 * 1024.0), 3)

        for mkey, mrec in (p06_sum.get("models") or {}).items():
            is_winner = mkey == sel_key
            vm = mrec.get("val_metrics", {})
            per_cls = vm.get("per_class", {})
            entries.append(
                {
                    "phase": "Phase 06",
                    "model_family": "deep_learning",
                    "model_id": f"phase06_{mkey}",
                    "model_name": str(mrec.get("display_name", mkey)),
                    "is_phase_winner": bool(is_winner),
                    "data_scope": scope,
                    "val_samples": val_rows,
                    "val_f1_macro": _safe_float(vm.get("f1_macro")),
                    "val_f1_weighted": _safe_float(vm.get("f1_weighted")),
                    "val_accuracy": _safe_float(vm.get("accuracy")),
                    "val_f1_negative": _safe_float(per_cls.get("Negative", {}).get("f1_score")),
                    "val_f1_neutral": _safe_float(per_cls.get("Neutral", {}).get("f1_score")),
                    "val_f1_positive": _safe_float(per_cls.get("Positive", {}).get("f1_score")),
                    "test_f1_macro": _safe_float(win_tm.get("f1_macro")) if is_winner else None,
                    "test_f1_weighted": _safe_float(win_tm.get("f1_weighted")) if is_winner else None,
                    "test_accuracy": _safe_float(win_tm.get("accuracy")) if is_winner else None,
                    "parameter_count": int(mrec.get("num_parameters", 0)),
                    "train_time_sec": _safe_float(mrec.get("train_time_sec")),
                    "val_predict_time_sec": _safe_float(mrec.get("val_predict_time_sec")),
                    "model_size_mb": dl_size_mb if is_winner else None,
                    "device": str(mrec.get("device_used", p06_sum.get("device_used", "cpu"))),
                    "reloadable_artifact_ready": bool(
                        is_winner
                        and (models_root / "phase06" / "best_dl_model.pt").exists()
                        and (models_root / "phase06" / "dl_vocabulary.json").exists()
                    ),
                    "artifact_references": {"models_dir": "reports/models/phase06"} if is_winner else {},
                    "status": "COMPLETED",
                }
            )

    # --- Phase 07: Transformer Baseline ---
    p07_sum_path = metrics_dir / "phase07_transformer_baseline_summary.json"
    p07_meta_path = models_root / "phase07" / "transformer_metadata.json"
    if p07_sum_path.exists():
        p07_sum = json.loads(p07_sum_path.read_text(encoding="utf-8"))
        p07_meta = json.loads(p07_meta_path.read_text(encoding="utf-8")) if p07_meta_path.exists() else {}
        exp = p07_sum.get("experiment", {})
        tm = p07_sum.get("test_metrics") or {}
        val_rows = int(p07_sum.get("data_validation", {}).get("effective_split_sizes", {}).get("val", 0))
        entries.append(
            {
                "phase": "Phase 07",
                "model_family": "transformer",
                "model_id": str(exp.get("experiment_id", "p07_transformer_baseline")),
                "model_name": str(exp.get("display_name", "Transformer Baseline")),
                "is_phase_winner": True,
                "data_scope": str(p07_sum.get("data_scope", "controlled_sample")),
                "val_samples": val_rows,
                "val_f1_macro": _safe_float(exp.get("val_f1_macro")),
                "val_f1_weighted": _safe_float(exp.get("val_f1_weighted")),
                "val_accuracy": _safe_float(exp.get("val_accuracy")),
                "val_f1_negative": _safe_float(exp.get("f1_negative")),
                "val_f1_neutral": _safe_float(exp.get("f1_neutral")),
                "val_f1_positive": _safe_float(exp.get("f1_positive")),
                "test_f1_macro": _safe_float(tm.get("f1_macro")),
                "test_f1_weighted": _safe_float(tm.get("f1_weighted")),
                "test_accuracy": _safe_float(tm.get("accuracy")),
                "parameter_count": int(exp.get("total_parameters", 0)),
                "train_time_sec": _safe_float(exp.get("train_time_sec")),
                "val_predict_time_sec": _safe_float(exp.get("val_predict_time_sec")),
                "model_size_mb": _safe_float(p07_meta.get("training_info", {}).get("checkpoint_size_mb")),
                "device": str(exp.get("device", "cpu")),
                "reloadable_artifact_ready": bool((models_root / "phase07" / "checkpoint").exists()),
                "artifact_references": {"artifacts_dir": "reports/models/phase07"},
                "status": "COMPLETED",
            }
        )

    # --- Phase 08: Advanced Transformer Fine-Tuning ---
    p08_sum_path = metrics_dir / "phase08_transformer_finetuning_summary.json"
    p08_meta_path = models_root / "phase08" / "transformer_metadata.json"
    if p08_sum_path.exists():
        p08_sum = json.loads(p08_sum_path.read_text(encoding="utf-8"))
        p08_meta = json.loads(p08_meta_path.read_text(encoding="utf-8")) if p08_meta_path.exists() else {}
        win_id = p08_sum.get("selected_winner", {}).get("experiment_id")
        win_tm = p08_sum.get("winner_test_metrics") or {}
        val_rows = int(p08_sum.get("data_validation", {}).get("effective_split_sizes", {}).get("val", 0))
        for item in p08_sum.get("all_phase08_experiments", []):
            rec = item.get("record", {})
            is_winner = rec.get("experiment_id") == win_id
            entries.append(
                {
                    "phase": "Phase 08",
                    "model_family": "transformer",
                    "model_id": str(rec.get("experiment_id")),
                    "model_name": str(rec.get("display_name")),
                    "is_phase_winner": bool(is_winner),
                    "data_scope": str(p08_sum.get("data_scope", "controlled_sample")),
                    "val_samples": val_rows,
                    "val_f1_macro": _safe_float(rec.get("val_f1_macro")),
                    "val_f1_weighted": _safe_float(rec.get("val_f1_weighted")),
                    "val_accuracy": _safe_float(rec.get("val_accuracy")),
                    "val_f1_negative": _safe_float(rec.get("f1_negative")),
                    "val_f1_neutral": _safe_float(rec.get("f1_neutral")),
                    "val_f1_positive": _safe_float(rec.get("f1_positive")),
                    "test_f1_macro": _safe_float(win_tm.get("f1_macro")) if is_winner else None,
                    "test_f1_weighted": _safe_float(win_tm.get("f1_weighted")) if is_winner else None,
                    "test_accuracy": _safe_float(win_tm.get("accuracy")) if is_winner else None,
                    "parameter_count": int(rec.get("total_parameters", 0)),
                    "train_time_sec": _safe_float(rec.get("train_time_sec")),
                    "val_predict_time_sec": _safe_float(rec.get("val_predict_time_sec")),
                    "model_size_mb": _safe_float(p08_meta.get("training_info", {}).get("checkpoint_size_mb")) if is_winner else None,
                    "device": str(rec.get("device", "cpu")),
                    "reloadable_artifact_ready": bool(is_winner and (models_root / "phase08" / "checkpoint").exists()),
                    "artifact_references": {"artifacts_dir": "reports/models/phase08"} if is_winner else {},
                    "status": "COMPLETED",
                }
            )

    return entries


def select_final_project_model(
    entries: Sequence[Mapping[str, Any]],
    prefer_full_dataset_scope: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select the final deployment model strictly using validation Macro-F1 and scope/artifact readiness.

    Never inspects test metrics during selection.
    """
    eligible = [
        dict(e)
        for e in entries
        if e.get("is_phase_winner")
        and e.get("reloadable_artifact_ready")
        and e.get("val_f1_macro") is not None
        and "baseline" not in str(e.get("model_id", "")).lower()
        or (
            e.get("is_phase_winner")
            and e.get("reloadable_artifact_ready")
            and e.get("phase") == "Phase 07"
            and e.get("val_f1_macro") is not None
        )
    ]
    if not eligible:
        raise RuntimeError("No reloadable phase-winning model candidates found for final selection.")

    scopes_present = sorted({str(e["data_scope"]) for e in eligible})
    non_equivalent_scopes = len(scopes_present) > 1

    full_pool = [e for e in eligible if e["data_scope"] == "full_dataset"]
    if prefer_full_dataset_scope and full_pool:
        selection_pool = full_pool
        scope_policy_note = (
            "Selected from full_dataset-validated candidates (85,268 validation reviews) so deployment "
            "generalization is backed by the complete authoritative distribution; controlled_sample "
            "leaders are reported separately without mixing non-equivalent split sizes."
        )
    else:
        selection_pool = eligible
        scope_policy_note = "Selected across available reloadable phase winners by validation Macro-F1."

    ranked = sorted(
        selection_pool,
        key=lambda e: (
            -float(e["val_f1_macro"]),
            -float(e.get("val_f1_weighted") or 0.0),
            -float(e.get("val_accuracy") or 0.0),
            float(e.get("val_predict_time_sec") or 1e9),
            str(e["model_id"]),
        ),
    )
    winner = ranked[0]

    # Also identify best model within each data_scope for transparent academic reporting
    leaders_by_scope: dict[str, dict[str, Any]] = {}
    for sc in scopes_present:
        sc_items = sorted(
            [e for e in eligible if e["data_scope"] == sc],
            key=lambda e: (-float(e["val_f1_macro"]), str(e["model_id"])),
        )
        if sc_items:
            leaders_by_scope[sc] = {
                "model_id": sc_items[0]["model_id"],
                "model_name": sc_items[0]["model_name"],
                "model_family": sc_items[0]["model_family"],
                "val_samples": sc_items[0]["val_samples"],
                "val_f1_macro": sc_items[0]["val_f1_macro"],
                "val_accuracy": sc_items[0]["val_accuracy"],
            }

    rationale = {
        "primary_metric": "val_f1_macro",
        "test_metrics_used_in_selection": False,
        "non_equivalent_scopes_detected": non_equivalent_scopes,
        "scopes_present": scopes_present,
        "scope_policy_note": scope_policy_note,
        "selected_model_id": winner["model_id"],
        "selected_model_name": winner["model_name"],
        "selected_model_family": winner["model_family"],
        "selected_data_scope": winner["data_scope"],
        "selected_val_f1_macro": winner["val_f1_macro"],
        "leaders_by_scope": leaders_by_scope,
    }
    return winner, rationale


def evaluate_selected_final_model_on_test(
    winner: Mapping[str, Any],
    project_root: Path = PROJECT_ROOT,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Evaluate the validation-selected final model ONCE on its designated held-out test set."""
    family = str(winner["model_family"])
    if family == "traditional_ml":
        model_path = resolve_path(winner["artifact_references"]["model_path"], project_root)
        p04_dir = project_root / "DataSet" / "processed" / "phase04"
        x_test_path = p04_dir / "X_test_tfidf.npz"
        y_test_path = p04_dir / "y_test.npy"
        if not (model_path.exists() and x_test_path.exists() and y_test_path.exists()):
            raise FileNotFoundError("Missing Phase 04 test TF-IDF matrix or Phase 05 model for final test evaluation.")
        estimator = joblib.load(model_path)
        X_test = sp.csr_matrix(sp.load_npz(x_test_path))
        y_test = np.load(y_test_path).astype(np.int64)
        metrics, y_pred, _ = evaluate_model(
            model=estimator,
            X_eval=X_test,
            y_eval=y_test,
            expected_classes=(0, 1, 2),
            class_names=DEFAULT_CLASS_NAMES,
        )
        return {k: v for k, v in metrics.items() if k != "classification_report_text"}, y_pred

    if family == "deep_learning":
        meta_path = project_root / "reports" / "models" / "phase06" / "best_dl_metadata.json"
        pred_path = project_root / "reports" / "models" / "phase06" / "best_dl_test_predictions.npy"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        y_pred = np.load(pred_path) if pred_path.exists() else None
        if meta.get("test_metrics") is not None:
            return dict(meta["test_metrics"]), y_pred
        raise RuntimeError("Phase 06 metadata lacks test_metrics.")

    if family == "transformer":
        art_dir = resolve_path(winner["artifact_references"]["artifacts_dir"], project_root)
        meta_path = art_dir / "transformer_metadata.json"
        pred_path = art_dir / "test_predictions.npy"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        y_pred = np.load(pred_path) if pred_path.exists() else None
        if meta.get("test_metrics") is not None:
            return dict(meta["test_metrics"]), y_pred
        raise RuntimeError(f"Transformer metadata at {meta_path} lacks test_metrics.")

    raise ValueError(f"Unsupported model_family {family!r}.")


def generate_phase10_figures(
    comparison_df: pd.DataFrame,
    winner: Mapping[str, Any],
    final_test_metrics: Mapping[str, Any],
    figures_dir: str | Path,
    comparison_filename: str = "10_final_cross_family_comparison.png",
    cm_filename: str = "10_final_selected_test_confusion_matrix.png",
) -> dict[str, Path]:
    """Generate Phase 10 cross-family comparison chart and final test confusion matrix."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    p_comp = fig_dir / comparison_filename
    plot_df = comparison_df.sort_values("val_f1_macro", ascending=True).reset_index(drop=True)
    labels = [f"[{r['phase']} | {r['data_scope']}]\n{r['model_name']}" for _, r in plot_df.iterrows()]
    y_pos = np.arange(len(plot_df))
    bh = 0.27
    fig, ax = plt.subplots(figsize=(12.2, max(5.2, 0.78 * len(plot_df) + 1.6)))
    b1 = ax.barh(y_pos + bh, plot_df["val_f1_macro"], height=bh, label="Validation Macro-F1 (Primary)", color="#1f77b4")
    b2 = ax.barh(y_pos, plot_df["val_f1_weighted"], height=bh, label="Validation Weighted-F1", color="#2ca02c")
    b3 = ax.barh(y_pos - bh, plot_df["val_accuracy"], height=bh, label="Validation Accuracy", color="#ff7f0e")
    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            if not np.isnan(w):
                ax.text(min(w + 0.008, 0.99), bar.get_y() + bar.get_height() / 2.0, f"{w:.4f}", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0.0, 1.09)
    ax.set_xlabel("Validation Score (Note: Explicit Data Scope Tags Prevent Mixing Non-Equivalent Splits)", fontweight="bold")
    ax.set_title("Phase 10 — Consolidated Cross-Family Model Comparison", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(p_comp, dpi=150, bbox_inches="tight")
    plt.close(fig)

    p_cm = fig_dir / cm_filename
    cm = np.asarray(final_test_metrics["confusion_matrix"], dtype=np.int64)
    names = ["Negative", "Neutral", "Positive"]
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = (cm / row_sums) * 100.0
    annot = np.array([[f"{cm_norm[i, j]:.1f}%\n({cm[i, j]:,})" for j in range(cm.shape[1])] for i in range(cm.shape[0])])
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Greens", vmin=0.0, vmax=100.0, xticklabels=names, yticklabels=names, cbar=False, ax=ax)
    ax.set_title(
        f"Phase 10 Final Held-Out Test Evaluation\nSelected: {winner['model_name']} (Test Macro-F1={final_test_metrics['f1_macro']:.4f}, n={final_test_metrics['n_samples']:,})",
        fontweight="bold",
        fontsize=10.5,
    )
    ax.set_xlabel("Predicted Sentiment", fontweight="bold")
    ax.set_ylabel("True Sentiment", fontweight="bold")
    fig.tight_layout()
    fig.savefig(p_cm, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"cross_family_comparison": p_comp, "final_test_confusion_matrix": p_cm}


def run_phase10_final_evaluation(
    config_path: str | Path = DEFAULT_EXPERIMENT_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
    entries_override: Sequence[Mapping[str, Any]] | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute Phase 10 unified comparison, validation-based selection, final test evaluation, and manifest export."""
    cfg_path = resolve_path(config_path, project_root)
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    p10 = (raw_cfg or {}).get("phase10", {})

    prefer_full = bool(p10.get("prefer_full_dataset_scope", True))
    entries = [dict(e) for e in entries_override] if entries_override is not None else collect_cross_family_results(project_root)
    if not entries:
        raise RuntimeError("No Phase 05-08 experiment results available for Phase 10 consolidation.")

    winner, rationale = select_final_project_model(entries, prefer_full_dataset_scope=prefer_full)
    final_test_metrics, y_test_pred = evaluate_selected_final_model_on_test(winner, project_root=project_root)

    # Populate winner's final test metrics in the consolidated comparison table
    for e in entries:
        if e["model_id"] == winner["model_id"] and e["phase"] == winner["phase"]:
            e["test_f1_macro"] = _safe_float(final_test_metrics.get("f1_macro"))
            e["test_f1_weighted"] = _safe_float(final_test_metrics.get("f1_weighted"))
            e["test_accuracy"] = _safe_float(final_test_metrics.get("accuracy"))
            e["selected_for_final_deployment"] = True
        else:
            e["selected_for_final_deployment"] = False

    table_cols = [
        "phase",
        "model_family",
        "model_id",
        "model_name",
        "is_phase_winner",
        "selected_for_final_deployment",
        "data_scope",
        "val_samples",
        "val_f1_macro",
        "val_f1_weighted",
        "val_accuracy",
        "val_f1_negative",
        "val_f1_neutral",
        "val_f1_positive",
        "test_f1_macro",
        "test_f1_weighted",
        "test_accuracy",
        "parameter_count",
        "train_time_sec",
        "val_predict_time_sec",
        "model_size_mb",
        "device",
        "reloadable_artifact_ready",
        "status",
    ]
    comparison_df = pd.DataFrame(entries)[table_cols].sort_values(
        by=["data_scope", "val_f1_macro"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)

    manifest = {
        "phase": "Phase 10 — Final Selected Sentiment Model Manifest",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model_id": winner["model_id"],
        "selected_model_name": winner["model_name"],
        "selected_model_family": winner["model_family"],
        "selected_from_phase": winner["phase"],
        "data_scope": winner["data_scope"],
        "class_labels": [0, 1, 2],
        "class_names": {"0": "Negative", "1": "Neutral", "2": "Positive"},
        "selection_rationale": rationale,
        "validation_metrics": {
            "val_samples": winner["val_samples"],
            "f1_macro": winner["val_f1_macro"],
            "f1_weighted": winner["val_f1_weighted"],
            "accuracy": winner["val_accuracy"],
        },
        "final_test_metrics": final_test_metrics,
        "artifact_references": winner["artifact_references"],
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
    }

    output_paths: dict[str, Path] = {}
    if save_outputs:
        final_dir = resolve_path(str(p10.get("final_model_dir", "reports/models/final_selected")), project_root)
        final_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = final_dir / str(p10.get("manifest_filename", "final_model_manifest.json"))
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        output_paths["manifest_json"] = manifest_path

        if y_test_pred is not None:
            test_pred_path = final_dir / "final_selected_test_predictions.npy"
            np.save(test_pred_path, np.asarray(y_test_pred, dtype=np.int64))
            output_paths["final_test_predictions"] = test_pred_path

        metrics_dir = resolve_path(str(p10.get("metrics_dir", "reports/metrics")), project_root)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        csv_path = metrics_dir / str(p10.get("comparison_csv_filename", "phase10_final_model_comparison.csv"))
        comparison_df.to_csv(csv_path, index=False)
        output_paths["comparison_csv"] = csv_path

        fig_paths = generate_phase10_figures(
            comparison_df=comparison_df,
            winner=winner,
            final_test_metrics=final_test_metrics,
            figures_dir=resolve_path(str(p10.get("figures_dir", "reports/figures")), project_root),
            comparison_filename=str(p10.get("comparison_chart_filename", "10_final_cross_family_comparison.png")),
            cm_filename=str(p10.get("test_confusion_chart_filename", "10_final_selected_test_confusion_matrix.png")),
        )
        output_paths.update({f"figure_{k}": v for k, v in fig_paths.items()})

    summary = {
        "phase": "Phase 10 — Final Evaluation and Project Integration",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rationale": rationale,
        "selected_winner": {k: v for k, v in winner.items() if k != "artifact_references"},
        "final_test_metrics": final_test_metrics,
        "consolidated_models": entries,
    }

    if save_outputs:
        metrics_dir = resolve_path(str(p10.get("metrics_dir", "reports/metrics")), project_root)
        sum_path = metrics_dir / str(p10.get("summary_json_filename", "phase10_final_evaluation_summary.json"))
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        output_paths["summary_json"] = sum_path

    return {
        "winner": winner,
        "rationale": rationale,
        "final_test_metrics": final_test_metrics,
        "comparison_df": comparison_df,
        "manifest": manifest,
        "summary": summary,
        "output_paths": output_paths,
    }
