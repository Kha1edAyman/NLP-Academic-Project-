"""End-to-end Phase 05 Traditional ML pipeline, persistence, and reproducible inference.

Consumes Phase 04 sparse TF-IDF artifacts via
``src.preprocessing.text_processor.load_phase04_tfidf_data()`` without modifying
any Phase 01-04 artifacts on disk. Trains a DummyClassifier baseline and
multiple traditional ML classifiers on ``X_train``, compares and tunes them
strictly on ``X_val`` using Macro-F1 as the primary selection metric, persists
the selected model with full metadata, and exposes reusable inference and
Phase 06 artifact-loading APIs.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.loader import PROJECT_ROOT, compute_file_sha256
from src.features.vectorizer import load_vectorizer
from src.models.model_evaluation import (
    DEFAULT_CLASS_NAMES,
    build_comparison_table,
    generate_phase05_figures,
    summarize_error_patterns,
)
from src.models.model_selection import (
    ModelSelectionResult,
    ModelTuningSummary,
    select_best_model,
    tune_all_models,
)
from src.models.model_training import (
    DEFAULT_MODEL_CONFIG_PATH,
    Phase05Config,
    Phase05DataBundle,
    TrainedModelResult,
    load_and_validate_phase04_data,
    load_model_config,
    resolve_path,
    train_baseline_model,
    train_default_models,
    validate_phase05_data,
)
from src.preprocessing.text_processor import load_phase04_config

logger = logging.getLogger(__name__)


def _current_process_rss_mb() -> float | None:
    """Return current process RSS memory in MB if psutil is installed."""
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def _collect_phase04_hashes(
    data_config_path: Path,
    project_root: Path,
) -> tuple[dict[str, str], Path | None]:
    """Capture SHA-256 hashes of Phase 04 artifacts on disk for immutability verification."""
    if not data_config_path.exists():
        return {}, None
    p04_cfg = load_phase04_config(data_config_path)
    out_dir = resolve_path(p04_cfg.output_dir, project_root)
    paths = {
        "X_train_tfidf": out_dir / p04_cfg.train_tfidf_filename,
        "X_val_tfidf": out_dir / p04_cfg.val_tfidf_filename,
        "X_test_tfidf": out_dir / p04_cfg.test_tfidf_filename,
        "y_train": out_dir / p04_cfg.y_train_filename,
        "y_val": out_dir / p04_cfg.y_val_filename,
        "y_test": out_dir / p04_cfg.y_test_filename,
        "tfidf_vectorizer": out_dir / p04_cfg.vectorizer_filename,
    }
    hashes: dict[str, str] = {}
    for key, p in paths.items():
        if p.exists():
            hashes[key] = compute_file_sha256(p)
    vec_path = paths["tfidf_vectorizer"] if paths["tfidf_vectorizer"].exists() else None
    return hashes, vec_path


def _validate_cleaned_text_inputs(texts: str | Sequence[str]) -> tuple[list[str], bool]:
    """Validate and normalize cleaned text inference inputs."""
    if isinstance(texts, str):
        return [texts], True
    if not isinstance(texts, Sequence) or isinstance(texts, (bytes, bytearray)):
        raise TypeError(
            f"texts must be a string or sequence of cleaned strings, got {type(texts).__name__}."
        )
    items = list(texts)
    if not items:
        raise ValueError("texts must contain at least one cleaned review string.")
    for idx, item in enumerate(items):
        if not isinstance(item, str):
            raise TypeError(
                f"Every item in texts must be a string; element at index {idx} has type {type(item).__name__}."
            )
    return items, False


def _validate_inference_components(model: Any, vectorizer: Any) -> int:
    """Validate that ``vectorizer`` and ``model`` are fitted and dimension-compatible."""
    if not isinstance(vectorizer, TfidfVectorizer) or not hasattr(vectorizer, "vocabulary_") or not vectorizer.vocabulary_:
        raise ValueError("vectorizer must be a fitted scikit-learn TfidfVectorizer with a non-empty vocabulary_.")
    if not hasattr(model, "predict"):
        raise TypeError(f"model must implement predict(), got {type(model).__name__}.")
    vocab_size = int(len(vectorizer.vocabulary_))
    model_n_features = getattr(model, "n_features_in_", None)
    if model_n_features is not None and int(model_n_features) != vocab_size:
        raise ValueError(
            f"Feature dimension mismatch between vectorizer (vocabulary_size={vocab_size}) "
            f"and model (n_features_in_={int(model_n_features)})."
        )
    return vocab_size


def predict_cleaned_texts(
    texts: str | Sequence[str],
    model: Any,
    vectorizer: TfidfVectorizer,
    class_names: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Run reproducible inference on already-cleaned text(s) using the Phase 04 vectorizer.

    Strictly uses ``vectorizer.transform()`` (never fits or refits). Exposes
    calibrated class probabilities ONLY when ``model`` natively supports
    ``predict_proba``; otherwise exposes raw ``decision_function`` margins with
    ``probabilities=None`` and an explicit note.
    """
    _validate_inference_components(model, vectorizer)
    cleaned_list, single_input = _validate_cleaned_text_inputs(texts)
    label_map = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}

    # Transform only — never fit or refit the Phase 04 vectorizer.
    X_sparse = sp.csr_matrix(vectorizer.transform(cleaned_list))
    model_n_features = getattr(model, "n_features_in_", None)
    if model_n_features is not None and X_sparse.shape[1] != int(model_n_features):
        raise ValueError(
            f"Transformed feature count ({X_sparse.shape[1]}) != model expected ({int(model_n_features)})."
        )

    pred_ids = np.asarray(model.predict(X_sparse), dtype=np.int64)
    pred_labels = [label_map.get(int(cid), f"Class_{int(cid)}") for cid in pred_ids.tolist()]

    model_classes = [int(c) for c in getattr(model, "classes_", sorted(label_map.keys()))]
    model_class_names = [label_map.get(c, f"Class_{c}") for c in model_classes]

    probabilities: list[dict[str, float]] | None = None
    probability_matrix: np.ndarray | None = None
    decision_scores: list[dict[str, float]] | None = None
    decision_matrix: np.ndarray | None = None
    score_type = "none"
    probability_note: str | None = None

    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X_sparse), dtype=np.float64)
        probability_matrix = proba
        probabilities = [
            {name: round(float(row[j]), 6) for j, name in enumerate(model_class_names)}
            for row in proba
        ]
        score_type = "predict_proba"
    elif hasattr(model, "decision_function"):
        raw_scores = np.asarray(model.decision_function(X_sparse), dtype=np.float64)
        if raw_scores.ndim == 1:
            raw_scores = np.column_stack([-raw_scores, raw_scores])
        decision_matrix = raw_scores
        decision_scores = [
            {name: round(float(row[j]), 6) for j, name in enumerate(model_class_names[: raw_scores.shape[1]])}
            for row in raw_scores
        ]
        score_type = "decision_function"
        probability_note = (
            f"{type(model).__name__} does not implement predict_proba(); raw signed decision_function "
            "margins are exposed instead of fabricated probabilities."
        )
    else:
        probability_note = (
            f"{type(model).__name__} exposes neither predict_proba() nor decision_function(); "
            "only class predictions are returned."
        )

    return {
        "n_samples": len(cleaned_list),
        "single_input": single_input,
        "predictions": pred_ids.tolist(),
        "predicted_labels": pred_labels,
        "score_type": score_type,
        "supports_predict_proba": score_type == "predict_proba",
        "probabilities": probabilities,
        "probability_matrix": probability_matrix,
        "decision_scores": decision_scores,
        "decision_matrix": decision_matrix,
        "probability_note": probability_note,
        "feature_shape": [int(X_sparse.shape[0]), int(X_sparse.shape[1])],
    }


class TraditionalMLPredictor:
    """Reusable inference wrapper binding the saved Phase 04 vectorizer and Phase 05 classifier."""

    def __init__(
        self,
        model: Any,
        vectorizer: TfidfVectorizer,
        class_names: Mapping[int, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        _validate_inference_components(model, vectorizer)
        self.model = model
        self.vectorizer = vectorizer
        self.class_names = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
        self.metadata = dict(metadata or {})

    @classmethod
    def from_artifacts(
        cls,
        model_path: str | Path,
        vectorizer_path: str | Path,
        metadata_path: str | Path | None = None,
        class_names: Mapping[int, str] | None = None,
    ) -> "TraditionalMLPredictor":
        """Load persisted model, metadata, and Phase 04 vectorizer from disk."""
        model = load_selected_model(model_path)
        vectorizer = load_vectorizer(vectorizer_path)
        meta: dict[str, Any] = {}
        resolved_names = dict(class_names) if class_names else None
        if metadata_path is not None and Path(metadata_path).exists():
            meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
            if resolved_names is None and isinstance(meta.get("class_names"), dict):
                resolved_names = {int(k): str(v) for k, v in meta["class_names"].items()}
        return cls(
            model=model,
            vectorizer=vectorizer,
            class_names=resolved_names or DEFAULT_CLASS_NAMES,
            metadata=meta,
        )

    def predict(self, cleaned_texts: str | Sequence[str]) -> dict[str, Any]:
        """Predict sentiment classes and available confidence/margin scores for cleaned text(s)."""
        return predict_cleaned_texts(
            texts=cleaned_texts,
            model=self.model,
            vectorizer=self.vectorizer,
            class_names=self.class_names,
        )


def load_selected_model(model_path: str | Path) -> Any:
    """Reload a joblib-serialized Phase 05 classifier from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved Phase 05 model not found: {path}")
    model = joblib.load(path)
    if not hasattr(model, "predict"):
        raise TypeError(f"Loaded artifact from {path} does not implement predict().")
    return model


def save_selected_model_artifacts(
    selection: ModelSelectionResult,
    config: Phase05Config,
    vectorizer: TfidfVectorizer,
    error_analysis: Mapping[str, Any],
    project_root: Path = PROJECT_ROOT,
    phase04_hashes: Mapping[str, str] | None = None,
    vectorizer_path: Path | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Persist the selected classifier, metadata, config, and validation predictions."""
    winner = selection.selected_result
    models_dir = resolve_path(config.artifacts.models_dir, project_root)
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / config.artifacts.best_model_filename
    joblib.dump(winner.estimator, model_path, compress=config.artifacts.joblib_compress)

    val_pred_path = models_dir / config.artifacts.best_val_predictions_filename
    np.save(val_pred_path, np.asarray(winner.y_val_pred, dtype=np.int64))

    model_config_payload = {
        "selected_run_id": winner.run_id,
        "model_key": winner.model_key,
        "display_name": winner.display_name,
        "stage": winner.stage,
        "estimator_class": type(winner.estimator).__name__,
        "hyperparameters": dict(winner.params),
        "fitted_estimator_params": {
            k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
            for k, v in winner.estimator.get_params().items()
        },
        "phase05_config": config.to_dict(),
    }
    config_out_path = models_dir / config.artifacts.best_model_config_filename
    config_out_path.write_text(json.dumps(model_config_payload, indent=2), encoding="utf-8")

    rel_vec_path: str | None = None
    if vectorizer_path is not None:
        try:
            rel_vec_path = vectorizer_path.resolve().relative_to(Path(project_root).resolve()).as_posix()
        except ValueError:
            rel_vec_path = str(vectorizer_path)

    metadata: dict[str, Any] = {
        "phase": "Phase 05 — Traditional Machine Learning",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_run_id": winner.run_id,
        "model_key": winner.model_key,
        "display_name": winner.display_name,
        "stage": winner.stage,
        "estimator_class": type(winner.estimator).__name__,
        "supports_predict_proba": bool(hasattr(winner.estimator, "predict_proba")),
        "supports_decision_function": bool(hasattr(winner.estimator, "decision_function")),
        "hyperparameters": dict(winner.params),
        "class_labels": list(config.data.expected_classes),
        "class_names": {str(k): v for k, v in config.data.class_names.items()},
        "validation_metrics": {
            k: v
            for k, v in winner.val_metrics.items()
            if k not in ("classification_report_text",)
        },
        "validation_error_analysis": dict(error_analysis),
        "training_info": {
            "fitted_on": winner.fitted_on,
            "test_set_touched": False,
            "random_seed": int(config.random_seed),
            "train_time_sec": round(float(winner.train_time_sec), 6),
            "predict_time_sec": round(float(winner.predict_time_sec), 6),
            "converged": bool(winner.converged),
            "warnings": list(winner.warnings),
            "n_iter": winner.n_iter,
            "n_features_in": int(getattr(winner.estimator, "n_features_in_", len(vectorizer.vocabulary_))),
        },
        "selection_summary": selection.to_dict(),
        "vectorizer_reference": {
            "path": rel_vec_path,
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
            "sha256": (phase04_hashes or {}).get("tfidf_vectorizer"),
        },
        "phase04_input_sha256": dict(phase04_hashes or {}),
        "artifact_files": {
            "model_joblib": model_path.name,
            "model_sha256": compute_file_sha256(model_path),
            "model_size_bytes": int(model_path.stat().st_size),
            "model_config_json": config_out_path.name,
            "val_predictions_npy": val_pred_path.name,
            "val_predictions_sha256": compute_file_sha256(val_pred_path),
        },
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
            "numpy_version": np.__version__,
        },
    }

    metadata_out_path = models_dir / config.artifacts.best_model_metadata_filename
    metadata_out_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return (
        {
            "best_model": model_path,
            "best_model_metadata": metadata_out_path,
            "best_model_config": config_out_path,
            "best_val_predictions": val_pred_path,
        },
        metadata,
    )


def build_phase05_report_payloads(
    all_results: Sequence[TrainedModelResult],
    tuning_summaries: Mapping[str, ModelTuningSummary],
    selection: ModelSelectionResult,
    error_analysis: Mapping[str, Any],
    data_validation: Mapping[str, Any],
    config: Phase05Config,
    runtime_and_memory: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build canonical summary, tuning, and classification-report payloads for Phase 05."""
    record_dicts = [r.to_summary_dict() for r in all_results]
    classification_reports = {
        r.run_id: {
            "model_key": r.model_key,
            "display_name": r.display_name,
            "stage": r.stage,
            "params": r.params,
            "report_dict": r.val_metrics["classification_report_dict"],
            "report_text": r.val_metrics["classification_report_text"],
            "confusion_matrix": r.val_metrics["confusion_matrix"],
        }
        for r in all_results
    }

    tuning_payload = {
        "search_strategy": config.training.search_strategy,
        "primary_metric": config.training.primary_metric,
        "random_seed": int(config.random_seed),
        "test_set_touched": False,
        "models": {k: v.to_dict() for k, v in tuning_summaries.items()},
    }

    summary: dict[str, Any] = {
        "phase": "Phase 05 — Traditional Machine Learning",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_set_touched": False,
        "fitted_on": "train_only",
        "evaluated_on": "validation_only",
        "data_validation": dict(data_validation),
        "selection": selection.to_dict(),
        "validation_error_analysis": dict(error_analysis),
        "evaluated_models": record_dicts,
        "tuning_overview": {
            k: {
                "total_candidates": v.total_candidates,
                "total_search_time_sec": round(v.total_search_time_sec, 4),
                "default_primary_score": v.default_primary_score,
                "best_primary_score": v.best_primary_score,
                "delta_vs_default": v.delta_vs_default,
                "improved_over_default": v.improved_over_default,
                "best_params": v.best_result.params,
            }
            for k, v in tuning_summaries.items()
        },
        "runtime_and_memory": dict(runtime_and_memory) if runtime_and_memory is not None else {},
        "config": config.to_dict(),
    }
    return summary, tuning_payload, classification_reports


def save_phase05_metrics_reports(
    all_results: Sequence[TrainedModelResult],
    comparison_df: pd.DataFrame,
    tuning_summaries: Mapping[str, ModelTuningSummary],
    selection: ModelSelectionResult,
    error_analysis: Mapping[str, Any],
    data_validation: Mapping[str, Any],
    config: Phase05Config,
    project_root: Path = PROJECT_ROOT,
    runtime_and_memory: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Persist the four Phase 05 CSV/JSON metrics reports under ``reports/metrics/``.

    Shared by both ``run_phase05_pipeline()`` and the Phase 05 notebook so CLI
    and notebook execution produce identical persisted metrics artifacts.
    """
    summary, tuning_payload, classification_reports = build_phase05_report_payloads(
        all_results=all_results,
        tuning_summaries=tuning_summaries,
        selection=selection,
        error_analysis=error_analysis,
        data_validation=data_validation,
        config=config,
        runtime_and_memory=runtime_and_memory,
    )

    metrics_dir = resolve_path(config.reports.metrics_dir, project_root)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    comp_csv_path = metrics_dir / config.reports.comparison_csv_filename
    comparison_df.to_csv(comp_csv_path, index=False)

    summary_json_path = metrics_dir / config.reports.summary_json_filename
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tuning_json_path = metrics_dir / config.reports.tuning_json_filename
    tuning_json_path.write_text(json.dumps(tuning_payload, indent=2), encoding="utf-8")

    cls_rep_path = metrics_dir / config.reports.classification_reports_filename
    cls_rep_path.write_text(json.dumps(classification_reports, indent=2), encoding="utf-8")

    report_paths = {
        "comparison_csv": comp_csv_path,
        "summary_json": summary_json_path,
        "tuning_json": tuning_json_path,
        "classification_reports_json": cls_rep_path,
    }
    return report_paths, summary


def load_phase05_artifacts(
    config_path: str | Path = DEFAULT_MODEL_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
    load_phase04_vectorizer: bool = False,
) -> dict[str, Any]:
    """Load persisted Phase 05 artifacts for downstream consumption in Phase 06+.

    Returns a dictionary containing:
    ``model``, ``metadata``, ``model_config``, ``val_predictions``,
    ``comparison_df``, ``summary``, ``tuning_results``, and optionally
    ``vectorizer`` (when ``load_phase04_vectorizer=True``).
    """
    cfg = load_model_config(config_path)
    models_dir = resolve_path(cfg.artifacts.models_dir, project_root)
    metrics_dir = resolve_path(cfg.reports.metrics_dir, project_root)

    model_path = models_dir / cfg.artifacts.best_model_filename
    metadata_path = models_dir / cfg.artifacts.best_model_metadata_filename
    model_cfg_path = models_dir / cfg.artifacts.best_model_config_filename
    val_pred_path = models_dir / cfg.artifacts.best_val_predictions_filename
    comp_csv_path = metrics_dir / cfg.reports.comparison_csv_filename
    summary_json_path = metrics_dir / cfg.reports.summary_json_filename
    tuning_json_path = metrics_dir / cfg.reports.tuning_json_filename

    for required in (model_path, metadata_path, model_cfg_path, val_pred_path):
        if not required.exists():
            raise FileNotFoundError(
                f"Required Phase 05 artifact not found at {required}. "
                "Run 'python scripts/run_phase05.py' first."
            )

    payload: dict[str, Any] = {
        "model": load_selected_model(model_path),
        "metadata": json.loads(metadata_path.read_text(encoding="utf-8")),
        "model_config": json.loads(model_cfg_path.read_text(encoding="utf-8")),
        "val_predictions": np.load(val_pred_path),
        "comparison_df": pd.read_csv(comp_csv_path) if comp_csv_path.exists() else None,
        "summary": json.loads(summary_json_path.read_text(encoding="utf-8")) if summary_json_path.exists() else None,
        "tuning_results": json.loads(tuning_json_path.read_text(encoding="utf-8")) if tuning_json_path.exists() else None,
        "artifact_paths": {
            "model": model_path,
            "metadata": metadata_path,
            "model_config": model_cfg_path,
            "val_predictions": val_pred_path,
            "comparison_csv": comp_csv_path,
            "summary_json": summary_json_path,
            "tuning_json": tuning_json_path,
        },
    }

    if load_phase04_vectorizer:
        data_cfg_path = resolve_path(cfg.data.data_config_path, project_root)
        p04_cfg = load_phase04_config(data_cfg_path)
        vec_path = resolve_path(p04_cfg.output_dir, project_root) / p04_cfg.vectorizer_filename
        payload["vectorizer"] = load_vectorizer(vec_path)

    return payload


@dataclass
class Phase05PipelineResult:
    """Container holding all Phase 05 trained results, comparison data, and saved paths."""

    config: Phase05Config
    data_validation: dict[str, Any]
    baseline_result: TrainedModelResult | None
    default_results: dict[str, TrainedModelResult]
    tuning_summaries: dict[str, ModelTuningSummary]
    all_evaluated_results: list[TrainedModelResult]
    comparison_df: pd.DataFrame
    selection: ModelSelectionResult
    error_analysis: dict[str, Any]
    summary: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    output_paths: dict[str, Path] = field(default_factory=dict)


def run_phase05_pipeline(
    config_path: str | Path = DEFAULT_MODEL_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
    phase05_config: Phase05Config | None = None,
    data_bundle: Phase05DataBundle | None = None,
    save_outputs: bool = True,
) -> Phase05PipelineResult:
    """Execute the complete Phase 05 Traditional Machine Learning workflow.

    Note: ``X_test`` and ``y_test`` are validated structurally at load time and
    are never passed to model training, hyperparameter tuning, or model selection.
    """
    pipeline_t0 = time.perf_counter()
    rss_start = _current_process_rss_mb()

    cfg = phase05_config if phase05_config is not None else load_model_config(config_path)
    cfg.validate()

    data_cfg_path = resolve_path(cfg.data.data_config_path, project_root)
    phase04_hashes_before: dict[str, str] = {}
    vectorizer_disk_path: Path | None = None

    if data_bundle is None:
        phase04_hashes_before, vectorizer_disk_path = _collect_phase04_hashes(data_cfg_path, project_root)
        bundle = load_and_validate_phase04_data(cfg, project_root=project_root)
    else:
        val_summary = validate_phase05_data(
            X_train=data_bundle.X_train,
            X_val=data_bundle.X_val,
            X_test=data_bundle.X_test,
            y_train=data_bundle.y_train,
            y_val=data_bundle.y_val,
            y_test=data_bundle.y_test,
            vectorizer=data_bundle.vectorizer,
            expected_classes=cfg.data.expected_classes,
            class_names=cfg.data.class_names,
        )
        bundle = Phase05DataBundle(
            X_train=data_bundle.X_train,
            X_val=data_bundle.X_val,
            X_test=data_bundle.X_test,
            y_train=np.asarray(data_bundle.y_train, dtype=np.int64),
            y_val=np.asarray(data_bundle.y_val, dtype=np.int64),
            y_test=np.asarray(data_bundle.y_test, dtype=np.int64),
            vectorizer=data_bundle.vectorizer,
            validation_summary=val_summary,
        )

    rss_after_load = _current_process_rss_mb()

    # Step 1: Baseline model (DummyClassifier)
    baseline_result: TrainedModelResult | None = None
    if cfg.baseline.enabled:
        logger.info("Training baseline classifier (%s)...", cfg.baseline.strategy)
        baseline_result = train_baseline_model(
            X_train=bundle.X_train,
            y_train=bundle.y_train,
            X_val=bundle.X_val,
            y_val=bundle.y_val,
            config=cfg,
        )

    # Step 2: Default traditional ML models
    logger.info("Training default traditional ML models...")
    default_results = train_default_models(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_val=bundle.X_val,
        y_val=bundle.y_val,
        config=cfg,
    )

    # Step 3: Controlled hyperparameter tuning (strictly train fit + validation selection)
    logger.info("Running controlled hyperparameter tuning (%s)...", cfg.training.search_strategy)
    tuning_summaries = tune_all_models(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_val=bundle.X_val,
        y_val=bundle.y_val,
        config=cfg,
        default_results=default_results,
    )

    rss_after_tuning = _current_process_rss_mb()

    # Step 4: Collect evaluated runs & build validation comparison table
    all_results: list[TrainedModelResult] = []
    if baseline_result is not None:
        all_results.append(baseline_result)
    for model_key in cfg.models:
        if model_key in default_results:
            all_results.append(default_results[model_key])
        if model_key in tuning_summaries:
            all_results.append(tuning_summaries[model_key].best_result)

    record_dicts = [r.to_summary_dict() for r in all_results]
    comparison_df = build_comparison_table(record_dicts, primary_metric=cfg.training.primary_metric)

    # Step 5: Validation-based model selection (test set strictly untouched)
    selection = select_best_model(
        candidates=all_results,
        primary_metric=cfg.training.primary_metric,
        baseline_result=baseline_result,
        exclude_baseline=True,
    )

    # Step 6: Validation error analysis for the selected model
    error_analysis = summarize_error_patterns(
        y_true=bundle.y_val,
        y_pred=selection.selected_result.y_val_pred,
        expected_classes=cfg.data.expected_classes,
        class_names=cfg.data.class_names,
    )

    total_elapsed = float(time.perf_counter() - pipeline_t0)
    rss_end = _current_process_rss_mb()
    peak_observed_rss = max(
        [v for v in (rss_start, rss_after_load, rss_after_tuning, rss_end) if v is not None],
        default=None,
    )

    runtime_and_memory = {
        "total_pipeline_time_sec": round(total_elapsed, 4),
        "rss_start_mb": rss_start,
        "rss_after_load_mb": rss_after_load,
        "rss_after_tuning_mb": rss_after_tuning,
        "rss_end_mb": rss_end,
        "peak_observed_rss_mb": peak_observed_rss,
    }

    summary, _, _ = build_phase05_report_payloads(
        all_results=all_results,
        tuning_summaries=tuning_summaries,
        selection=selection,
        error_analysis=error_analysis,
        data_validation=bundle.validation_summary,
        config=cfg,
        runtime_and_memory=runtime_and_memory,
    )

    output_paths: dict[str, Path] = {}
    metadata: dict[str, Any] = {}

    if save_outputs:
        logger.info("Persisting Phase 05 selected model, metrics, and visualizations...")
        model_paths, metadata = save_selected_model_artifacts(
            selection=selection,
            config=cfg,
            vectorizer=bundle.vectorizer,
            error_analysis=error_analysis,
            project_root=project_root,
            phase04_hashes=phase04_hashes_before,
            vectorizer_path=vectorizer_disk_path,
        )
        output_paths.update(model_paths)

        if cfg.artifacts.save_all_trained_models:
            models_dir = resolve_path(cfg.artifacts.models_dir, project_root)
            for res in all_results:
                p = models_dir / f"{res.run_id}.joblib"
                joblib.dump(res.estimator, p, compress=cfg.artifacts.joblib_compress)
                output_paths[f"model_{res.run_id}"] = p

        report_paths, summary = save_phase05_metrics_reports(
            all_results=all_results,
            comparison_df=comparison_df,
            tuning_summaries=tuning_summaries,
            selection=selection,
            error_analysis=error_analysis,
            data_validation=bundle.validation_summary,
            config=cfg,
            project_root=project_root,
            runtime_and_memory=runtime_and_memory,
        )
        output_paths.update(report_paths)

        figures_dir = resolve_path(cfg.reports.figures_dir, project_root)
        fig_paths = generate_phase05_figures(
            comparison_df=comparison_df,
            evaluated_records=record_dicts,
            figures_dir=figures_dir,
            macro_f1_filename=cfg.reports.macro_f1_chart_filename,
            training_time_filename=cfg.reports.training_time_chart_filename,
            confusion_matrices_filename=cfg.reports.confusion_matrices_chart_filename,
            tuning_comparison_filename=cfg.reports.tuning_comparison_chart_filename,
            class_names=cfg.data.class_names,
            expected_classes=cfg.data.expected_classes,
        )
        output_paths.update({f"figure_{k}": v for k, v in fig_paths.items()})

        # Verify Phase 04 artifacts were never mutated during Phase 05 execution
        if data_bundle is None and phase04_hashes_before:
            phase04_hashes_after, _ = _collect_phase04_hashes(data_cfg_path, project_root)
            if phase04_hashes_before != phase04_hashes_after:
                raise RuntimeError(
                    "CRITICAL: Phase 04 artifacts changed during Phase 05 execution!"
                )

    return Phase05PipelineResult(
        config=cfg,
        data_validation=bundle.validation_summary,
        baseline_result=baseline_result,
        default_results=default_results,
        tuning_summaries=tuning_summaries,
        all_evaluated_results=all_results,
        comparison_df=comparison_df,
        selection=selection,
        error_analysis=error_analysis,
        summary=summary,
        metadata=metadata,
        output_paths=output_paths,
    )
