"""Controlled hyperparameter tuning and validation-based model selection (Phase 05).

All candidate fitting uses ``(X_train, y_train)`` exclusively, and all model
selection uses ``(X_val, y_val)`` (primary metric: ``f1_macro``). Test data is
structurally absent from every function signature in this module.
"""

from __future__ import annotations

import gc
import json
import logging
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold

from src.models.model_evaluation import SUPPORTED_SELECTION_METRICS, evaluate_model
from src.models.model_training import (
    ModelSpecConfig,
    Phase05Config,
    TrainedModelResult,
    _extract_n_iter,
    build_estimator,
    train_and_evaluate_model,
)

logger = logging.getLogger(__name__)


@dataclass
class TuningCandidateRecord:
    """Logged record for one hyperparameter candidate evaluated during tuning."""

    candidate_index: int
    model_key: str
    params: dict[str, Any]
    val_f1_macro: float
    val_f1_weighted: float
    val_accuracy: float
    val_precision_macro: float
    val_recall_macro: float
    train_time_sec: float
    predict_time_sec: float
    converged: bool
    warnings: list[str] = field(default_factory=list)
    cv_mean_score: float | None = None
    cv_std_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_index": int(self.candidate_index),
            "model_key": self.model_key,
            "params": dict(self.params),
            "val_f1_macro": round(float(self.val_f1_macro), 6),
            "val_f1_weighted": round(float(self.val_f1_weighted), 6),
            "val_accuracy": round(float(self.val_accuracy), 6),
            "val_precision_macro": round(float(self.val_precision_macro), 6),
            "val_recall_macro": round(float(self.val_recall_macro), 6),
            "train_time_sec": round(float(self.train_time_sec), 6),
            "predict_time_sec": round(float(self.predict_time_sec), 6),
            "converged": bool(self.converged),
            "warnings": list(self.warnings),
            "cv_mean_score": round(float(self.cv_mean_score), 6) if self.cv_mean_score is not None else None,
            "cv_std_score": round(float(self.cv_std_score), 6) if self.cv_std_score is not None else None,
        }


@dataclass
class ModelTuningSummary:
    """Complete tuning report and best tuned estimator for one model family."""

    model_key: str
    display_name: str
    search_strategy: str
    primary_metric: str
    total_candidates: int
    total_search_time_sec: float
    best_result: TrainedModelResult
    candidates: list[TuningCandidateRecord]
    default_primary_score: float | None = None
    best_primary_score: float = 0.0
    delta_vs_default: float | None = None
    improved_over_default: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "display_name": self.display_name,
            "search_strategy": self.search_strategy,
            "primary_metric": self.primary_metric,
            "total_candidates": int(self.total_candidates),
            "total_search_time_sec": round(float(self.total_search_time_sec), 6),
            "best_params": dict(self.best_result.params),
            "default_primary_score": (
                round(float(self.default_primary_score), 6) if self.default_primary_score is not None else None
            ),
            "best_primary_score": round(float(self.best_primary_score), 6),
            "delta_vs_default": (
                round(float(self.delta_vs_default), 6) if self.delta_vs_default is not None else None
            ),
            "improved_over_default": self.improved_over_default,
            "best_val_metrics": {
                k: v
                for k, v in self.best_result.val_metrics.items()
                if k not in ("classification_report_text",)
            },
            "candidates": [c.to_dict() for c in self.candidates],
        }


@dataclass
class ModelSelectionResult:
    """Final validation-based model selection decision and audit trail."""

    selected_result: TrainedModelResult
    primary_metric: str
    selection_criteria: list[str]
    ties_detected: bool
    tied_run_ids: list[str]
    baseline_primary_score: float | None
    gain_over_baseline: float | None
    beats_baseline: bool | None
    selection_reason: str
    ranked_run_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_run_id": self.selected_result.run_id,
            "selected_model_key": self.selected_result.model_key,
            "selected_model_name": self.selected_result.display_name,
            "selected_stage": self.selected_result.stage,
            "selected_estimator_class": type(self.selected_result.estimator).__name__,
            "selected_params": dict(self.selected_result.params),
            "primary_metric": self.primary_metric,
            "selected_primary_score": float(self.selected_result.val_metrics[self.primary_metric]),
            "selection_criteria": list(self.selection_criteria),
            "ties_detected": bool(self.ties_detected),
            "tied_run_ids": list(self.tied_run_ids),
            "baseline_primary_score": (
                round(float(self.baseline_primary_score), 6) if self.baseline_primary_score is not None else None
            ),
            "gain_over_baseline": (
                round(float(self.gain_over_baseline), 6) if self.gain_over_baseline is not None else None
            ),
            "beats_baseline": self.beats_baseline,
            "selection_reason": self.selection_reason,
            "ranked_run_ids": list(self.ranked_run_ids),
            "selected_on_split": "validation",
            "test_set_used_for_selection": False,
        }


def _canonical_params_key(params: Mapping[str, Any]) -> str:
    """Return a deterministic canonical JSON string for hyperparameter tie-breaking."""
    return json.dumps(
        {str(k): params[k] for k in sorted(params.keys(), key=str)},
        sort_keys=True,
        default=str,
    )


def _selection_sort_key(
    result: TrainedModelResult,
    primary_metric: str = "f1_macro",
) -> tuple[float, float, float, str, str, str]:
    """Deterministic ascending sort key (lower tuple ranks higher; excludes wall-clock time).

    Tie-breaking order:
    1. Highest validation ``primary_metric`` (default: ``f1_macro``).
    2. Highest validation ``f1_weighted``.
    3. Highest validation ``accuracy``.
    4. Lexicographical ``model_key``.
    5. Lexicographical canonical hyperparameter JSON serialization.
    6. Lexicographical ``run_id``.
    """
    m = result.val_metrics
    return (
        -float(m[primary_metric]),
        -float(m["f1_weighted"]),
        -float(m["accuracy"]),
        str(result.model_key),
        _canonical_params_key(result.params),
        str(result.run_id),
    )


def _is_better_result(
    challenger: TrainedModelResult,
    incumbent: TrainedModelResult | None,
    primary_metric: str,
) -> bool:
    """Return True if ``challenger`` strictly outranks ``incumbent`` under deterministic criteria."""
    if incumbent is None:
        return True
    return _selection_sort_key(challenger, primary_metric) < _selection_sort_key(incumbent, primary_metric)


def tune_model(
    spec: ModelSpecConfig,
    X_train: sp.csr_matrix,
    y_train: np.ndarray,
    X_val: sp.csr_matrix,
    y_val: np.ndarray,
    config: Phase05Config,
    default_result: TrainedModelResult | None = None,
) -> ModelTuningSummary:
    """Tune one traditional ML model family using the configured search strategy.

    - ``search_strategy == "validation"``: fits every parameter-grid candidate on
      ``(X_train, y_train)`` and evaluates on ``(X_val, y_val)``, retaining only
      the best estimator in memory to minimize peak RAM usage.
    - ``search_strategy == "grid_cv"``: executes ``StratifiedKFold`` GridSearchCV
      strictly inside ``(X_train, y_train)`` and evaluates the CV-selected model
      on ``(X_val, y_val)`` (validation/test never enter CV).
    """
    primary_metric = config.training.primary_metric
    strategy = config.training.search_strategy
    grid_list = list(ParameterGrid(spec.param_grid))
    if not grid_list:
        raise ValueError(f"Model {spec.model_key!r} has an empty parameter grid.")
    if len(grid_list) > config.training.max_search_candidates_per_model:
        raise ValueError(
            f"Model {spec.model_key!r} parameter grid has {len(grid_list)} candidates, "
            f"exceeding training.max_search_candidates_per_model={config.training.max_search_candidates_per_model}."
        )

    search_t0 = time.perf_counter()
    candidate_records: list[TuningCandidateRecord] = []
    best_result: TrainedModelResult | None = None

    if strategy == "validation":
        logger.info(
            "Tuning %s via validation search (%d candidates, primary_metric=%s)...",
            spec.model_key,
            len(grid_list),
            primary_metric,
        )
        for idx, cand_override in enumerate(grid_list, start=1):
            merged_params = dict(spec.default_params)
            merged_params.update(cand_override)

            # Reuse already-fitted default result if candidate matches default params exactly
            if (
                default_result is not None
                and all(default_result.params.get(k) == v for k, v in merged_params.items())
            ):
                cand_res = TrainedModelResult(
                    run_id=f"{spec.model_key}__cand_{idx}",
                    model_key=spec.model_key,
                    display_name=spec.display_name,
                    stage="tuned",
                    estimator=default_result.estimator,
                    params=dict(default_result.params),
                    val_metrics=dict(default_result.val_metrics),
                    y_val_pred=default_result.y_val_pred.copy(),
                    train_time_sec=default_result.train_time_sec,
                    predict_time_sec=default_result.predict_time_sec,
                    converged=default_result.converged,
                    warnings=list(default_result.warnings),
                    n_iter=default_result.n_iter,
                    fitted_on="train_only",
                )
            else:
                cand_res = train_and_evaluate_model(
                    model_key=spec.model_key,
                    display_name=spec.display_name,
                    params=merged_params,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    stage="tuned",
                    run_id=f"{spec.model_key}__cand_{idx}",
                    random_seed=config.random_seed,
                    expected_classes=config.data.expected_classes,
                    class_names=config.data.class_names,
                )

            m = cand_res.val_metrics
            candidate_records.append(
                TuningCandidateRecord(
                    candidate_index=idx,
                    model_key=spec.model_key,
                    params=dict(cand_res.params),
                    val_f1_macro=float(m["f1_macro"]),
                    val_f1_weighted=float(m["f1_weighted"]),
                    val_accuracy=float(m["accuracy"]),
                    val_precision_macro=float(m["precision_macro"]),
                    val_recall_macro=float(m["recall_macro"]),
                    train_time_sec=cand_res.train_time_sec,
                    predict_time_sec=cand_res.predict_time_sec,
                    converged=cand_res.converged,
                    warnings=list(cand_res.warnings),
                )
            )

            if _is_better_result(cand_res, best_result, primary_metric):
                best_result = cand_res
            else:
                # Release non-winning estimator immediately to keep peak RAM low
                del cand_res
                gc.collect()

        assert best_result is not None
        best_result = TrainedModelResult(
            run_id=f"{spec.model_key}__tuned",
            model_key=spec.model_key,
            display_name=spec.display_name,
            stage="tuned",
            estimator=best_result.estimator,
            params=dict(best_result.params),
            val_metrics=dict(best_result.val_metrics),
            y_val_pred=best_result.y_val_pred,
            train_time_sec=best_result.train_time_sec,
            predict_time_sec=best_result.predict_time_sec,
            converged=best_result.converged,
            warnings=list(best_result.warnings),
            n_iter=best_result.n_iter,
            fitted_on="train_only",
        )

    elif strategy == "grid_cv":
        logger.info(
            "Tuning %s via %d-fold train-only GridSearchCV (%d candidates, scoring=%s)...",
            spec.model_key,
            config.training.cv_folds,
            len(grid_list),
            primary_metric,
        )
        base_est, base_params = build_estimator(
            spec.model_key,
            params=spec.default_params,
            random_seed=config.random_seed,
        )
        cv_splitter = StratifiedKFold(
            n_splits=config.training.cv_folds,
            shuffle=True,
            random_state=config.random_seed,
        )
        caught_messages: list[str] = []
        converged = True

        gs = GridSearchCV(
            estimator=base_est,
            param_grid=spec.param_grid,
            scoring=primary_metric,
            cv=cv_splitter,
            n_jobs=config.training.n_jobs,
            refit=True,
            return_train_score=False,
            error_score="raise",
        )
        fit_t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gs.fit(X_train, y_train)
            for w in caught:
                msg = f"{w.category.__name__}: {w.message}"
                caught_messages.append(msg)
                if issubclass(w.category, ConvergenceWarning):
                    converged = False
                    logger.warning("[%s__grid_cv] Convergence warning: %s", spec.model_key, w.message)
        cv_fit_time = float(time.perf_counter() - fit_t0)

        best_est = gs.best_estimator_
        val_metrics, y_val_pred, predict_time_sec = evaluate_model(
            model=best_est,
            X_eval=X_val,
            y_eval=y_val,
            expected_classes=config.data.expected_classes,
            class_names=config.data.class_names,
        )

        best_params = dict(base_params)
        best_params.update(gs.best_params_)
        best_result = TrainedModelResult(
            run_id=f"{spec.model_key}__tuned",
            model_key=spec.model_key,
            display_name=spec.display_name,
            stage="tuned",
            estimator=best_est,
            params=best_params,
            val_metrics=val_metrics,
            y_val_pred=y_val_pred,
            train_time_sec=float(gs.refit_time_) if hasattr(gs, "refit_time_") else cv_fit_time,
            predict_time_sec=predict_time_sec,
            converged=converged,
            warnings=caught_messages,
            n_iter=_extract_n_iter(best_est),
            fitted_on="train_only",
            cv_mean_score=float(gs.best_score_),
        )

        cv_res = gs.cv_results_
        for idx, cand_params in enumerate(cv_res["params"], start=1):
            full_p = dict(base_params)
            full_p.update(cand_params)
            is_best = idx - 1 == int(gs.best_index_)
            candidate_records.append(
                TuningCandidateRecord(
                    candidate_index=idx,
                    model_key=spec.model_key,
                    params=full_p,
                    val_f1_macro=float(val_metrics["f1_macro"]) if is_best else float(cv_res["mean_test_score"][idx - 1]),
                    val_f1_weighted=float(val_metrics["f1_weighted"]) if is_best else 0.0,
                    val_accuracy=float(val_metrics["accuracy"]) if is_best else 0.0,
                    val_precision_macro=float(val_metrics["precision_macro"]) if is_best else 0.0,
                    val_recall_macro=float(val_metrics["recall_macro"]) if is_best else 0.0,
                    train_time_sec=float(cv_res["mean_fit_time"][idx - 1]),
                    predict_time_sec=float(cv_res["mean_score_time"][idx - 1]),
                    converged=converged,
                    warnings=[],
                    cv_mean_score=float(cv_res["mean_test_score"][idx - 1]),
                    cv_std_score=float(cv_res["std_test_score"][idx - 1]),
                )
            )
    else:
        raise ValueError(f"Unsupported search_strategy: {strategy!r}.")

    total_search_time = float(time.perf_counter() - search_t0)
    best_score = float(best_result.val_metrics[primary_metric])
    default_score = (
        float(default_result.val_metrics[primary_metric]) if default_result is not None else None
    )
    delta = (best_score - default_score) if default_score is not None else None
    improved = (delta > 0.0) if delta is not None else None

    logger.info(
        "Completed tuning for %s in %.2fs | best %s=%.4f (delta vs default=%s) | params=%s",
        spec.model_key,
        total_search_time,
        primary_metric,
        best_score,
        f"{delta:+.4f}" if delta is not None else "n/a",
        best_result.params,
    )

    return ModelTuningSummary(
        model_key=spec.model_key,
        display_name=spec.display_name,
        search_strategy=strategy,
        primary_metric=primary_metric,
        total_candidates=len(candidate_records),
        total_search_time_sec=total_search_time,
        best_result=best_result,
        candidates=candidate_records,
        default_primary_score=default_score,
        best_primary_score=best_score,
        delta_vs_default=delta,
        improved_over_default=improved,
    )


def tune_all_models(
    X_train: sp.csr_matrix,
    y_train: np.ndarray,
    X_val: sp.csr_matrix,
    y_val: np.ndarray,
    config: Phase05Config,
    default_results: Mapping[str, TrainedModelResult] | None = None,
) -> dict[str, ModelTuningSummary]:
    """Run controlled hyperparameter tuning for all enabled, tunable models."""
    summaries: dict[str, ModelTuningSummary] = {}
    for model_key, spec in config.models.items():
        if not spec.enabled or not spec.tune or not spec.param_grid:
            continue
        summaries[model_key] = tune_model(
            spec=spec,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            config=config,
            default_result=default_results.get(model_key) if default_results else None,
        )
    return summaries


def select_best_model(
    candidates: Sequence[TrainedModelResult],
    primary_metric: str = "f1_macro",
    baseline_result: TrainedModelResult | None = None,
    exclude_baseline: bool = True,
    tie_tolerance: float = 1e-6,
) -> ModelSelectionResult:
    """Select the single best model strictly by validation ``primary_metric``.

    Tie-breaking order (strictly deterministic; wall-clock train_time_sec is reporting-only):
    1. Highest validation ``primary_metric`` (default: ``f1_macro``).
    2. Highest validation ``f1_weighted``.
    3. Highest validation ``accuracy``.
    4. Lexicographical ``model_key``.
    5. Lexicographical canonical hyperparameter serialization.
    6. Lexicographical ``run_id``.
    """
    if primary_metric not in SUPPORTED_SELECTION_METRICS:
        raise ValueError(
            f"Unsupported primary_metric {primary_metric!r}; expected one of {sorted(SUPPORTED_SELECTION_METRICS)}."
        )
    if not candidates:
        raise ValueError("Cannot select best model from an empty candidate list.")

    pool = [c for c in candidates if not (exclude_baseline and c.stage == "baseline")]
    if not pool:
        pool = list(candidates)

    # Sort deterministically: metrics descending, then stable model_key / canonical params / run_id ascending
    ranked = sorted(
        pool,
        key=lambda r: _selection_sort_key(r, primary_metric=primary_metric),
    )

    winner = ranked[0]
    best_primary = float(winner.val_metrics[primary_metric])

    tied = [
        r.run_id
        for r in ranked
        if abs(float(r.val_metrics[primary_metric]) - best_primary) <= tie_tolerance
    ]
    ties_detected = len(tied) > 1

    baseline_score: float | None = None
    gain_over_baseline: float | None = None
    beats_baseline: bool | None = None
    if baseline_result is not None:
        baseline_score = float(baseline_result.val_metrics[primary_metric])
        gain_over_baseline = best_primary - baseline_score
        beats_baseline = best_primary > baseline_score

    criteria = [
        f"Maximize validation {primary_metric} (primary)",
        "Tie-breaker 1: Maximize validation f1_weighted",
        "Tie-breaker 2: Maximize validation accuracy",
        "Tie-breaker 3: Deterministic model_key ordering",
        "Tie-breaker 4: Canonical hyperparameter ordering",
        "Tie-breaker 5: Deterministic run_id ordering",
    ]

    reason_parts = [
        f"Selected '{winner.display_name}' ({winner.run_id}) with validation "
        f"{primary_metric}={best_primary:.4f}, f1_weighted={winner.val_metrics['f1_weighted']:.4f}, "
        f"accuracy={winner.val_metrics['accuracy']:.4f}, train_time={winner.train_time_sec:.3f}s."
    ]
    if ties_detected:
        reason_parts.append(
            f"Exact/near-tie detected on {primary_metric} (within {tie_tolerance}) among {tied}; "
            "resolved deterministically via tie-breaker rules."
        )
    if baseline_score is not None and gain_over_baseline is not None:
        reason_parts.append(
            f"Outperforms DummyClassifier baseline ({primary_metric}={baseline_score:.4f}) "
            f"by {gain_over_baseline:+.4f} on the validation split."
        )

    return ModelSelectionResult(
        selected_result=winner,
        primary_metric=primary_metric,
        selection_criteria=criteria,
        ties_detected=ties_detected,
        tied_run_ids=tied,
        baseline_primary_score=baseline_score,
        gain_over_baseline=gain_over_baseline,
        beats_baseline=beats_baseline,
        selection_reason=" ".join(reason_parts),
        ranked_run_ids=[r.run_id for r in ranked],
    )
