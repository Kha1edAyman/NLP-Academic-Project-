"""Configuration management, Phase 04 data validation, and traditional ML training (Phase 05).

All training functions strictly fit on ``(X_train, y_train)`` and evaluate on
``(X_val, y_val)``. Test matrices are validated structurally at load time and
are intentionally excluded from all training, comparison, and tuning signatures.
"""

from __future__ import annotations

import inspect
import logging
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC

from src.data.loader import PROJECT_ROOT
from src.models.model_evaluation import (
    DEFAULT_CLASS_NAMES,
    SUPPORTED_SELECTION_METRICS,
    evaluate_model,
)
from src.preprocessing.text_processor import load_phase04_tfidf_data

logger = logging.getLogger(__name__)

DEFAULT_MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.yaml"

SUPPORTED_MODEL_CLASSES: dict[str, type] = {
    "dummy": DummyClassifier,
    "dummy_most_frequent": DummyClassifier,
    "multinomial_nb": MultinomialNB,
    "complement_nb": ComplementNB,
    "logistic_regression": LogisticRegression,
    "linear_svc": LinearSVC,
}

SUPPORTED_SEARCH_STRATEGIES: frozenset[str] = frozenset({"validation", "grid_cv"})
SUPPORTED_DUMMY_STRATEGIES: frozenset[str] = frozenset(
    {"most_frequent", "prior", "stratified", "uniform", "constant"}
)


def resolve_path(path_str: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve a relative path against ``project_root``."""
    p = Path(path_str)
    return p if p.is_absolute() else (Path(project_root) / p)


@dataclass(frozen=True)
class DataIntegrationConfig:
    """Configuration for loading and validating Phase 04 TF-IDF inputs."""

    data_config_path: str = "configs/data_config.yaml"
    expected_classes: tuple[int, ...] = (0, 1, 2)
    class_names: dict[int, str] = field(default_factory=lambda: dict(DEFAULT_CLASS_NAMES))

    def validate(self) -> None:
        if not isinstance(self.data_config_path, str) or not self.data_config_path.strip():
            raise ValueError("data.data_config_path must be a non-empty string.")
        if not self.expected_classes or len(set(self.expected_classes)) < 2:
            raise ValueError("data.expected_classes must contain at least 2 distinct integer classes.")
        for cls_id in self.expected_classes:
            if isinstance(cls_id, bool) or not isinstance(cls_id, int):
                raise ValueError(f"Expected integer class label, got {cls_id!r}.")
        missing_names = [c for c in self.expected_classes if c not in self.class_names]
        if missing_names:
            raise ValueError(f"data.class_names is missing names for class ID(s): {missing_names}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_config_path": self.data_config_path,
            "expected_classes": list(self.expected_classes),
            "class_names": {str(k): v for k, v in self.class_names.items()},
        }


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration controlling model training, search, and selection policy."""

    primary_metric: str = "f1_macro"
    tie_breaker_metrics: tuple[str, ...] = ("f1_weighted", "accuracy", "neg_train_time")
    search_strategy: str = "validation"
    cv_folds: int = 3
    n_jobs: int = 1
    max_search_candidates_per_model: int = 12
    refit_on_train_val: bool = False

    def validate(self) -> None:
        if self.primary_metric not in SUPPORTED_SELECTION_METRICS:
            raise ValueError(
                f"training.primary_metric must be one of {sorted(SUPPORTED_SELECTION_METRICS)}, "
                f"got {self.primary_metric!r}."
            )
        if self.search_strategy not in SUPPORTED_SEARCH_STRATEGIES:
            raise ValueError(
                f"training.search_strategy must be one of {sorted(SUPPORTED_SEARCH_STRATEGIES)}, "
                f"got {self.search_strategy!r}."
            )
        if isinstance(self.cv_folds, bool) or not isinstance(self.cv_folds, int) or self.cv_folds < 2:
            raise ValueError(f"training.cv_folds must be an integer >= 2, got {self.cv_folds!r}.")
        if isinstance(self.n_jobs, bool) or not isinstance(self.n_jobs, int) or self.n_jobs == 0:
            raise ValueError(f"training.n_jobs must be a non-zero integer, got {self.n_jobs!r}.")
        if (
            isinstance(self.max_search_candidates_per_model, bool)
            or not isinstance(self.max_search_candidates_per_model, int)
            or self.max_search_candidates_per_model < 1
        ):
            raise ValueError(
                f"training.max_search_candidates_per_model must be an integer >= 1, "
                f"got {self.max_search_candidates_per_model!r}."
            )
        if self.refit_on_train_val:
            raise ValueError(
                "training.refit_on_train_val=True is disallowed in Phase 05; "
                "models must be fitted strictly on training data so validation metrics remain unbiased."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_metric": self.primary_metric,
            "tie_breaker_metrics": list(self.tie_breaker_metrics),
            "search_strategy": self.search_strategy,
            "cv_folds": int(self.cv_folds),
            "n_jobs": int(self.n_jobs),
            "max_search_candidates_per_model": int(self.max_search_candidates_per_model),
            "refit_on_train_val": bool(self.refit_on_train_val),
        }


@dataclass(frozen=True)
class BaselineConfig:
    """Configuration for the DummyClassifier baseline."""

    enabled: bool = True
    model_key: str = "dummy_most_frequent"
    display_name: str = "Baseline (Dummy Most Frequent)"
    strategy: str = "most_frequent"

    def validate(self) -> None:
        if self.strategy not in SUPPORTED_DUMMY_STRATEGIES:
            raise ValueError(
                f"baseline.strategy must be one of {sorted(SUPPORTED_DUMMY_STRATEGIES)}, "
                f"got {self.strategy!r}."
            )
        if not self.model_key.strip() or not self.display_name.strip():
            raise ValueError("baseline.model_key and baseline.display_name must be non-empty strings.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "model_key": self.model_key,
            "display_name": self.display_name,
            "strategy": self.strategy,
        }


@dataclass(frozen=True)
class ModelSpecConfig:
    """Configuration for a single traditional ML model family."""

    model_key: str
    display_name: str
    enabled: bool = True
    default_params: dict[str, Any] = field(default_factory=dict)
    tune: bool = True
    param_grid: dict[str, list[Any]] = field(default_factory=dict)

    def validate(self) -> None:
        if self.model_key not in SUPPORTED_MODEL_CLASSES:
            raise ValueError(
                f"Unsupported model key {self.model_key!r}; supported keys: "
                f"{sorted(k for k in SUPPORTED_MODEL_CLASSES if not k.startswith('dummy'))}."
            )
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError(f"Model {self.model_key!r} display_name must be non-empty.")
        if not isinstance(self.default_params, dict):
            raise ValueError(f"Model {self.model_key!r} default_params must be a dict.")
        if not isinstance(self.param_grid, dict):
            raise ValueError(f"Model {self.model_key!r} param_grid must be a dict.")
        for pname, values in self.param_grid.items():
            if not isinstance(values, list) or len(values) == 0:
                raise ValueError(
                    f"Model {self.model_key!r} param_grid[{pname!r}] must be a non-empty list."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "display_name": self.display_name,
            "enabled": bool(self.enabled),
            "default_params": dict(self.default_params),
            "tune": bool(self.tune),
            "param_grid": {k: list(v) for k, v in self.param_grid.items()},
        }


@dataclass(frozen=True)
class ArtifactConfig:
    """Paths and serialization settings for Phase 05 model artifacts."""

    models_dir: str = "reports/models"
    best_model_filename: str = "best_traditional_ml_model.joblib"
    best_model_metadata_filename: str = "best_model_metadata.json"
    best_model_config_filename: str = "best_model_config.json"
    best_val_predictions_filename: str = "best_model_val_predictions.npy"
    save_all_trained_models: bool = False
    joblib_compress: int = 3

    def validate(self) -> None:
        for attr in (
            "models_dir",
            "best_model_filename",
            "best_model_metadata_filename",
            "best_model_config_filename",
            "best_val_predictions_filename",
        ):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"artifacts.{attr} must be a non-empty string.")
        if (
            isinstance(self.joblib_compress, bool)
            or not isinstance(self.joblib_compress, int)
            or not (0 <= self.joblib_compress <= 9)
        ):
            raise ValueError(f"artifacts.joblib_compress must be an int in [0, 9], got {self.joblib_compress!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "models_dir": self.models_dir,
            "best_model_filename": self.best_model_filename,
            "best_model_metadata_filename": self.best_model_metadata_filename,
            "best_model_config_filename": self.best_model_config_filename,
            "best_val_predictions_filename": self.best_val_predictions_filename,
            "save_all_trained_models": bool(self.save_all_trained_models),
            "joblib_compress": int(self.joblib_compress),
        }


@dataclass(frozen=True)
class ReportsConfig:
    """Output paths for Phase 05 metrics JSON/CSV files and figures."""

    metrics_dir: str = "reports/metrics"
    figures_dir: str = "reports/figures"
    comparison_csv_filename: str = "phase05_model_comparison.csv"
    summary_json_filename: str = "phase05_traditional_ml_summary.json"
    tuning_json_filename: str = "phase05_tuning_results.json"
    classification_reports_filename: str = "phase05_classification_reports.json"
    macro_f1_chart_filename: str = "05_macro_f1_comparison.png"
    training_time_chart_filename: str = "05_training_time_comparison.png"
    confusion_matrices_chart_filename: str = "05_validation_confusion_matrices.png"
    tuning_comparison_chart_filename: str = "05_hyperparameter_tuning_comparison.png"

    def validate(self) -> None:
        for attr in self.__dataclass_fields__:
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"reports.{attr} must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        return {attr: getattr(self, attr) for attr in self.__dataclass_fields__}


@dataclass(frozen=True)
class Phase05Config:
    """Centralized, validated configuration for Phase 05 Traditional ML."""

    random_seed: int = 42
    data: DataIntegrationConfig = field(default_factory=DataIntegrationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    models: dict[str, ModelSpecConfig] = field(default_factory=dict)
    artifacts: ArtifactConfig = field(default_factory=ArtifactConfig)
    reports: ReportsConfig = field(default_factory=ReportsConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError(f"phase05.random_seed must be a non-negative integer, got {self.random_seed!r}.")
        self.data.validate()
        self.training.validate()
        self.baseline.validate()
        self.artifacts.validate()
        self.reports.validate()
        if not self.models:
            raise ValueError("phase05.models must define at least one traditional ML model.")
        enabled_count = 0
        for key, spec in self.models.items():
            if spec.model_key != key:
                raise ValueError(f"Model config key mismatch: {key!r} != {spec.model_key!r}.")
            spec.validate()
            if spec.enabled:
                enabled_count += 1
        if enabled_count == 0:
            raise ValueError("At least one traditional ML model must be enabled in phase05.models.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "random_seed": int(self.random_seed),
            "data": self.data.to_dict(),
            "training": self.training.to_dict(),
            "baseline": self.baseline.to_dict(),
            "models": {k: v.to_dict() for k, v in self.models.items()},
            "artifacts": self.artifacts.to_dict(),
            "reports": self.reports.to_dict(),
        }


def load_model_config(config_path: str | Path = DEFAULT_MODEL_CONFIG_PATH) -> Phase05Config:
    """Load and validate ``configs/model_config.yaml``."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Phase 05 model configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict) or "phase05" not in raw or not isinstance(raw["phase05"], dict):
        raise ValueError(f"Missing or invalid 'phase05' root section in {path}.")

    sec = raw["phase05"]
    data_sec = sec.get("data", {}) or {}
    raw_class_names = data_sec.get("class_names", DEFAULT_CLASS_NAMES) or DEFAULT_CLASS_NAMES
    parsed_class_names = {int(k): str(v) for k, v in raw_class_names.items()}
    expected_classes = tuple(int(c) for c in data_sec.get("expected_classes", [0, 1, 2]))

    data_cfg = DataIntegrationConfig(
        data_config_path=str(data_sec.get("data_config_path", "configs/data_config.yaml")),
        expected_classes=expected_classes,
        class_names=parsed_class_names,
    )

    tr_sec = sec.get("training", {}) or {}
    training_cfg = TrainingConfig(
        primary_metric=str(tr_sec.get("primary_metric", "f1_macro")),
        tie_breaker_metrics=tuple(
            str(m) for m in tr_sec.get("tie_breaker_metrics", ["f1_weighted", "accuracy", "neg_train_time"])
        ),
        search_strategy=str(tr_sec.get("search_strategy", "validation")),
        cv_folds=int(tr_sec.get("cv_folds", 3)),
        n_jobs=int(tr_sec.get("n_jobs", 1)),
        max_search_candidates_per_model=int(tr_sec.get("max_search_candidates_per_model", 12)),
        refit_on_train_val=bool(tr_sec.get("refit_on_train_val", False)),
    )

    base_sec = sec.get("baseline", {}) or {}
    baseline_cfg = BaselineConfig(
        enabled=bool(base_sec.get("enabled", True)),
        model_key=str(base_sec.get("model_key", "dummy_most_frequent")),
        display_name=str(base_sec.get("display_name", "Baseline (Dummy Most Frequent)")),
        strategy=str(base_sec.get("strategy", "most_frequent")),
    )

    models_sec = sec.get("models", {}) or {}
    if not isinstance(models_sec, dict):
        raise ValueError(f"Invalid 'phase05.models' mapping in {path}.")
    models_cfg: dict[str, ModelSpecConfig] = {}
    for mkey, mval in models_sec.items():
        if not isinstance(mval, dict):
            raise ValueError(f"Invalid model spec for {mkey!r} in {path}.")
        models_cfg[str(mkey)] = ModelSpecConfig(
            model_key=str(mkey),
            display_name=str(mval.get("display_name", mkey)),
            enabled=bool(mval.get("enabled", True)),
            default_params=dict(mval.get("default_params", {}) or {}),
            tune=bool(mval.get("tune", True)),
            param_grid={
                str(pk): list(pv) if isinstance(pv, (list, tuple)) else pv
                for pk, pv in (mval.get("param_grid", {}) or {}).items()
            },
        )

    art_sec = sec.get("artifacts", {}) or {}
    artifacts_cfg = ArtifactConfig(
        models_dir=str(art_sec.get("models_dir", "reports/models")),
        best_model_filename=str(art_sec.get("best_model_filename", "best_traditional_ml_model.joblib")),
        best_model_metadata_filename=str(
            art_sec.get("best_model_metadata_filename", "best_model_metadata.json")
        ),
        best_model_config_filename=str(
            art_sec.get("best_model_config_filename", "best_model_config.json")
        ),
        best_val_predictions_filename=str(
            art_sec.get("best_val_predictions_filename", "best_model_val_predictions.npy")
        ),
        save_all_trained_models=bool(art_sec.get("save_all_trained_models", False)),
        joblib_compress=int(art_sec.get("joblib_compress", 3)),
    )

    rep_sec = sec.get("reports", {}) or {}
    reports_cfg = ReportsConfig(
        metrics_dir=str(rep_sec.get("metrics_dir", "reports/metrics")),
        figures_dir=str(rep_sec.get("figures_dir", "reports/figures")),
        comparison_csv_filename=str(rep_sec.get("comparison_csv_filename", "phase05_model_comparison.csv")),
        summary_json_filename=str(rep_sec.get("summary_json_filename", "phase05_traditional_ml_summary.json")),
        tuning_json_filename=str(rep_sec.get("tuning_json_filename", "phase05_tuning_results.json")),
        classification_reports_filename=str(
            rep_sec.get("classification_reports_filename", "phase05_classification_reports.json")
        ),
        macro_f1_chart_filename=str(rep_sec.get("macro_f1_chart_filename", "05_macro_f1_comparison.png")),
        training_time_chart_filename=str(
            rep_sec.get("training_time_chart_filename", "05_training_time_comparison.png")
        ),
        confusion_matrices_chart_filename=str(
            rep_sec.get("confusion_matrices_chart_filename", "05_validation_confusion_matrices.png")
        ),
        tuning_comparison_chart_filename=str(
            rep_sec.get("tuning_comparison_chart_filename", "05_hyperparameter_tuning_comparison.png")
        ),
    )

    return Phase05Config(
        random_seed=int(sec.get("random_seed", 42)),
        data=data_cfg,
        training=training_cfg,
        baseline=baseline_cfg,
        models=models_cfg,
        artifacts=artifacts_cfg,
        reports=reports_cfg,
    )


@dataclass
class Phase05DataBundle:
    """Validated sparse TF-IDF matrices, labels, fitted vectorizer, and diagnostics."""

    X_train: sp.csr_matrix
    X_val: sp.csr_matrix
    X_test: sp.csr_matrix
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    vectorizer: TfidfVectorizer
    validation_summary: dict[str, Any]


def _sparse_memory_mb(matrix: sp.csr_matrix) -> float:
    """Compute exact CSR matrix payload memory in megabytes."""
    total_bytes = int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
    return round(total_bytes / (1024.0 * 1024.0), 4)


def _csr_exact_equal(a: sp.csr_matrix, b: sp.csr_matrix) -> bool:
    """Check exact equality of two CSR matrices without converting to dense."""
    if a.shape != b.shape or a.nnz != b.nnz:
        return False
    return bool((a != b).nnz == 0)


def validate_phase05_data(
    X_train: Any,
    X_val: Any,
    X_test: Any,
    y_train: Any,
    y_val: Any,
    y_test: Any,
    vectorizer: Any,
    expected_classes: Sequence[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Validate Phase 04 sparse TF-IDF splits, labels, and fitted vectorizer."""
    errors: list[str] = []
    warnings_list: list[str] = []

    if not isinstance(vectorizer, TfidfVectorizer) or not hasattr(vectorizer, "vocabulary_") or not vectorizer.vocabulary_:
        errors.append("vectorizer must be a fitted scikit-learn TfidfVectorizer with a non-empty vocabulary_.")
        vocab_size = 0
    else:
        vocab_size = int(len(vectorizer.vocabulary_))

    allowed_classes = sorted({int(c) for c in expected_classes})
    allowed_set = set(allowed_classes)
    name_map = {c: (class_names[c] if class_names and c in class_names else DEFAULT_CLASS_NAMES.get(c, f"Class_{c}")) for c in allowed_classes}

    splits = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }

    split_diagnostics: dict[str, dict[str, Any]] = {}
    feature_dims: dict[str, int] = {}

    for split_name, (mat, y_raw) in splits.items():
        if not isinstance(mat, sp.csr_matrix):
            errors.append(
                f"X_{split_name} must be a scipy.sparse.csr_matrix (sparse representation must be preserved), "
                f"got {type(mat).__name__}."
            )
            continue

        if mat.ndim != 2:
            errors.append(f"X_{split_name} must be 2D, got {mat.ndim}D.")
            continue

        n_rows, n_cols = int(mat.shape[0]), int(mat.shape[1])
        if n_rows == 0 or n_cols == 0:
            errors.append(f"X_{split_name} must be non-empty, got shape {(n_rows, n_cols)}.")
            continue

        feature_dims[split_name] = n_cols
        if vocab_size > 0 and n_cols != vocab_size:
            errors.append(
                f"X_{split_name} feature count ({n_cols}) does not match vectorizer vocabulary size ({vocab_size})."
            )

        if mat.nnz == 0:
            errors.append(f"X_{split_name} has zero non-zero TF-IDF entries (empty feature matrix).")
        else:
            if not np.isfinite(mat.data).all():
                errors.append(f"X_{split_name} contains non-finite (NaN or Inf) feature values.")
            if float(mat.data.min()) < 0.0:
                errors.append(
                    f"X_{split_name} contains negative values (min={float(mat.data.min()):.6f}), "
                    "which is invalid for TF-IDF and Multinomial/Complement Naive Bayes."
                )

        # Label validation
        try:
            y_arr = np.asarray(y_raw)
        except Exception as exc:
            errors.append(f"y_{split_name} could not be converted to a NumPy array: {exc}")
            continue

        if y_arr.ndim != 1:
            errors.append(f"y_{split_name} must be a 1D array, got shape {y_arr.shape}.")
            continue
        if len(y_arr) != n_rows:
            errors.append(f"Row mismatch for {split_name}: X_{split_name} has {n_rows} rows, y_{split_name} has {len(y_arr)}.")
            continue
        if y_arr.dtype.kind in ("O", "U", "S"):
            errors.append(f"y_{split_name} must contain numeric integer labels, got dtype {y_arr.dtype}.")
            continue
        if not np.all(np.isfinite(y_arr)):
            errors.append(f"y_{split_name} contains missing (NaN) or non-finite values.")
            continue
        if y_arr.dtype.kind == "f" and not np.all(np.equal(np.mod(y_arr, 1), 0)):
            errors.append(f"y_{split_name} contains non-integer float labels.")
            continue

        y_int = y_arr.astype(np.int64, copy=False)
        observed = sorted(set(y_int.tolist()))
        unexpected = sorted(set(observed) - allowed_set)
        if unexpected:
            errors.append(
                f"y_{split_name} contains unexpected class label(s) {unexpected}; expected subset of {allowed_classes}."
            )
        missing_cls = sorted(allowed_set - set(observed))
        if missing_cls:
            if split_name == "train":
                errors.append(f"y_train is missing expected class label(s): {missing_cls}.")
            else:
                warnings_list.append(f"y_{split_name} is missing class label(s): {missing_cls}.")

        counts = {int(c): int((y_int == c).sum()) for c in allowed_classes}
        pcts = {int(c): round((counts[c] / n_rows) * 100.0, 4) for c in allowed_classes}
        non_zero_counts = [v for v in counts.values() if v > 0]
        imbalance_ratio = (
            round(max(non_zero_counts) / min(non_zero_counts), 4) if len(non_zero_counts) >= 2 else 1.0
        )

        total_cells = n_rows * n_cols
        density = mat.nnz / total_cells if total_cells else 0.0
        split_diagnostics[split_name] = {
            "shape": [n_rows, n_cols],
            "format": mat.format,
            "dtype": str(mat.dtype),
            "nnz": int(mat.nnz),
            "sparsity_pct": round((1.0 - density) * 100.0, 6),
            "memory_mb": _sparse_memory_mb(mat),
            "label_dtype": str(y_arr.dtype),
            "class_counts": {name_map[c]: counts[c] for c in allowed_classes},
            "class_percentages": {name_map[c]: pcts[c] for c in allowed_classes},
            "imbalance_ratio": imbalance_ratio,
        }

    # Consistent feature dimensions across all splits
    if len(set(feature_dims.values())) > 1:
        errors.append(f"Inconsistent feature dimensions across splits: {feature_dims}.")

    # Split separation checks (never alias or duplicate splits)
    if X_train is X_val or X_train is X_test or X_val is X_test:
        errors.append("Feature split matrices must be distinct objects (train/val/test aliasing detected).")
    if y_train is y_val or y_train is y_test or y_val is y_test:
        errors.append("Label split arrays must be distinct objects (train/val/test aliasing detected).")

    if (
        isinstance(X_train, sp.csr_matrix)
        and isinstance(X_val, sp.csr_matrix)
        and isinstance(X_test, sp.csr_matrix)
        and not errors
    ):
        for pair_name, (m1, y1, m2, y2) in (
            ("train vs val", (X_train, y_train, X_val, y_val)),
            ("train vs test", (X_train, y_train, X_test, y_test)),
            ("val vs test", (X_val, y_val, X_test, y_test)),
        ):
            if m1.shape == m2.shape and _csr_exact_equal(m1, m2) and np.array_equal(y1, y2):
                errors.append(f"Duplicate split detected: {pair_name} have identical feature matrices and labels.")

    if errors:
        raise ValueError("Phase 05 data validation failed:\n- " + "\n- ".join(errors))

    return {
        "is_valid": True,
        "status": "PASSED_WITH_WARNINGS" if warnings_list else "PASSED",
        "warnings": warnings_list,
        "vocabulary_size": vocab_size,
        "expected_classes": allowed_classes,
        "class_names": {str(k): v for k, v in name_map.items()},
        "splits": split_diagnostics,
        "total_sparse_memory_mb": round(sum(s["memory_mb"] for s in split_diagnostics.values()), 4),
    }


def load_and_validate_phase04_data(
    config: Phase05Config,
    project_root: Path = PROJECT_ROOT,
) -> Phase05DataBundle:
    """Load Phase 04 TF-IDF artifacts via ``load_phase04_tfidf_data()`` and validate them."""
    data_cfg_path = resolve_path(config.data.data_config_path, project_root)
    logger.info("Loading Phase 04 TF-IDF artifacts using config: %s", data_cfg_path)
    X_train, X_val, X_test, y_train, y_val, y_test, vectorizer = load_phase04_tfidf_data(
        config_path=data_cfg_path,
        project_root=project_root,
    )
    val_summary = validate_phase05_data(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        vectorizer=vectorizer,
        expected_classes=config.data.expected_classes,
        class_names=config.data.class_names,
    )
    return Phase05DataBundle(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=np.asarray(y_train, dtype=np.int64),
        y_val=np.asarray(y_val, dtype=np.int64),
        y_test=np.asarray(y_test, dtype=np.int64),
        vectorizer=vectorizer,
        validation_summary=val_summary,
    )


def build_estimator(
    model_key: str,
    params: Mapping[str, Any] | None = None,
    random_seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    """Instantiate a supported scikit-learn classifier with validated hyperparameters."""
    if model_key not in SUPPORTED_MODEL_CLASSES:
        raise ValueError(
            f"Unknown model_key {model_key!r}; supported keys are {sorted(SUPPORTED_MODEL_CLASSES)}."
        )
    estimator_cls = SUPPORTED_MODEL_CLASSES[model_key]
    sig = inspect.signature(estimator_cls.__init__)
    valid_param_names = {p for p in sig.parameters if p != "self"}

    merged: dict[str, Any] = dict(params or {})
    if "random_state" in valid_param_names and "random_state" not in merged:
        merged["random_state"] = int(random_seed)

    unknown_params = sorted(set(merged.keys()) - valid_param_names)
    if unknown_params:
        raise ValueError(
            f"Unsupported parameter(s) {unknown_params} for {estimator_cls.__name__} (model_key={model_key!r})."
        )

    estimator = estimator_cls(**merged)
    return estimator, merged


@dataclass
class TrainedModelResult:
    """Complete record for a single trained and validation-evaluated classifier."""

    run_id: str
    model_key: str
    display_name: str
    stage: str  # "baseline" | "default" | "tuned"
    estimator: Any
    params: dict[str, Any]
    val_metrics: dict[str, Any]
    y_val_pred: np.ndarray
    train_time_sec: float
    predict_time_sec: float
    converged: bool = True
    warnings: list[str] = field(default_factory=list)
    n_iter: Any = None
    fitted_on: str = "train_only"
    cv_mean_score: float | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize model result to a JSON-safe dictionary (without estimator object)."""
        return {
            "run_id": self.run_id,
            "model_key": self.model_key,
            "display_name": self.display_name,
            "stage": self.stage,
            "estimator_class": type(self.estimator).__name__,
            "params": self.params,
            "val_metrics": {
                k: v
                for k, v in self.val_metrics.items()
                if k not in ("classification_report_text",)
            },
            "train_time_sec": round(float(self.train_time_sec), 6),
            "predict_time_sec": round(float(self.predict_time_sec), 6),
            "converged": bool(self.converged),
            "warnings": list(self.warnings),
            "n_iter": self.n_iter,
            "fitted_on": self.fitted_on,
            "cv_mean_score": round(float(self.cv_mean_score), 6) if self.cv_mean_score is not None else None,
        }


def _extract_n_iter(estimator: Any) -> Any:
    """Extract JSON-serializable iteration count(s) from a fitted estimator if available."""
    n_iter = getattr(estimator, "n_iter_", None)
    if n_iter is None:
        return None
    if isinstance(n_iter, np.ndarray):
        return [int(x) for x in n_iter.ravel().tolist()]
    if isinstance(n_iter, (list, tuple)):
        return [int(x) for x in n_iter]
    try:
        return int(n_iter)
    except (TypeError, ValueError):
        return str(n_iter)


def train_and_evaluate_model(
    model_key: str,
    display_name: str,
    params: Mapping[str, Any],
    X_train: sp.csr_matrix,
    y_train: np.ndarray,
    X_val: sp.csr_matrix,
    y_val: np.ndarray,
    stage: str = "default",
    run_id: str | None = None,
    random_seed: int = 42,
    expected_classes: Sequence[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
) -> TrainedModelResult:
    """Fit one classifier strictly on ``X_train, y_train`` and evaluate on ``X_val, y_val``."""
    if not sp.issparse(X_train) or not sp.issparse(X_val):
        raise TypeError("train_and_evaluate_model requires sparse CSR matrices for X_train and X_val.")

    resolved_run_id = run_id or f"{model_key}__{stage}"
    estimator, resolved_params = build_estimator(model_key, params=params, random_seed=random_seed)

    caught_messages: list[str] = []
    converged = True

    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(X_train, y_train)
            for w in caught:
                msg = f"{w.category.__name__}: {w.message}"
                caught_messages.append(msg)
                if issubclass(w.category, ConvergenceWarning):
                    converged = False
                    logger.warning("[%s] Convergence warning during fit: %s", resolved_run_id, w.message)
                else:
                    logger.warning("[%s] Warning during fit: %s", resolved_run_id, msg)
    except Exception as exc:
        logger.exception("Training failed for %s (%s) with params=%s", resolved_run_id, model_key, resolved_params)
        raise RuntimeError(
            f"Training failed for model '{resolved_run_id}' ({model_key}) with params={resolved_params}: {exc}"
        ) from exc
    train_time_sec = float(time.perf_counter() - t0)

    val_metrics, y_val_pred, predict_time_sec = evaluate_model(
        model=estimator,
        X_eval=X_val,
        y_eval=y_val,
        expected_classes=expected_classes,
        class_names=class_names,
    )

    logger.info(
        "[%s] val f1_macro=%.4f | f1_weighted=%.4f | acc=%.4f | train=%.3fs | pred=%.4fs | converged=%s",
        resolved_run_id,
        val_metrics["f1_macro"],
        val_metrics["f1_weighted"],
        val_metrics["accuracy"],
        train_time_sec,
        predict_time_sec,
        converged,
    )

    return TrainedModelResult(
        run_id=resolved_run_id,
        model_key=model_key,
        display_name=display_name,
        stage=stage,
        estimator=estimator,
        params=resolved_params,
        val_metrics=val_metrics,
        y_val_pred=y_val_pred,
        train_time_sec=train_time_sec,
        predict_time_sec=predict_time_sec,
        converged=converged,
        warnings=caught_messages,
        n_iter=_extract_n_iter(estimator),
        fitted_on="train_only",
    )


def train_baseline_model(
    X_train: sp.csr_matrix,
    y_train: np.ndarray,
    X_val: sp.csr_matrix,
    y_val: np.ndarray,
    config: Phase05Config,
) -> TrainedModelResult:
    """Train and evaluate the DummyClassifier reference baseline."""
    return train_and_evaluate_model(
        model_key=config.baseline.model_key,
        display_name=config.baseline.display_name,
        params={"strategy": config.baseline.strategy},
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        stage="baseline",
        run_id=f"{config.baseline.model_key}__baseline",
        random_seed=config.random_seed,
        expected_classes=config.data.expected_classes,
        class_names=config.data.class_names,
    )


def train_default_models(
    X_train: sp.csr_matrix,
    y_train: np.ndarray,
    X_val: sp.csr_matrix,
    y_val: np.ndarray,
    config: Phase05Config,
) -> dict[str, TrainedModelResult]:
    """Train and evaluate all enabled traditional ML models with default configurations."""
    results: dict[str, TrainedModelResult] = {}
    for model_key, spec in config.models.items():
        if not spec.enabled:
            logger.info("Skipping disabled model family: %s", model_key)
            continue
        results[model_key] = train_and_evaluate_model(
            model_key=model_key,
            display_name=spec.display_name,
            params=spec.default_params,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            stage="default",
            run_id=f"{model_key}__default",
            random_seed=config.random_seed,
            expected_classes=config.data.expected_classes,
            class_names=config.data.class_names,
        )
    return results
