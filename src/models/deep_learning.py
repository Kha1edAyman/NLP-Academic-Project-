"""End-to-end Phase 06 Deep Learning training, evaluation, comparison, persistence, and inference.

Uses PyTorch to train and compare multiple neural text classification architectures
on Phase 04 cleaned splits with strict anti-leakage controls:
- Sequence vocabulary is fitted exclusively on training texts.
- Early stopping, checkpointing, and model selection use validation ``f1_macro`` only.
- Tie-breaking is strictly deterministic (never uses wall-clock training duration).
- Test split is evaluated at most once, strictly on the single selected final model.
- Phase 05 comparison loads real persisted Phase 05 artifacts and explicitly reports
  missing/incompatible artifacts rather than fabricating metrics.
"""

from __future__ import annotations

import copy
import json
import logging
import platform
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.loader import PROJECT_ROOT, compute_file_sha256
from src.models.dl_architectures import (
    SUPPORTED_DL_ARCHITECTURES,
    build_dl_model,
    count_trainable_parameters,
)
from src.models.dl_data import (
    DEFAULT_DL_TOKEN_PATTERN,
    Phase06DataBundle,
    SequenceVocabulary,
    clean_and_encode_texts,
    create_dataloaders,
    estimate_dl_memory_mb,
    load_phase04_cleaned_splits,
    prepare_dl_data_bundle_from_dataframes,
)
from src.models.model_evaluation import (
    DEFAULT_CLASS_NAMES,
    SUPPORTED_SELECTION_METRICS,
    evaluate_predictions,
    summarize_error_patterns,
)
from src.models.model_training import resolve_path
from src.models.traditional_ml import _current_process_rss_mb, load_phase05_artifacts
from src.preprocessing.cleaning import TextCleaningConfig
from src.preprocessing.text_processor import load_phase04_config

logger = logging.getLogger(__name__)

DEFAULT_DL_CONFIG_PATH = PROJECT_ROOT / "configs" / "deep_learning_config.yaml"


def set_deterministic_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducible training."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def select_device(requested: str = "auto") -> torch.device:
    """Resolve PyTorch execution device safely (auto -> cuda -> mps -> cpu)."""
    req = str(requested).strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS device requested but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device {requested!r}; expected 'auto', 'cpu', 'cuda', or 'mps'.")


@dataclass(frozen=True)
class DLModelSpec:
    model_key: str
    display_name: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.model_key not in SUPPORTED_DL_ARCHITECTURES:
            raise ValueError(
                f"Unsupported DL model_key {self.model_key!r}; expected one of {sorted(SUPPORTED_DL_ARCHITECTURES)}."
            )


@dataclass(frozen=True)
class Phase06Config:
    """Centralized, validated configuration for Phase 06 Deep Learning."""

    random_seed: int = 42
    framework: str = "pytorch"
    device: str = "auto"
    data_config_path: str = "configs/data_config.yaml"
    model_config_path: str = "configs/model_config.yaml"
    text_column: str = "cleaned_text"
    raw_text_column: str = "Text"
    id_column: str = "Id"
    group_column: str = "text_group_id"
    label_column: str = "label"
    expected_classes: tuple[int, ...] = (0, 1, 2)
    class_names: dict[int, str] = field(default_factory=lambda: dict(DEFAULT_CLASS_NAMES))
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None
    # Vocabulary
    max_vocab_size: int = 30000
    min_freq: int = 2
    max_seq_len: int = 160
    pad_token: str = "<PAD>"
    unk_token: str = "<UNK>"
    lowercase: bool = True
    token_pattern: str = DEFAULT_DL_TOKEN_PATTERN
    # Training
    primary_metric: str = "f1_macro"
    batch_size: int = 128
    eval_batch_size: int = 256
    epochs: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    use_class_weights: bool = True
    early_stopping_patience: int = 2
    early_stopping_min_delta: float = 5e-4
    num_workers: int = 0
    evaluate_selected_on_test: bool = True
    # Models
    models: dict[str, DLModelSpec] = field(default_factory=dict)
    # Artifacts & Reports
    models_dir: str = "reports/models/phase06"
    best_model_filename: str = "best_dl_model.pt"
    vocabulary_filename: str = "dl_vocabulary.json"
    best_model_metadata_filename: str = "best_dl_metadata.json"
    best_model_config_filename: str = "best_dl_config.json"
    best_val_predictions_filename: str = "best_dl_val_predictions.npy"
    best_test_predictions_filename: str = "best_dl_test_predictions.npy"
    metrics_dir: str = "reports/metrics"
    figures_dir: str = "reports/figures"
    comparison_csv_filename: str = "phase06_model_comparison.csv"
    summary_json_filename: str = "phase06_deep_learning_summary.json"
    phase05_comparison_json_filename: str = "phase06_vs_phase05_comparison.json"
    loss_curves_chart_filename: str = "06_training_validation_loss.png"
    metric_curves_chart_filename: str = "06_training_validation_metrics.png"
    model_comparison_chart_filename: str = "06_model_performance_comparison.png"
    confusion_matrix_chart_filename: str = "06_best_model_confusion_matrix.png"
    training_time_chart_filename: str = "06_training_time_comparison.png"

    def validate(self) -> None:
        if self.framework.lower() != "pytorch":
            raise ValueError(f"Only framework='pytorch' is supported, got {self.framework!r}.")
        if self.primary_metric not in SUPPORTED_SELECTION_METRICS:
            raise ValueError(
                f"Unsupported primary_metric {self.primary_metric!r}; expected one of {sorted(SUPPORTED_SELECTION_METRICS)}."
            )
        if self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch_size and eval_batch_size must be >= 1.")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0.")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be >= 1.")
        if not any(spec.enabled for spec in self.models.values()):
            raise ValueError("At least one DL model must be enabled in Phase06Config.models.")
        for spec in self.models.values():
            spec.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "random_seed": int(self.random_seed),
            "framework": self.framework,
            "device": self.device,
            "data": {
                "data_config_path": self.data_config_path,
                "model_config_path": self.model_config_path,
                "text_column": self.text_column,
                "id_column": self.id_column,
                "group_column": self.group_column,
                "label_column": self.label_column,
                "expected_classes": list(self.expected_classes),
                "class_names": {str(k): v for k, v in self.class_names.items()},
                "max_train_samples": self.max_train_samples,
                "max_val_samples": self.max_val_samples,
                "max_test_samples": self.max_test_samples,
            },
            "vocabulary": {
                "max_vocab_size": int(self.max_vocab_size),
                "min_freq": int(self.min_freq),
                "max_seq_len": int(self.max_seq_len),
                "pad_token": self.pad_token,
                "unk_token": self.unk_token,
                "lowercase": bool(self.lowercase),
                "token_pattern": self.token_pattern,
            },
            "training": {
                "primary_metric": self.primary_metric,
                "batch_size": int(self.batch_size),
                "eval_batch_size": int(self.eval_batch_size),
                "epochs": int(self.epochs),
                "learning_rate": float(self.learning_rate),
                "weight_decay": float(self.weight_decay),
                "grad_clip_norm": float(self.grad_clip_norm),
                "use_class_weights": bool(self.use_class_weights),
                "early_stopping_patience": int(self.early_stopping_patience),
                "early_stopping_min_delta": float(self.early_stopping_min_delta),
                "num_workers": int(self.num_workers),
                "evaluate_selected_on_test": bool(self.evaluate_selected_on_test),
            },
            "models": {
                k: {
                    "display_name": v.display_name,
                    "enabled": bool(v.enabled),
                    "params": dict(v.params),
                }
                for k, v in self.models.items()
            },
        }


def load_dl_config(config_path: str | Path = DEFAULT_DL_CONFIG_PATH) -> Phase06Config:
    """Load and validate ``Phase06Config`` from ``configs/deep_learning_config.yaml``."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Phase 06 config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sec = raw.get("phase06", raw)
    data_sec = sec.get("data", {})
    vocab_sec = sec.get("vocabulary", {})
    train_sec = sec.get("training", {})
    art_sec = sec.get("artifacts", {})
    rep_sec = sec.get("reports", {})

    raw_cn = data_sec.get("class_names", DEFAULT_CLASS_NAMES)
    class_names = {int(k): str(v) for k, v in raw_cn.items()}

    models: dict[str, DLModelSpec] = {}
    for mkey, mval in (sec.get("models", {}) or {}).items():
        models[str(mkey)] = DLModelSpec(
            model_key=str(mkey),
            display_name=str(mval.get("display_name", mkey)),
            enabled=bool(mval.get("enabled", True)),
            params=dict(mval.get("params", {}) or {}),
        )

    cfg = Phase06Config(
        random_seed=int(sec.get("random_seed", 42)),
        framework=str(sec.get("framework", "pytorch")),
        device=str(sec.get("device", "auto")),
        data_config_path=str(data_sec.get("data_config_path", "configs/data_config.yaml")),
        model_config_path=str(data_sec.get("model_config_path", "configs/model_config.yaml")),
        text_column=str(data_sec.get("text_column", "cleaned_text")),
        raw_text_column=str(data_sec.get("raw_text_column", "Text")),
        id_column=str(data_sec.get("id_column", "Id")),
        group_column=str(data_sec.get("group_column", "text_group_id")),
        label_column=str(data_sec.get("label_column", "label")),
        expected_classes=tuple(int(c) for c in data_sec.get("expected_classes", [0, 1, 2])),
        class_names=class_names,
        max_train_samples=data_sec.get("max_train_samples"),
        max_val_samples=data_sec.get("max_val_samples"),
        max_test_samples=data_sec.get("max_test_samples"),
        max_vocab_size=int(vocab_sec.get("max_vocab_size", 30000)),
        min_freq=int(vocab_sec.get("min_freq", 2)),
        max_seq_len=int(vocab_sec.get("max_seq_len", 160)),
        pad_token=str(vocab_sec.get("pad_token", "<PAD>")),
        unk_token=str(vocab_sec.get("unk_token", "<UNK>")),
        lowercase=bool(vocab_sec.get("lowercase", True)),
        token_pattern=str(vocab_sec.get("token_pattern", DEFAULT_DL_TOKEN_PATTERN)),
        primary_metric=str(train_sec.get("primary_metric", "f1_macro")),
        batch_size=int(train_sec.get("batch_size", 128)),
        eval_batch_size=int(train_sec.get("eval_batch_size", 256)),
        epochs=int(train_sec.get("epochs", 8)),
        learning_rate=float(train_sec.get("learning_rate", 1e-3)),
        weight_decay=float(train_sec.get("weight_decay", 1e-4)),
        grad_clip_norm=float(train_sec.get("grad_clip_norm", 1.0)),
        use_class_weights=bool(train_sec.get("use_class_weights", True)),
        early_stopping_patience=int(train_sec.get("early_stopping_patience", 2)),
        early_stopping_min_delta=float(train_sec.get("early_stopping_min_delta", 5e-4)),
        num_workers=int(train_sec.get("num_workers", 0)),
        evaluate_selected_on_test=bool(train_sec.get("evaluate_selected_on_test", True)),
        models=models,
        models_dir=str(art_sec.get("models_dir", "reports/models/phase06")),
        best_model_filename=str(art_sec.get("best_model_filename", "best_dl_model.pt")),
        vocabulary_filename=str(art_sec.get("vocabulary_filename", "dl_vocabulary.json")),
        best_model_metadata_filename=str(art_sec.get("best_model_metadata_filename", "best_dl_metadata.json")),
        best_model_config_filename=str(art_sec.get("best_model_config_filename", "best_dl_config.json")),
        best_val_predictions_filename=str(art_sec.get("best_val_predictions_filename", "best_dl_val_predictions.npy")),
        best_test_predictions_filename=str(art_sec.get("best_test_predictions_filename", "best_dl_test_predictions.npy")),
        metrics_dir=str(rep_sec.get("metrics_dir", "reports/metrics")),
        figures_dir=str(rep_sec.get("figures_dir", "reports/figures")),
        comparison_csv_filename=str(rep_sec.get("comparison_csv_filename", "phase06_model_comparison.csv")),
        summary_json_filename=str(rep_sec.get("summary_json_filename", "phase06_deep_learning_summary.json")),
        phase05_comparison_json_filename=str(rep_sec.get("phase05_comparison_json_filename", "phase06_vs_phase05_comparison.json")),
        loss_curves_chart_filename=str(rep_sec.get("loss_curves_chart_filename", "06_training_validation_loss.png")),
        metric_curves_chart_filename=str(rep_sec.get("metric_curves_chart_filename", "06_training_validation_metrics.png")),
        model_comparison_chart_filename=str(rep_sec.get("model_comparison_chart_filename", "06_model_performance_comparison.png")),
        confusion_matrix_chart_filename=str(rep_sec.get("confusion_matrix_chart_filename", "06_best_model_confusion_matrix.png")),
        training_time_chart_filename=str(rep_sec.get("training_time_chart_filename", "06_training_time_comparison.png")),
    )
    cfg.validate()
    return cfg


def compute_balanced_class_weights(
    y_train: np.ndarray,
    expected_classes: Sequence[int] = (0, 1, 2),
) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights strictly from ``y_train``."""
    y = np.asarray(y_train, dtype=np.int64)
    n_samples = len(y)
    n_classes = len(expected_classes)
    weights = []
    for cls_id in expected_classes:
        cnt = int((y == int(cls_id)).sum())
        if cnt == 0:
            weights.append(1.0)
        else:
            weights.append(n_samples / (n_classes * cnt))
    return torch.tensor(weights, dtype=torch.float32)


@dataclass
class DLModelResult:
    """Complete training history, validation metrics, and best weights for one DL model."""

    model_key: str
    display_name: str
    params: dict[str, Any]
    num_parameters: int
    best_epoch: int
    epochs_ran: int
    early_stopped: bool
    history: list[dict[str, Any]]
    val_metrics: dict[str, Any]
    y_val_pred: np.ndarray
    val_probabilities: np.ndarray
    train_time_sec: float
    val_predict_time_sec: float
    best_state_dict: dict[str, torch.Tensor]
    device_used: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "display_name": self.display_name,
            "params": dict(self.params),
            "num_parameters": int(self.num_parameters),
            "best_epoch": int(self.best_epoch),
            "epochs_ran": int(self.epochs_ran),
            "early_stopped": bool(self.early_stopped),
            "train_time_sec": round(float(self.train_time_sec), 4),
            "val_predict_time_sec": round(float(self.val_predict_time_sec), 4),
            "device_used": self.device_used,
            "val_metrics": {k: v for k, v in self.val_metrics.items() if k != "classification_report_text"},
            "history": list(self.history),
        }


@torch.no_grad()
def evaluate_dl_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    expected_classes: Sequence[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
) -> tuple[float, dict[str, Any], np.ndarray, np.ndarray, float]:
    """Evaluate a PyTorch classifier on a DataLoader and compute Phase-05-compatible metrics."""
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    t0 = time.perf_counter()
    for input_ids, lengths, targets in loader:
        input_ids = input_ids.to(device)
        lengths = lengths.to(device)
        targets = targets.to(device)

        logits = model(input_ids, lengths)
        loss = criterion(logits, targets)
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)

        bs = int(targets.size(0))
        total_loss += float(loss.item()) * bs
        total_examples += bs
        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    predict_time_sec = float(time.perf_counter() - t0)
    y_true = np.concatenate(all_targets, axis=0).astype(np.int64)
    y_pred = np.concatenate(all_preds, axis=0).astype(np.int64)
    prob_matrix = np.concatenate(all_probs, axis=0).astype(np.float64)
    avg_loss = total_loss / max(total_examples, 1)

    metrics = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        expected_classes=expected_classes,
        class_names=class_names,
    )
    metrics["loss"] = round(float(avg_loss), 6)
    metrics["predict_time_sec"] = round(predict_time_sec, 6)
    return float(avg_loss), metrics, y_pred, prob_matrix, predict_time_sec


def train_single_dl_model(
    spec: DLModelSpec,
    vocab_size: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_train: np.ndarray,
    config: Phase06Config,
    device: torch.device,
) -> DLModelResult:
    """Train one PyTorch model with validation monitoring, early stopping, and best checkpointing."""
    set_deterministic_seed(config.random_seed)
    num_classes = len(config.expected_classes)
    model = build_dl_model(
        model_key=spec.model_key,
        vocab_size=vocab_size,
        num_classes=num_classes,
        params=spec.params,
        pad_idx=0,
    ).to(device)
    n_params = count_trainable_parameters(model)

    if config.use_class_weights:
        class_w = compute_balanced_class_weights(y_train, config.expected_classes).to(device)
        criterion: nn.Module = nn.CrossEntropyLoss(weight=class_w)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_epoch = 1
    best_state: dict[str, torch.Tensor] = copy.deepcopy(model.state_dict())
    best_val_metrics: dict[str, Any] = {}
    best_y_val_pred = np.array([], dtype=np.int64)
    best_val_probs = np.array([], dtype=np.float64)
    best_val_pred_time = 0.0
    no_improve_epochs = 0
    early_stopped = False

    train_t0 = time.perf_counter()
    for epoch in range(1, int(config.epochs) + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for input_ids, lengths, targets in train_loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, lengths)
            loss = criterion(logits, targets)
            loss.backward()
            if config.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), float(config.grad_clip_norm))
            optimizer.step()

            bs = int(targets.size(0))
            running_loss += float(loss.item()) * bs
            running_correct += int((logits.argmax(dim=-1) == targets).sum().item())
            running_total += bs

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)

        val_loss, val_metrics, y_val_pred, val_probs, val_pred_t = evaluate_dl_loader(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            expected_classes=config.expected_classes,
            class_names=config.class_names,
        )
        ep_sec = float(time.perf_counter() - ep_t0)
        val_primary = float(val_metrics[config.primary_metric])

        history.append(
            {
                "epoch": int(epoch),
                "train_loss": round(float(train_loss), 6),
                "train_accuracy": round(float(train_acc), 6),
                "val_loss": round(float(val_loss), 6),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_f1_macro": float(val_metrics["f1_macro"]),
                "val_f1_weighted": float(val_metrics["f1_weighted"]),
                "epoch_time_sec": round(ep_sec, 4),
            }
        )

        if val_primary > best_score + float(config.early_stopping_min_delta) or epoch == 1:
            if val_primary > best_score:
                best_score = val_primary
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_metrics = val_metrics
                best_y_val_pred = y_val_pred
                best_val_probs = val_probs
                best_val_pred_time = val_pred_t
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= int(config.early_stopping_patience):
                early_stopped = True
                break

    total_train_time = float(time.perf_counter() - train_t0)
    return DLModelResult(
        model_key=spec.model_key,
        display_name=spec.display_name,
        params=dict(spec.params),
        num_parameters=n_params,
        best_epoch=best_epoch,
        epochs_ran=len(history),
        early_stopped=early_stopped,
        history=history,
        val_metrics=best_val_metrics,
        y_val_pred=best_y_val_pred,
        val_probabilities=best_val_probs,
        train_time_sec=total_train_time,
        val_predict_time_sec=best_val_pred_time,
        best_state_dict=best_state,
        device_used=str(device),
    )


def select_best_dl_model(
    results: Sequence[DLModelResult],
    primary_metric: str = "f1_macro",
) -> tuple[DLModelResult, pd.DataFrame]:
    """Deterministically select the best DL model strictly on validation metrics (never wall-clock time)."""
    if not results:
        raise ValueError("Cannot select best DL model from an empty result list.")
    if primary_metric not in SUPPORTED_SELECTION_METRICS:
        raise ValueError(f"Unsupported primary_metric {primary_metric!r}.")

    ranked = sorted(
        results,
        key=lambda r: (
            -float(r.val_metrics[primary_metric]),
            -float(r.val_metrics["f1_weighted"]),
            -float(r.val_metrics["accuracy"]),
            int(r.num_parameters),
            str(r.model_key),
        ),
    )

    rows = []
    for rank, r in enumerate(ranked, start=1):
        m = r.val_metrics
        per_cls = m.get("per_class", {})
        rows.append(
            {
                "rank": rank,
                "model_key": r.model_key,
                "model_name": r.display_name,
                "num_parameters": r.num_parameters,
                "best_epoch": r.best_epoch,
                "epochs_ran": r.epochs_ran,
                "early_stopped": r.early_stopped,
                "accuracy": float(m["accuracy"]),
                "precision_macro": float(m["precision_macro"]),
                "recall_macro": float(m["recall_macro"]),
                "f1_macro": float(m["f1_macro"]),
                "f1_weighted": float(m["f1_weighted"]),
                "val_loss": float(m.get("loss", 0.0)),
                "f1_negative": float(per_cls.get("Negative", {}).get("f1_score", 0.0)),
                "f1_neutral": float(per_cls.get("Neutral", {}).get("f1_score", 0.0)),
                "f1_positive": float(per_cls.get("Positive", {}).get("f1_score", 0.0)),
                "train_time_sec": round(float(r.train_time_sec), 4),
                "val_predict_time_sec": round(float(r.val_predict_time_sec), 4),
                "device": r.device_used,
            }
        )
    return ranked[0], pd.DataFrame(rows)


def compare_with_phase05(
    selected_dl: DLModelResult,
    bundle: Phase06DataBundle,
    config: Phase06Config,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Compare selected Phase 06 DL model against real persisted Phase 05 artifacts if available.

    Never fabricates Phase 05 metrics. Explicitly reports missing artifacts, corrupted/invalid
    metadata or metric files, or split mismatches (e.g., subsampled DL experiment vs full Phase 05).
    """
    model_cfg_path = resolve_path(config.model_config_path, project_root)
    try:
        p05 = load_phase05_artifacts(config_path=model_cfg_path, project_root=project_root, load_phase04_vectorizer=False)
    except FileNotFoundError as exc:
        return {
            "status": "BLOCKED_MISSING_PHASE05_ARTIFACTS",
            "fair_comparison_verified": False,
            "reason": str(exc),
            "missing_artifacts_note": (
                "Phase 05 Traditional ML persisted artifacts (reports/models/best_traditional_ml_model.joblib, "
                "best_model_metadata.json, best_model_val_predictions.npy, reports/metrics/phase05_*) "
                "are not present on disk. Run 'python scripts/run_phase05.py' on Phase 04 artifacts first."
            ),
            "phase06_selected_model": selected_dl.model_key,
            "phase06_val_f1_macro": float(selected_dl.val_metrics["f1_macro"]),
        }
    except Exception as exc:
        return {
            "status": "INVALID_PHASE05_ARTIFACTS",
            "fair_comparison_verified": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "phase06_selected_model": selected_dl.model_key,
            "phase06_val_f1_macro": float(selected_dl.val_metrics["f1_macro"]),
        }

    meta = p05.get("metadata")
    val_preds_raw = p05.get("val_predictions")
    if not isinstance(meta, Mapping) or val_preds_raw is None:
        return {
            "status": "INVALID_PHASE05_ARTIFACTS",
            "fair_comparison_verified": False,
            "reason": "Phase 05 metadata is not a valid mapping or val_predictions array is missing.",
            "phase06_selected_model": selected_dl.model_key,
            "phase06_val_f1_macro": float(selected_dl.val_metrics["f1_macro"]),
        }

    p05_val_metrics = meta.get("validation_metrics")
    if not isinstance(p05_val_metrics, Mapping) or "f1_macro" not in p05_val_metrics or "accuracy" not in p05_val_metrics:
        return {
            "status": "INVALID_PHASE05_ARTIFACTS",
            "fair_comparison_verified": False,
            "reason": "Phase 05 metadata is missing required 'validation_metrics' keys ('f1_macro', 'accuracy').",
            "phase06_selected_model": selected_dl.model_key,
            "phase06_val_f1_macro": float(selected_dl.val_metrics["f1_macro"]),
        }

    try:
        p05_val_preds = np.asarray(val_preds_raw, dtype=np.int64)
        p05_val_n = int(len(p05_val_preds))
        p05_f1 = float(p05_val_metrics["f1_macro"])
        p05_f1_w = float(p05_val_metrics.get("f1_weighted", 0.0))
        p05_acc = float(p05_val_metrics["accuracy"])
        p05_classes = [int(c) for c in meta.get("class_labels", [])]
    except (TypeError, ValueError) as exc:
        return {
            "status": "INVALID_PHASE05_ARTIFACTS",
            "fair_comparison_verified": False,
            "reason": f"Invalid numeric values in Phase 05 metadata or predictions: {exc}",
            "phase06_selected_model": selected_dl.model_key,
            "phase06_val_f1_macro": float(selected_dl.val_metrics["f1_macro"]),
        }

    p06_val_n = int(len(bundle.y_val))
    p06_classes = list(config.expected_classes)

    alignment_issues: list[str] = []
    if p05_classes != p06_classes:
        alignment_issues.append(f"Class label mismatch: Phase 05={p05_classes} vs Phase 06={p06_classes}")
    if p05_val_n != p06_val_n:
        alignment_issues.append(
            f"Validation sample count mismatch: Phase 05={p05_val_n} vs Phase 06={p06_val_n} "
            f"(is_subsampled={bundle.is_subsampled})"
        )
    if bundle.is_subsampled:
        alignment_issues.append("Phase 06 ran on a subsampled dataset; cannot be treated as a full-split comparison.")

    fair = len(alignment_issues) == 0
    p06_f1 = float(selected_dl.val_metrics["f1_macro"])
    p06_acc = float(selected_dl.val_metrics["accuracy"])

    agreement_stats: dict[str, Any] | None = None
    if p05_val_n == len(selected_dl.y_val_pred) and p05_val_n > 0:
        agree_mask = p05_val_preds == np.asarray(selected_dl.y_val_pred, dtype=np.int64)
        agreement_stats = {
            "val_agreement_count": int(agree_mask.sum()),
            "val_disagreement_count": int((~agree_mask).sum()),
            "val_agreement_rate": round(float(agree_mask.mean()), 6),
        }

    return {
        "status": "VERIFIED" if fair else "PARTIAL_SPLIT_MISMATCH",
        "fair_comparison_verified": fair,
        "alignment_issues": alignment_issues,
        "prediction_agreement": agreement_stats,
        "phase05": {
            "selected_run_id": meta.get("selected_run_id"),
            "model_key": meta.get("model_key"),
            "display_name": meta.get("display_name"),
            "val_samples": p05_val_n,
            "val_f1_macro": round(p05_f1, 6),
            "val_f1_weighted": round(p05_f1_w, 6),
            "val_accuracy": round(p05_acc, 6),
            "train_time_sec": meta.get("training_info", {}).get("train_time_sec"),
        },
        "phase06": {
            "model_key": selected_dl.model_key,
            "display_name": selected_dl.display_name,
            "val_samples": p06_val_n,
            "val_f1_macro": round(p06_f1, 6),
            "val_f1_weighted": round(float(selected_dl.val_metrics["f1_weighted"]), 6),
            "val_accuracy": round(p06_acc, 6),
            "train_time_sec": round(float(selected_dl.train_time_sec), 4),
        },
        "delta_phase06_minus_phase05": {
            "val_f1_macro": round(p06_f1 - p05_f1, 6),
            "val_accuracy": round(p06_acc - p05_acc, 6),
        },
    }


def generate_phase06_figures(
    results: Sequence[DLModelResult],
    comparison_df: pd.DataFrame,
    selected: DLModelResult,
    figures_dir: str | Path,
    config: Phase06Config,
) -> dict[str, Path]:
    """Generate and save all Phase 06 diagnostic and comparison figures from actual outputs."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    sns.set_theme(style="whitegrid")

    # 1. Training Loss vs Validation Loss
    p_loss = fig_dir / config.loss_curves_chart_filename
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for r in results:
        epochs = [h["epoch"] for h in r.history]
        tr_l = [h["train_loss"] for h in r.history]
        va_l = [h["val_loss"] for h in r.history]
        line = ax.plot(epochs, tr_l, linestyle="--", marker="o", markersize=4, label=f"{r.model_key} (train)")
        ax.plot(epochs, va_l, linestyle="-", marker="s", markersize=4, color=line[0].get_color(), label=f"{r.model_key} (val)")
    ax.set_xlabel("Epoch", fontweight="bold")
    ax.set_ylabel("Cross-Entropy Loss", fontweight="bold")
    ax.set_title("Phase 06 — Training vs. Validation Loss Across Deep Learning Models", fontweight="bold")
    ax.legend(ncol=2, fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(p_loss, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["loss_curves"] = p_loss

    # 2. Training Accuracy vs Validation Accuracy & Validation Macro-F1
    p_met = fig_dir / config.metric_curves_chart_filename
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for r in results:
        epochs = [h["epoch"] for h in r.history]
        line = axes[0].plot(epochs, [h["train_accuracy"] for h in r.history], linestyle="--", marker="o", markersize=4, label=f"{r.model_key} (train)")
        axes[0].plot(epochs, [h["val_accuracy"] for h in r.history], linestyle="-", marker="s", markersize=4, color=line[0].get_color(), label=f"{r.model_key} (val)")
        axes[1].plot(epochs, [h["val_f1_macro"] for h in r.history], linestyle="-", marker="s", markersize=4, color=line[0].get_color(), label=r.display_name)
    axes[0].set_title("Training vs. Validation Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=8, frameon=True)
    axes[1].set_title("Validation Macro-F1 (Primary Selection Metric)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].legend(fontsize=8.5, frameon=True)
    fig.suptitle("Phase 06 — Learning Curves Across Neural Architectures", fontweight="bold")
    fig.tight_layout()
    fig.savefig(p_met, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["metric_curves"] = p_met

    # 3. Model Performance Comparison
    p_comp = fig_dir / config.model_comparison_chart_filename
    plot_df = comparison_df.sort_values("f1_macro", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(plot_df))
    bh = 0.25
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 1.0 * len(plot_df) + 1.8)))
    b1 = ax.barh(y_pos + bh, plot_df["f1_macro"], height=bh, label="Macro F1 (Primary)", color="#1f77b4")
    b2 = ax.barh(y_pos, plot_df["f1_weighted"], height=bh, label="Weighted F1", color="#2ca02c")
    b3 = ax.barh(y_pos - bh, plot_df["accuracy"], height=bh, label="Accuracy", color="#ff7f0e")
    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            ax.text(min(w + 0.008, 0.99), bar.get_y() + bar.get_height() / 2.0, f"{w:.4f}", va="center", fontsize=8.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model_name"], fontsize=9)
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Validation Score", fontweight="bold")
    ax.set_title("Phase 06 — Deep Learning Validation Performance Comparison", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(p_comp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["model_comparison"] = p_comp

    # 4. Confusion Matrix for Selected Model
    p_cm = fig_dir / config.confusion_matrix_chart_filename
    cm = np.asarray(selected.val_metrics["confusion_matrix"], dtype=np.int64)
    names = [config.class_names.get(int(c), f"Class_{c}") for c in config.expected_classes]
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64) * 100.0
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm_norm[i, j]:.1f}%\n({cm[i, j]:,})"
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0.0, vmax=100.0, xticklabels=names, yticklabels=names, cbar=False, ax=ax)
    ax.set_title(f"Selected DL Model: {selected.display_name}\nVal Macro F1 = {selected.val_metrics['f1_macro']:.4f}", fontweight="bold")
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("True Class", fontweight="bold")
    fig.tight_layout()
    fig.savefig(p_cm, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["confusion_matrix"] = p_cm

    # 5. Training Time Comparison
    p_time = fig_dir / config.training_time_chart_filename
    t_df = comparison_df.sort_values("train_time_sec", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, max(4.0, 0.85 * len(t_df) + 1.5)))
    bars = ax.barh(np.arange(len(t_df)), t_df["train_time_sec"], color="#4c72b0")
    max_t = max(float(t_df["train_time_sec"].max()), 0.01)
    ax.set_xlim(0.0, max_t * 1.22)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + max_t * 0.02, bar.get_y() + bar.get_height() / 2.0, f"{w:.2f}s", va="center", fontsize=8.5)
    ax.set_yticks(np.arange(len(t_df)))
    ax.set_yticklabels(t_df["model_name"], fontsize=9)
    ax.set_xlabel("Total Training Time (seconds)", fontweight="bold")
    ax.set_title("Phase 06 — Training Duration Comparison Across DL Models", fontweight="bold")
    fig.tight_layout()
    fig.savefig(p_time, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["training_time"] = p_time

    return saved


def save_dl_artifacts(
    selected: DLModelResult,
    vocabulary: SequenceVocabulary,
    config: Phase06Config,
    error_analysis: Mapping[str, Any],
    test_metrics: Mapping[str, Any] | None = None,
    y_test_pred: np.ndarray | None = None,
    test_probabilities: np.ndarray | None = None,
    val_ids: np.ndarray | None = None,
    test_ids: np.ndarray | None = None,
    cleaning_config: TextCleaningConfig | None = None,
    project_root: Path = PROJECT_ROOT,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Persist selected PyTorch checkpoint, vocabulary, config, metadata, and predictions."""
    models_dir = resolve_path(config.models_dir, project_root)
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / config.best_model_filename
    vocab_path = models_dir / config.vocabulary_filename
    cfg_path = models_dir / config.best_model_config_filename
    meta_path = models_dir / config.best_model_metadata_filename
    val_pred_path = models_dir / config.best_val_predictions_filename
    val_prob_path = models_dir / "best_dl_val_probabilities.npy"

    checkpoint = {
        "model_key": selected.model_key,
        "display_name": selected.display_name,
        "vocab_size": int(len(vocabulary)),
        "num_classes": int(len(config.expected_classes)),
        "expected_classes": list(config.expected_classes),
        "class_names": {int(k): str(v) for k, v in config.class_names.items()},
        "model_params": dict(selected.params),
        "pad_idx": int(vocabulary.pad_idx),
        "state_dict": selected.best_state_dict,
    }
    torch.save(checkpoint, model_path)
    vocabulary.save(vocab_path, cleaning_config=cleaning_config or TextCleaningConfig())
    np.save(val_pred_path, np.asarray(selected.y_val_pred, dtype=np.int64))
    np.save(val_prob_path, np.asarray(selected.val_probabilities, dtype=np.float32))

    saved_paths: dict[str, Path] = {
        "best_model": model_path,
        "vocabulary": vocab_path,
        "best_model_config": cfg_path,
        "best_model_metadata": meta_path,
        "best_val_predictions": val_pred_path,
        "best_val_probabilities": val_prob_path,
    }

    test_pred_sha: str | None = None
    if y_test_pred is not None:
        test_pred_path = models_dir / config.best_test_predictions_filename
        np.save(test_pred_path, np.asarray(y_test_pred, dtype=np.int64))
        saved_paths["best_test_predictions"] = test_pred_path
        test_pred_sha = compute_file_sha256(test_pred_path)
    if test_probabilities is not None:
        test_prob_path = models_dir / "best_dl_test_probabilities.npy"
        np.save(test_prob_path, np.asarray(test_probabilities, dtype=np.float32))
        saved_paths["best_test_probabilities"] = test_prob_path
    if val_ids is not None:
        val_ids_path = models_dir / "val_ids.npy"
        np.save(val_ids_path, np.asarray(val_ids))
        saved_paths["val_ids"] = val_ids_path
    if test_ids is not None:
        test_ids_path = models_dir / "test_ids.npy"
        np.save(test_ids_path, np.asarray(test_ids))
        saved_paths["test_ids"] = test_ids_path

    cfg_payload = {
        "model_key": selected.model_key,
        "display_name": selected.display_name,
        "model_params": dict(selected.params),
        "phase06_config": config.to_dict(),
    }
    cfg_path.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    metadata: dict[str, Any] = {
        "phase": "Phase 06 — Deep Learning",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "framework": "pytorch",
        "model_key": selected.model_key,
        "display_name": selected.display_name,
        "num_parameters": int(selected.num_parameters),
        "best_epoch": int(selected.best_epoch),
        "epochs_ran": int(selected.epochs_ran),
        "early_stopped": bool(selected.early_stopped),
        "class_labels": list(config.expected_classes),
        "class_names": {str(k): v for k, v in config.class_names.items()},
        "validation_metrics": {k: v for k, v in selected.val_metrics.items() if k != "classification_report_text"},
        "test_metrics": (
            {k: v for k, v in test_metrics.items() if k != "classification_report_text"}
            if test_metrics is not None
            else None
        ),
        "validation_error_analysis": dict(error_analysis),
        "training_info": {
            "random_seed": int(config.random_seed),
            "device_used": selected.device_used,
            "train_time_sec": round(float(selected.train_time_sec), 4),
            "val_predict_time_sec": round(float(selected.val_predict_time_sec), 4),
            "vocab_size": int(len(vocabulary)),
            "max_seq_len": int(vocabulary.max_seq_len),
        },
        "artifact_files": {
            "model_pt": model_path.name,
            "model_sha256": compute_file_sha256(model_path),
            "model_size_bytes": int(model_path.stat().st_size),
            "vocabulary_json": vocab_path.name,
            "vocabulary_sha256": compute_file_sha256(vocab_path),
            "val_predictions_npy": val_pred_path.name,
            "val_predictions_sha256": compute_file_sha256(val_pred_path),
            "test_predictions_sha256": test_pred_sha,
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return saved_paths, metadata


class DeepLearningPredictor:
    """Reusable PyTorch sentiment inference wrapper bundling model, vocabulary, and cleaning config."""

    def __init__(
        self,
        model: nn.Module,
        vocabulary: SequenceVocabulary,
        class_names: Mapping[int, str] | None = None,
        cleaning_config: TextCleaningConfig | None = None,
        device: str | torch.device = "cpu",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.device = select_device(str(device)) if isinstance(device, str) else device
        self.model = model.to(self.device)
        self.model.eval()
        self.vocabulary = vocabulary
        self.class_names = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
        self.cleaning_config = cleaning_config or TextCleaningConfig()
        self.metadata = dict(metadata or {})

    @classmethod
    def from_artifacts(
        cls,
        model_path: str | Path,
        vocab_path: str | Path,
        metadata_path: str | Path | None = None,
        device: str = "cpu",
    ) -> "DeepLearningPredictor":
        """Reload persisted PyTorch checkpoint, vocabulary, and cleaning config from disk."""
        m_path = Path(model_path)
        if not m_path.exists():
            raise FileNotFoundError(f"Saved DL checkpoint not found: {m_path}")
        checkpoint = torch.load(m_path, map_location="cpu", weights_only=True)
        vocabulary, raw_clean_cfg = SequenceVocabulary.load(vocab_path)
        cleaning_cfg = TextCleaningConfig(**raw_clean_cfg) if isinstance(raw_clean_cfg, dict) else TextCleaningConfig()

        model = build_dl_model(
            model_key=str(checkpoint["model_key"]),
            vocab_size=int(checkpoint["vocab_size"]),
            num_classes=int(checkpoint["num_classes"]),
            params=checkpoint.get("model_params", {}),
            pad_idx=int(checkpoint.get("pad_idx", 0)),
        )
        model.load_state_dict(checkpoint["state_dict"])

        meta: dict[str, Any] = {}
        if metadata_path is not None and Path(metadata_path).exists():
            meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))

        return cls(
            model=model,
            vocabulary=vocabulary,
            class_names=checkpoint.get("class_names", DEFAULT_CLASS_NAMES),
            cleaning_config=cleaning_cfg,
            device=device,
            metadata=meta,
        )

    @torch.no_grad()
    def predict(
        self,
        texts: str | Sequence[str],
        apply_cleaning: bool = True,
    ) -> dict[str, Any]:
        """Predict sentiment class IDs, labels, and softmax probabilities for raw or cleaned reviews."""
        if isinstance(texts, str):
            text_list = [texts]
            single_input = True
        elif isinstance(texts, Sequence) and not isinstance(texts, (bytes, bytearray)):
            text_list = list(texts)
            if not text_list:
                raise ValueError("texts must contain at least one review string.")
            for idx, item in enumerate(text_list):
                if not isinstance(item, str):
                    raise TypeError(f"Every item in texts must be str; index {idx} has type {type(item).__name__}.")
            single_input = False
        else:
            raise TypeError(f"texts must be str or Sequence[str], got {type(texts).__name__}.")

        if apply_cleaning:
            input_ids, lengths = clean_and_encode_texts(text_list, self.vocabulary, self.cleaning_config)
        else:
            ids_np, lens_np, _ = self.vocabulary.encode_corpus(text_list)
            input_ids = torch.from_numpy(ids_np.astype(np.int64))
            lengths = torch.from_numpy(lens_np.astype(np.int64))

        input_ids = input_ids.to(self.device)
        lengths = lengths.to(self.device)
        logits = self.model(input_ids, lengths)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        pred_ids = np.argmax(probs, axis=-1).astype(np.int64)

        sorted_classes = sorted(self.class_names.keys())
        prob_dicts = [
            {self.class_names[c]: round(float(row[i]), 6) for i, c in enumerate(sorted_classes)}
            for row in probs
        ]
        pred_labels = [self.class_names.get(int(cid), f"Class_{int(cid)}") for cid in pred_ids.tolist()]

        return {
            "n_samples": len(text_list),
            "single_input": single_input,
            "predictions": pred_ids.tolist(),
            "predicted_labels": pred_labels,
            "probabilities": prob_dicts,
            "probability_matrix": probs,
        }


@dataclass
class Phase06PipelineResult:
    """Container holding all Phase 06 trained DL models, metrics, comparisons, and output paths."""

    config: Phase06Config
    data_validation: dict[str, Any]
    memory_estimate: dict[str, float]
    model_results: dict[str, DLModelResult]
    comparison_df: pd.DataFrame
    selected_model: DLModelResult
    error_analysis: dict[str, Any]
    test_metrics: dict[str, Any] | None
    y_test_pred: np.ndarray | None
    phase05_comparison: dict[str, Any]
    summary: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    output_paths: dict[str, Path] = field(default_factory=dict)


def run_phase06_pipeline(
    config_path: str | Path = DEFAULT_DL_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
    phase06_config: Phase06Config | None = None,
    data_bundle: Phase06DataBundle | None = None,
    execution_mode: str = "standard",
    save_outputs: bool = True,
) -> Phase06PipelineResult:
    """Execute the complete Phase 06 Deep Learning workflow cleanly and reproducibly."""
    t0 = time.perf_counter()
    rss_start = _current_process_rss_mb()

    cfg = phase06_config if phase06_config is not None else load_dl_config(config_path)
    cfg.validate()
    device = select_device(cfg.device)
    set_deterministic_seed(cfg.random_seed)

    cleaning_cfg = TextCleaningConfig()
    data_cfg_path = resolve_path(cfg.data_config_path, project_root)
    if data_cfg_path.exists():
        try:
            cleaning_cfg = load_phase04_config(data_cfg_path).cleaning
        except Exception:
            pass

    if data_bundle is None:
        train_df, val_df, test_df, _ = load_phase04_cleaned_splits(data_cfg_path, project_root=project_root)
        bundle = prepare_dl_data_bundle_from_dataframes(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            text_column=cfg.text_column,
            label_column=cfg.label_column,
            id_column=cfg.id_column,
            group_column=cfg.group_column,
            expected_classes=cfg.expected_classes,
            max_vocab_size=cfg.max_vocab_size,
            min_freq=cfg.min_freq,
            max_seq_len=cfg.max_seq_len,
            lowercase=cfg.lowercase,
            token_pattern=cfg.token_pattern,
            max_train_samples=cfg.max_train_samples,
            max_val_samples=cfg.max_val_samples,
            max_test_samples=cfg.max_test_samples,
            random_seed=cfg.random_seed,
            data_source="phase04_cleaned_parquets",
        )
    else:
        bundle = data_bundle

    max_embed = max(int(m.params.get("embedding_dim", 96)) for m in cfg.models.values() if m.enabled)
    mem_est = estimate_dl_memory_mb(
        n_train=len(bundle.train_dataset),
        n_val=len(bundle.val_dataset),
        n_test=len(bundle.test_dataset),
        max_seq_len=bundle.vocabulary.max_seq_len,
        vocab_size=len(bundle.vocabulary),
        embedding_dim=max_embed,
        batch_size=cfg.batch_size,
    )

    train_loader, val_loader, test_loader = create_dataloaders(
        bundle=bundle,
        batch_size=cfg.batch_size,
        eval_batch_size=cfg.eval_batch_size,
        num_workers=cfg.num_workers,
        random_seed=cfg.random_seed,
    )

    model_results: dict[str, DLModelResult] = {}
    for mkey, spec in cfg.models.items():
        if not spec.enabled:
            continue
        logger.info("Training Phase 06 DL model '%s' on %s...", mkey, device)
        model_results[mkey] = train_single_dl_model(
            spec=spec,
            vocab_size=len(bundle.vocabulary),
            train_loader=train_loader,
            val_loader=val_loader,
            y_train=bundle.y_train,
            config=cfg,
            device=device,
        )

    selected, comparison_df = select_best_dl_model(list(model_results.values()), primary_metric=cfg.primary_metric)
    error_analysis = summarize_error_patterns(
        y_true=bundle.y_val,
        y_pred=selected.y_val_pred,
        expected_classes=cfg.expected_classes,
        class_names=cfg.class_names,
    )

    # Final test evaluation ONCE on the single selected model (never used for tuning/selection)
    test_metrics: dict[str, Any] | None = None
    y_test_pred: np.ndarray | None = None
    test_probabilities: np.ndarray | None = None
    if cfg.evaluate_selected_on_test:
        best_model = build_dl_model(
            model_key=selected.model_key,
            vocab_size=len(bundle.vocabulary),
            num_classes=len(cfg.expected_classes),
            params=selected.params,
            pad_idx=bundle.vocabulary.pad_idx,
        ).to(device)
        best_model.load_state_dict(selected.best_state_dict)
        if cfg.use_class_weights:
            cw = compute_balanced_class_weights(bundle.y_train, cfg.expected_classes).to(device)
            test_crit: nn.Module = nn.CrossEntropyLoss(weight=cw)
        else:
            test_crit = nn.CrossEntropyLoss()
        _, test_metrics, y_test_pred, test_probabilities, _ = evaluate_dl_loader(
            model=best_model,
            loader=test_loader,
            criterion=test_crit,
            device=device,
            expected_classes=cfg.expected_classes,
            class_names=cfg.class_names,
        )

    phase05_comp = compare_with_phase05(
        selected_dl=selected,
        bundle=bundle,
        config=cfg,
        project_root=project_root,
    )

    total_elapsed = float(time.perf_counter() - t0)
    rss_end = _current_process_rss_mb()

    summary: dict[str, Any] = {
        "phase": "Phase 06 — Deep Learning",
        "execution_mode": execution_mode,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "framework": "pytorch",
        "device_used": str(device),
        "test_used_for_tuning_or_selection": False,
        "selected_model_evaluated_on_test": bool(test_metrics is not None),
        "data_validation": bundle.validation_summary,
        "memory_estimate_mb": mem_est,
        "selected_model": {
            "model_key": selected.model_key,
            "display_name": selected.display_name,
            "num_parameters": selected.num_parameters,
            "best_epoch": selected.best_epoch,
            "val_f1_macro": float(selected.val_metrics["f1_macro"]),
            "val_f1_weighted": float(selected.val_metrics["f1_weighted"]),
            "val_accuracy": float(selected.val_metrics["accuracy"]),
            "test_metrics": (
                {k: v for k, v in test_metrics.items() if k != "classification_report_text"}
                if test_metrics is not None
                else None
            ),
        },
        "models": {k: v.to_summary_dict() for k, v in model_results.items()},
        "validation_error_analysis": error_analysis,
        "phase05_comparison": phase05_comp,
        "runtime_and_memory": {
            "total_pipeline_time_sec": round(total_elapsed, 4),
            "rss_start_mb": rss_start,
            "rss_end_mb": rss_end,
        },
        "config": cfg.to_dict(),
    }

    output_paths: dict[str, Path] = {}
    metadata: dict[str, Any] = {}

    if save_outputs:
        art_paths, metadata = save_dl_artifacts(
            selected=selected,
            vocabulary=bundle.vocabulary,
            config=cfg,
            error_analysis=error_analysis,
            test_metrics=test_metrics,
            y_test_pred=y_test_pred,
            test_probabilities=test_probabilities,
            val_ids=bundle.val_ids,
            test_ids=bundle.test_ids,
            cleaning_config=cleaning_cfg,
            project_root=project_root,
        )
        output_paths.update(art_paths)

        metrics_dir = resolve_path(cfg.metrics_dir, project_root)
        metrics_dir.mkdir(parents=True, exist_ok=True)

        comp_csv = metrics_dir / cfg.comparison_csv_filename
        comparison_df.to_csv(comp_csv, index=False)
        output_paths["comparison_csv"] = comp_csv

        sum_json = metrics_dir / cfg.summary_json_filename
        sum_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        output_paths["summary_json"] = sum_json

        p05_json = metrics_dir / cfg.phase05_comparison_json_filename
        p05_json.write_text(json.dumps(phase05_comp, indent=2), encoding="utf-8")
        output_paths["phase05_comparison_json"] = p05_json

        fig_dir = resolve_path(cfg.figures_dir, project_root)
        fig_paths = generate_phase06_figures(
            results=list(model_results.values()),
            comparison_df=comparison_df,
            selected=selected,
            figures_dir=fig_dir,
            config=cfg,
        )
        output_paths.update({f"figure_{k}": v for k, v in fig_paths.items()})

    return Phase06PipelineResult(
        config=cfg,
        data_validation=bundle.validation_summary,
        memory_estimate=mem_est,
        model_results=model_results,
        comparison_df=comparison_df,
        selected_model=selected,
        error_analysis=error_analysis,
        test_metrics=test_metrics,
        y_test_pred=y_test_pred,
        phase05_comparison=phase05_comp,
        summary=summary,
        metadata=metadata,
        output_paths=output_paths,
    )
