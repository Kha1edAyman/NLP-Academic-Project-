"""Phase 07 & Phase 08 — Transformer Baseline and Advanced Fine-Tuning (PyTorch + Hugging Face).

Implements modular, leakage-safe Transformer sequence classification supporting:
- Phase 07: Pretrained Transformer baseline (default ``distilbert-base-uncased``)
  using the model's native ``AutoTokenizer``, dynamic batch padding, attention
  masks, validation-based early stopping and checkpointing on ``f1_macro``.
- Phase 08: Controlled advanced fine-tuning & optimization strategies:
  1. ``frozen_encoder``: Freeze base Transformer encoder; train classification head only.
  2. ``partial_last_k``: Freeze embeddings & lower layers; unfreeze top-K encoder
     blocks + classification head with discriminative learning rates.
  3. ``full_finetune``: End-to-end fine-tuning with discriminative head LR,
     linear warmup + cosine/linear decay, gradient accumulation, gradient clipping,
     and train-only inverse-frequency class weighting.
- Standalone persistence & reloadable inference (``TransformerSentimentPredictor``)
  without requiring internet access or training state at prediction time.
"""

from __future__ import annotations

import copy
import html
import json
import logging
import math
import platform
import re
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
import transformers
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.data.loader import PROJECT_ROOT, compute_file_sha256
from src.data.phase03_pipeline import load_phase03_splits
from src.models.deep_learning import (
    compute_balanced_class_weights,
    select_device,
    set_deterministic_seed,
)
from src.models.dl_data import (
    load_phase04_cleaned_splits,
    stratified_subsample_dataframe,
    validate_dl_split_dataframes,
)
from src.models.model_evaluation import (
    DEFAULT_CLASS_NAMES,
    SUPPORTED_SELECTION_METRICS,
    evaluate_predictions,
    summarize_error_patterns,
)
from src.models.model_training import resolve_path
from src.models.traditional_ml import _current_process_rss_mb

logger = logging.getLogger(__name__)

DEFAULT_TRANSFORMER_CONFIG_PATH = PROJECT_ROOT / "configs" / "transformer_config.yaml"
SUPPORTED_FINETUNE_STRATEGIES = frozenset({"frozen_encoder", "partial_last_k", "full_finetune"})
SUPPORTED_LR_SCHEDULERS = frozenset({"linear", "cosine", "constant"})

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"\s+")


def prepare_transformer_text(
    text: Any,
    strip_html: bool = True,
    normalize_whitespace: bool = True,
) -> str:
    """Clean HTML markup while preserving punctuation, casing cues, and negations for Transformers."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = text if isinstance(text, str) else str(text)
    if strip_html:
        s = html.unescape(s)
        s = _HTML_TAG_RE.sub(" ", s)
    if normalize_whitespace:
        s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


class TransformerReviewDataset(Dataset):
    """Dataset storing pre-prepared texts, integer labels, and stable review IDs."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int] | np.ndarray,
        sample_ids: Sequence[Any] | np.ndarray | None = None,
    ) -> None:
        if len(texts) != len(labels):
            raise ValueError(f"texts length ({len(texts)}) != labels length ({len(labels)}).")
        if sample_ids is not None and len(sample_ids) != len(texts):
            raise ValueError(f"sample_ids length ({len(sample_ids)}) != texts length ({len(texts)}).")
        self.texts = [str(t) for t in texts]
        self.labels = np.asarray(labels, dtype=np.int64)
        self.sample_ids = np.asarray(sample_ids) if sample_ids is not None else np.arange(len(texts))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "text": self.texts[idx],
            "label": int(self.labels[idx]),
            "sample_id": self.sample_ids[idx],
        }


class DynamicPaddingCollator:
    """Tokenize and dynamically pad each mini-batch to ``min(batch_max_len, max_seq_len)``."""

    def __init__(self, tokenizer: Any, max_seq_len: int = 128) -> None:
        if max_seq_len < 4:
            raise ValueError(f"max_seq_len must be >= 4, got {max_seq_len}.")
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [item["text"] for item in batch]
        labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": labels,
        }


@dataclass(frozen=True)
class TransformerExperimentSpec:
    """Configuration for a single Phase 07 or Phase 08 Transformer training run."""

    experiment_id: str
    display_name: str
    pretrained_model_name: str = "distilbert-base-uncased"
    strategy: str = "full_finetune"
    unfreeze_last_k_layers: int = 0
    max_seq_len: int = 128
    batch_size: int = 32
    eval_batch_size: int = 64
    epochs: int = 2
    learning_rate: float = 3e-5
    head_lr_multiplier: float = 1.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    lr_scheduler: str = "linear"
    grad_accumulation_steps: int = 1
    grad_clip_norm: float = 1.0
    use_class_weights: bool = False
    use_amp: bool = False
    early_stopping_patience: int = 2
    early_stopping_min_delta: float = 5e-4
    primary_metric: str = "f1_macro"
    random_seed: int = 42
    strip_html: bool = True
    normalize_whitespace: bool = True

    def validate(self) -> None:
        if self.strategy not in SUPPORTED_FINETUNE_STRATEGIES:
            raise ValueError(
                f"Unsupported fine-tuning strategy {self.strategy!r}; expected one of {sorted(SUPPORTED_FINETUNE_STRATEGIES)}."
            )
        if self.strategy == "partial_last_k" and self.unfreeze_last_k_layers < 1:
            raise ValueError("unfreeze_last_k_layers must be >= 1 when strategy='partial_last_k'.")
        if self.lr_scheduler not in SUPPORTED_LR_SCHEDULERS:
            raise ValueError(f"Unsupported lr_scheduler {self.lr_scheduler!r}.")
        if self.primary_metric not in SUPPORTED_SELECTION_METRICS:
            raise ValueError(f"Unsupported primary_metric {self.primary_metric!r}.")
        if self.max_seq_len < 4:
            raise ValueError("max_seq_len must be >= 4.")
        if self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch_size and eval_batch_size must be >= 1.")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.learning_rate <= 0 or self.head_lr_multiplier <= 0:
            raise ValueError("learning_rate and head_lr_multiplier must be > 0.")
        if self.grad_accumulation_steps < 1:
            raise ValueError("grad_accumulation_steps must be >= 1.")
        if not (0.0 <= self.warmup_ratio < 1.0):
            raise ValueError("warmup_ratio must be in [0.0, 1.0).")

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "display_name": self.display_name,
            "pretrained_model_name": self.pretrained_model_name,
            "strategy": self.strategy,
            "unfreeze_last_k_layers": int(self.unfreeze_last_k_layers),
            "max_seq_len": int(self.max_seq_len),
            "batch_size": int(self.batch_size),
            "eval_batch_size": int(self.eval_batch_size),
            "epochs": int(self.epochs),
            "learning_rate": float(self.learning_rate),
            "head_lr_multiplier": float(self.head_lr_multiplier),
            "weight_decay": float(self.weight_decay),
            "warmup_ratio": float(self.warmup_ratio),
            "lr_scheduler": self.lr_scheduler,
            "grad_accumulation_steps": int(self.grad_accumulation_steps),
            "grad_clip_norm": float(self.grad_clip_norm),
            "use_class_weights": bool(self.use_class_weights),
            "use_amp": bool(self.use_amp),
            "early_stopping_patience": int(self.early_stopping_patience),
            "early_stopping_min_delta": float(self.early_stopping_min_delta),
            "primary_metric": self.primary_metric,
            "random_seed": int(self.random_seed),
            "strip_html": bool(self.strip_html),
            "normalize_whitespace": bool(self.normalize_whitespace),
        }


@dataclass
class TransformerDataBundle:
    """Validated train/val/test Transformer datasets and provenance summary."""

    train_dataset: TransformerReviewDataset
    val_dataset: TransformerReviewDataset
    test_dataset: TransformerReviewDataset
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray
    expected_classes: tuple[int, ...]
    class_names: dict[int, str]
    data_source: str
    is_subsampled: bool
    strip_html: bool
    normalize_whitespace: bool
    validation_summary: dict[str, Any]


def load_authoritative_splits_for_transformers(
    data_config_path: str | Path = "configs/data_config.yaml",
    project_root: Path = PROJECT_ROOT,
    preferred_text_column: str = "Text",
    fallback_text_column: str = "cleaned_text",
    id_column: str = "Id",
    group_column: str = "text_group_id",
    label_column: str = "label",
    expected_classes: Sequence[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
    strip_html: bool = True,
    normalize_whitespace: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    random_seed: int = 42,
) -> TransformerDataBundle:
    """Load authoritative Phase 03 (raw Text) or Phase 04 splits and build Transformer datasets."""
    cfg_path = resolve_path(data_config_path, project_root)
    data_source = "phase03_splits"
    try:
        train_df, val_df, test_df = load_phase03_splits(config_path=cfg_path, project_root=project_root)
    except FileNotFoundError:
        train_df, val_df, test_df, _ = load_phase04_cleaned_splits(
            data_config_path=cfg_path, project_root=project_root
        )
        data_source = "phase04_cleaned_parquets"

    text_col = preferred_text_column if preferred_text_column in train_df.columns else fallback_text_column
    return prepare_transformer_bundle_from_dataframes(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        text_column=text_col,
        id_column=id_column,
        group_column=group_column,
        label_column=label_column,
        expected_classes=expected_classes,
        class_names=class_names,
        strip_html=strip_html,
        normalize_whitespace=normalize_whitespace,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        max_test_samples=max_test_samples,
        random_seed=random_seed,
        data_source=data_source,
    )


def prepare_transformer_bundle_from_dataframes(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_column: str = "Text",
    id_column: str = "Id",
    group_column: str = "text_group_id",
    label_column: str = "label",
    expected_classes: Sequence[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
    strip_html: bool = True,
    normalize_whitespace: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    random_seed: int = 42,
    data_source: str = "dataframes",
) -> TransformerDataBundle:
    """Validate splits, optionally apply deterministic stratified caps, and prepare texts."""
    val_check = validate_dl_split_dataframes(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        text_column=text_column,
        label_column=label_column,
        id_column=id_column,
        group_column=group_column,
        expected_classes=expected_classes,
    )

    source_sizes = {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))}
    is_subsampled = any(
        cap is not None and len(df) > cap
        for cap, df in ((max_train_samples, train_df), (max_val_samples, val_df), (max_test_samples, test_df))
    )

    tr_df = stratified_subsample_dataframe(train_df, max_train_samples, label_column, random_seed)
    va_df = stratified_subsample_dataframe(val_df, max_val_samples, label_column, random_seed + 1)
    te_df = stratified_subsample_dataframe(test_df, max_test_samples, label_column, random_seed + 2)

    tr_texts = [prepare_transformer_text(t, strip_html, normalize_whitespace) for t in tr_df[text_column].tolist()]
    va_texts = [prepare_transformer_text(t, strip_html, normalize_whitespace) for t in va_df[text_column].tolist()]
    te_texts = [prepare_transformer_text(t, strip_html, normalize_whitespace) for t in te_df[text_column].tolist()]

    y_train = tr_df[label_column].to_numpy(dtype=np.int64)
    y_val = va_df[label_column].to_numpy(dtype=np.int64)
    y_test = te_df[label_column].to_numpy(dtype=np.int64)

    tr_ids = tr_df[id_column].to_numpy() if id_column in tr_df.columns else np.arange(len(tr_df))
    va_ids = va_df[id_column].to_numpy() if id_column in va_df.columns else np.arange(len(va_df))
    te_ids = te_df[id_column].to_numpy() if id_column in te_df.columns else np.arange(len(te_df))

    resolved_names = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
    exp_cls = tuple(int(c) for c in expected_classes)

    summary = {
        "status": "PASSED",
        "data_source": data_source,
        "text_column_used": text_column,
        "is_subsampled": bool(is_subsampled),
        "source_split_sizes": source_sizes,
        "effective_split_sizes": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "source_split_validation": val_check,
    }

    return TransformerDataBundle(
        train_dataset=TransformerReviewDataset(tr_texts, y_train, tr_ids),
        val_dataset=TransformerReviewDataset(va_texts, y_val, va_ids),
        test_dataset=TransformerReviewDataset(te_texts, y_test, te_ids),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        train_ids=tr_ids,
        val_ids=va_ids,
        test_ids=te_ids,
        expected_classes=exp_cls,
        class_names=resolved_names,
        data_source=data_source,
        is_subsampled=is_subsampled,
        strip_html=strip_html,
        normalize_whitespace=normalize_whitespace,
        validation_summary=summary,
    )


def _resolve_base_encoder_and_layers(model: nn.Module) -> tuple[nn.Module | None, nn.ModuleList | None]:
    """Locate the base Transformer encoder module and its stacked layer ModuleList."""
    prefix = getattr(model, "base_model_prefix", None)
    base = getattr(model, prefix, None) if prefix else None
    if base is None:
        for cand in ("distilbert", "bert", "roberta", "albert", "electra", "deberta", "model"):
            if hasattr(model, cand):
                base = getattr(model, cand)
                break
    if base is None:
        return None, None

    # Common Hugging Face encoder layer container paths
    for attr_chain in (("transformer", "layer"), ("encoder", "layer"), ("encoder", "layers"), ("layers",)):
        curr: Any = base
        ok = True
        for attr in attr_chain:
            if hasattr(curr, attr):
                curr = getattr(curr, attr)
            else:
                ok = False
                break
        if ok and isinstance(curr, nn.ModuleList):
            return base, curr
    return base, None


def apply_finetuning_strategy(
    model: nn.Module,
    strategy: str = "full_finetune",
    unfreeze_last_k_layers: int = 0,
) -> dict[str, Any]:
    """Configure parameter ``requires_grad`` flags according to ``strategy``."""
    if strategy not in SUPPORTED_FINETUNE_STRATEGIES:
        raise ValueError(f"Unsupported strategy {strategy!r}.")

    # Default: enable gradients everywhere first
    for p in model.parameters():
        p.requires_grad = True

    base, layers = _resolve_base_encoder_and_layers(model)
    total_encoder_layers = len(layers) if layers is not None else 0
    unfrozen_layer_indices: list[int] = []

    if strategy == "frozen_encoder":
        if base is None:
            raise ValueError(f"Cannot apply 'frozen_encoder': unable to locate base encoder on {type(model).__name__}.")
        for p in base.parameters():
            p.requires_grad = False
    elif strategy == "partial_last_k":
        if base is None or layers is None or len(layers) == 0:
            raise ValueError(
                f"Cannot apply 'partial_last_k': unable to locate encoder layer list on {type(model).__name__}."
            )
        for p in base.parameters():
            p.requires_grad = False
        k = min(int(unfreeze_last_k_layers), len(layers))
        start_idx = len(layers) - k
        for idx in range(start_idx, len(layers)):
            unfrozen_layer_indices.append(idx)
            for p in layers[idx].parameters():
                p.requires_grad = True
    else:
        unfrozen_layer_indices = list(range(total_encoder_layers))

    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if trainable_params == 0:
        raise RuntimeError(f"Strategy {strategy!r} resulted in 0 trainable parameters!")

    return {
        "strategy": strategy,
        "total_encoder_layers": int(total_encoder_layers),
        "unfrozen_encoder_layers": unfrozen_layer_indices,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": total_params - trainable_params,
        "trainable_pct": round((trainable_params / max(total_params, 1)) * 100.0, 4),
    }


def build_optimizer_and_scheduler(
    model: nn.Module,
    learning_rate: float,
    head_lr_multiplier: float,
    weight_decay: float,
    total_update_steps: int,
    warmup_ratio: float = 0.06,
    scheduler_type: str = "linear",
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """Build AdamW with discriminative head LR + weight-decay exclusions and warmup schedule."""
    base, _ = _resolve_base_encoder_and_layers(model)
    base_param_ids = {id(p) for p in base.parameters()} if base is not None else set()
    no_decay_tokens = ("bias", "LayerNorm.weight", "layer_norm.weight", "layernorm.weight")

    encoder_decay: list[nn.Parameter] = []
    encoder_no_decay: list[nn.Parameter] = []
    head_decay: list[nn.Parameter] = []
    head_no_decay: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = any(tok in name for tok in no_decay_tokens)
        is_encoder = id(param) in base_param_ids
        if is_encoder:
            (encoder_no_decay if is_no_decay else encoder_decay).append(param)
        else:
            (head_no_decay if is_no_decay else head_decay).append(param)

    head_lr = float(learning_rate) * float(head_lr_multiplier)
    param_groups = [
        {"params": encoder_decay, "lr": float(learning_rate), "weight_decay": float(weight_decay)},
        {"params": encoder_no_decay, "lr": float(learning_rate), "weight_decay": 0.0},
        {"params": head_decay, "lr": head_lr, "weight_decay": float(weight_decay)},
        {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
    ]
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    optimizer = torch.optim.AdamW(param_groups)

    total_steps = max(int(total_update_steps), 1)
    warmup_steps = int(round(total_steps * float(warmup_ratio)))

    def _lr_lambda(current_step: int) -> float:
        if scheduler_type == "constant":
            if warmup_steps > 0 and current_step < warmup_steps:
                return float(current_step + 1) / float(max(1, warmup_steps))
            return 1.0
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        if scheduler_type == "cosine":
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    return optimizer, scheduler


def load_pretrained_tokenizer_and_model(
    model_name_or_path: str | Path,
    num_classes: int = 3,
    class_names: Mapping[int, str] | None = None,
    local_files_only: bool = False,
) -> tuple[Any, nn.Module]:
    """Load Hugging Face ``AutoTokenizer`` and ``AutoModelForSequenceClassification``."""
    names = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
    id2label = {int(k): v for k, v in sorted(names.items())}
    label2id = {v: int(k) for k, v in id2label.items()}

    src = str(model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    config = AutoConfig.from_pretrained(
        src,
        num_labels=int(num_classes),
        id2label=id2label,
        label2id=label2id,
        local_files_only=local_files_only,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        src,
        config=config,
        ignore_mismatched_sizes=True,
        local_files_only=local_files_only,
    )
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    return tokenizer, model


@torch.no_grad()
def evaluate_transformer_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    expected_classes: Sequence[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
) -> tuple[float, dict[str, Any], np.ndarray, np.ndarray, float]:
    """Evaluate a Hugging Face sequence classifier on ``loader``."""
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    t0 = time.perf_counter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        loss = criterion(logits, targets)
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)

        bs = int(targets.size(0))
        total_loss += float(loss.item()) * bs
        total_examples += bs
        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    pred_sec = float(time.perf_counter() - t0)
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
    metrics["predict_time_sec"] = round(pred_sec, 6)
    return float(avg_loss), metrics, y_pred, prob_matrix, pred_sec


@dataclass
class TransformerRunResult:
    """Complete result of one Transformer experiment (Phase 07 or Phase 08)."""

    spec: TransformerExperimentSpec
    strategy_info: dict[str, Any]
    best_epoch: int
    epochs_ran: int
    early_stopped: bool
    history: list[dict[str, Any]]
    val_metrics: dict[str, Any]
    y_val_pred: np.ndarray
    val_probabilities: np.ndarray
    train_time_sec: float
    val_predict_time_sec: float
    device_used: str
    amp_enabled: bool
    best_state_dict: dict[str, torch.Tensor]
    tokenizer: Any
    model_config: Any

    def to_experiment_record(self, data_scope: str) -> dict[str, Any]:
        m = self.val_metrics
        per_cls = m.get("per_class", {})
        return {
            "experiment_id": self.spec.experiment_id,
            "display_name": self.spec.display_name,
            "pretrained_model": self.spec.pretrained_model_name,
            "strategy": self.spec.strategy,
            "unfreeze_last_k_layers": self.spec.unfreeze_last_k_layers,
            "use_class_weights": self.spec.use_class_weights,
            "lr_scheduler": self.spec.lr_scheduler,
            "learning_rate": self.spec.learning_rate,
            "head_lr_multiplier": self.spec.head_lr_multiplier,
            "grad_accumulation_steps": self.spec.grad_accumulation_steps,
            "data_scope": data_scope,
            "seed": self.spec.random_seed,
            "total_parameters": self.strategy_info["total_parameters"],
            "trainable_parameters": self.strategy_info["trainable_parameters"],
            "trainable_pct": self.strategy_info["trainable_pct"],
            "best_epoch": self.best_epoch,
            "epochs_ran": self.epochs_ran,
            "early_stopped": self.early_stopped,
            "val_f1_macro": float(m["f1_macro"]),
            "val_f1_weighted": float(m["f1_weighted"]),
            "val_accuracy": float(m["accuracy"]),
            "val_precision_macro": float(m["precision_macro"]),
            "val_recall_macro": float(m["recall_macro"]),
            "val_loss": float(m.get("loss", 0.0)),
            "f1_negative": float(per_cls.get("Negative", {}).get("f1_score", 0.0)),
            "f1_neutral": float(per_cls.get("Neutral", {}).get("f1_score", 0.0)),
            "f1_positive": float(per_cls.get("Positive", {}).get("f1_score", 0.0)),
            "train_time_sec": round(float(self.train_time_sec), 4),
            "val_predict_time_sec": round(float(self.val_predict_time_sec), 4),
            "device": self.device_used,
            "status": "COMPLETED",
        }


def train_transformer_experiment(
    spec: TransformerExperimentSpec,
    bundle: TransformerDataBundle,
    device_preference: str = "auto",
    local_files_only: bool = False,
) -> TransformerRunResult:
    """Train and validate a single Transformer experiment strictly on train/val splits."""
    spec.validate()
    set_deterministic_seed(spec.random_seed)
    device = select_device(device_preference)

    tokenizer, model = load_pretrained_tokenizer_and_model(
        model_name_or_path=spec.pretrained_model_name,
        num_classes=len(bundle.expected_classes),
        class_names=bundle.class_names,
        local_files_only=local_files_only,
    )
    strategy_info = apply_finetuning_strategy(
        model=model,
        strategy=spec.strategy,
        unfreeze_last_k_layers=spec.unfreeze_last_k_layers,
    )
    model = model.to(device)

    collator = DynamicPaddingCollator(tokenizer=tokenizer, max_seq_len=spec.max_seq_len)
    gen = torch.Generator()
    gen.manual_seed(int(spec.random_seed))

    train_loader = DataLoader(
        bundle.train_dataset,
        batch_size=int(spec.batch_size),
        shuffle=True,
        collate_fn=collator,
        generator=gen,
    )
    val_loader = DataLoader(
        bundle.val_dataset,
        batch_size=int(spec.eval_batch_size),
        shuffle=False,
        collate_fn=collator,
    )

    if spec.use_class_weights:
        cw = compute_balanced_class_weights(bundle.y_train, bundle.expected_classes).to(device)
        criterion: nn.Module = nn.CrossEntropyLoss(weight=cw)
    else:
        criterion = nn.CrossEntropyLoss()

    steps_per_epoch = max(1, math.ceil(len(train_loader) / int(spec.grad_accumulation_steps)))
    total_update_steps = steps_per_epoch * int(spec.epochs)
    optimizer, scheduler = build_optimizer_and_scheduler(
        model=model,
        learning_rate=spec.learning_rate,
        head_lr_multiplier=spec.head_lr_multiplier,
        weight_decay=spec.weight_decay,
        total_update_steps=total_update_steps,
        warmup_ratio=spec.warmup_ratio,
        scheduler_type=spec.lr_scheduler,
    )

    # Enable AMP strictly on CUDA when requested (avoid unsupported/unstable float16 GradScaler on CPU/MPS)
    amp_enabled = bool(spec.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_epoch = 1
    best_state: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_metrics: dict[str, Any] = {}
    best_y_val_pred = np.array([], dtype=np.int64)
    best_val_probs = np.array([], dtype=np.float64)
    best_val_pred_t = 0.0
    no_improve = 0
    early_stopped = False

    train_t0 = time.perf_counter()
    for epoch in range(1, int(spec.epochs) + 1):
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)

            if amp_enabled and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                    raw_loss = criterion(logits, targets)
                    loss = raw_loss / float(spec.grad_accumulation_steps)
                scaler.scale(loss).backward()
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                raw_loss = criterion(logits, targets)
                loss = raw_loss / float(spec.grad_accumulation_steps)
                loss.backward()

            bs = int(targets.size(0))
            running_loss += float(raw_loss.item()) * bs
            running_correct += int((logits.argmax(dim=-1) == targets).sum().item())
            running_total += bs

            is_update = (step_idx % int(spec.grad_accumulation_steps) == 0) or (step_idx == len(train_loader))
            if is_update:
                if amp_enabled and scaler is not None:
                    if spec.grad_clip_norm > 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], float(spec.grad_clip_norm)
                        )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if spec.grad_clip_norm > 0:
                        nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], float(spec.grad_clip_norm)
                        )
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)

        val_loss, val_metrics, y_val_pred, val_probs, val_pred_t = evaluate_transformer_loader(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            expected_classes=bundle.expected_classes,
            class_names=bundle.class_names,
        )
        ep_sec = float(time.perf_counter() - ep_t0)
        val_primary = float(val_metrics[spec.primary_metric])

        logger.info(
            "[%s] Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_%s=%.4f | val_acc=%.4f | %.1fs",
            spec.experiment_id,
            epoch,
            spec.epochs,
            train_loss,
            val_loss,
            spec.primary_metric,
            val_primary,
            val_metrics["accuracy"],
            ep_sec,
        )

        history.append(
            {
                "epoch": int(epoch),
                "train_loss": round(float(train_loss), 6),
                "train_accuracy": round(float(train_acc), 6),
                "val_loss": round(float(val_loss), 6),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_f1_macro": float(val_metrics["f1_macro"]),
                "val_f1_weighted": float(val_metrics["f1_weighted"]),
                "lr_end_of_epoch": float(optimizer.param_groups[0]["lr"]),
                "epoch_time_sec": round(ep_sec, 4),
            }
        )

        if val_primary > best_score + float(spec.early_stopping_min_delta) or epoch == 1:
            if val_primary > best_score:
                best_score = val_primary
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_metrics = val_metrics
                best_y_val_pred = y_val_pred
                best_val_probs = val_probs
                best_val_pred_t = val_pred_t
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= int(spec.early_stopping_patience):
                early_stopped = True
                break

    total_train_sec = float(time.perf_counter() - train_t0)
    saved_cfg = copy.deepcopy(model.config)
    del model
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    return TransformerRunResult(
        spec=spec,
        strategy_info=strategy_info,
        best_epoch=best_epoch,
        epochs_ran=len(history),
        early_stopped=early_stopped,
        history=history,
        val_metrics=best_val_metrics,
        y_val_pred=best_y_val_pred,
        val_probabilities=best_val_probs,
        train_time_sec=total_train_sec,
        val_predict_time_sec=best_val_pred_t,
        device_used=str(device),
        amp_enabled=amp_enabled,
        best_state_dict=best_state,
        tokenizer=tokenizer,
        model_config=saved_cfg,
    )


def evaluate_transformer_result_on_test(
    run_result: TransformerRunResult,
    bundle: TransformerDataBundle,
    device_preference: str = "auto",
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate a selected TransformerRunResult ONCE on the held-out test split."""
    device = select_device(device_preference)
    model = AutoModelForSequenceClassification.from_config(run_result.model_config)
    model.load_state_dict(run_result.best_state_dict)
    model = model.to(device)

    collator = DynamicPaddingCollator(tokenizer=run_result.tokenizer, max_seq_len=run_result.spec.max_seq_len)
    test_loader = DataLoader(
        bundle.test_dataset,
        batch_size=int(run_result.spec.eval_batch_size),
        shuffle=False,
        collate_fn=collator,
    )

    if run_result.spec.use_class_weights:
        cw = compute_balanced_class_weights(bundle.y_train, bundle.expected_classes).to(device)
        criterion: nn.Module = nn.CrossEntropyLoss(weight=cw)
    else:
        criterion = nn.CrossEntropyLoss()

    _, test_metrics, y_test_pred, test_probs, _ = evaluate_transformer_loader(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        expected_classes=bundle.expected_classes,
        class_names=bundle.class_names,
    )
    del model
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    return test_metrics, y_test_pred, test_probs


def select_best_transformer_run(
    runs: Sequence[TransformerRunResult],
    primary_metric: str = "f1_macro",
) -> TransformerRunResult:
    """Deterministically select the best Transformer run strictly on validation metrics."""
    if not runs:
        raise ValueError("Cannot select best Transformer run from an empty sequence.")
    if primary_metric not in SUPPORTED_SELECTION_METRICS:
        raise ValueError(f"Unsupported primary_metric {primary_metric!r}.")

    ranked = sorted(
        runs,
        key=lambda r: (
            -float(r.val_metrics[primary_metric]),
            -float(r.val_metrics["f1_weighted"]),
            -float(r.val_metrics["accuracy"]),
            int(r.strategy_info["trainable_parameters"]),
            str(r.spec.experiment_id),
        ),
    )
    return ranked[0]


def save_transformer_artifacts(
    run_result: TransformerRunResult,
    bundle: TransformerDataBundle,
    artifacts_dir: str | Path,
    phase_label: str,
    test_metrics: Mapping[str, Any] | None = None,
    y_test_pred: np.ndarray | None = None,
    test_probabilities: np.ndarray | None = None,
    project_root: Path = PROJECT_ROOT,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Save reloadable Hugging Face checkpoint, tokenizer, metadata, and prediction arrays."""
    out_dir = resolve_path(artifacts_dir, project_root)
    ckpt_dir = out_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForSequenceClassification.from_config(run_result.model_config)
    model.load_state_dict(run_result.best_state_dict)
    model.save_pretrained(ckpt_dir)
    run_result.tokenizer.save_pretrained(ckpt_dir)

    val_pred_path = out_dir / "val_predictions.npy"
    val_prob_path = out_dir / "val_probabilities.npy"
    val_ids_path = out_dir / "val_ids.npy"
    np.save(val_pred_path, np.asarray(run_result.y_val_pred, dtype=np.int64))
    np.save(val_prob_path, np.asarray(run_result.val_probabilities, dtype=np.float32))
    np.save(val_ids_path, np.asarray(bundle.val_ids))

    saved_paths: dict[str, Path] = {
        "checkpoint_dir": ckpt_dir,
        "val_predictions": val_pred_path,
        "val_probabilities": val_prob_path,
        "val_ids": val_ids_path,
    }

    if y_test_pred is not None:
        test_pred_path = out_dir / "test_predictions.npy"
        test_ids_path = out_dir / "test_ids.npy"
        np.save(test_pred_path, np.asarray(y_test_pred, dtype=np.int64))
        np.save(test_ids_path, np.asarray(bundle.test_ids))
        saved_paths["test_predictions"] = test_pred_path
        saved_paths["test_ids"] = test_ids_path
    if test_probabilities is not None:
        test_prob_path = out_dir / "test_probabilities.npy"
        np.save(test_prob_path, np.asarray(test_probabilities, dtype=np.float32))
        saved_paths["test_probabilities"] = test_prob_path

    ckpt_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file())
    data_scope = "controlled_sample" if bundle.is_subsampled else "full_dataset"
    error_analysis = summarize_error_patterns(
        y_true=bundle.y_val,
        y_pred=run_result.y_val_pred,
        expected_classes=bundle.expected_classes,
        class_names=bundle.class_names,
    )

    metadata: dict[str, Any] = {
        "phase": phase_label,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": run_result.spec.experiment_id,
        "display_name": run_result.spec.display_name,
        "pretrained_model_name": run_result.spec.pretrained_model_name,
        "strategy_info": run_result.strategy_info,
        "spec": run_result.spec.to_dict(),
        "data_scope": data_scope,
        "is_subsampled": bool(bundle.is_subsampled),
        "effective_split_sizes": bundle.validation_summary["effective_split_sizes"],
        "preprocessing": {
            "strip_html": bool(bundle.strip_html),
            "normalize_whitespace": bool(bundle.normalize_whitespace),
            "max_seq_len": int(run_result.spec.max_seq_len),
        },
        "class_labels": list(bundle.expected_classes),
        "class_names": {str(k): v for k, v in bundle.class_names.items()},
        "best_epoch": int(run_result.best_epoch),
        "epochs_ran": int(run_result.epochs_ran),
        "early_stopped": bool(run_result.early_stopped),
        "history": list(run_result.history),
        "validation_metrics": {
            k: v for k, v in run_result.val_metrics.items() if k != "classification_report_text"
        },
        "test_metrics": (
            {k: v for k, v in test_metrics.items() if k != "classification_report_text"}
            if test_metrics is not None
            else None
        ),
        "validation_error_analysis": error_analysis,
        "training_info": {
            "device_used": run_result.device_used,
            "amp_enabled": run_result.amp_enabled,
            "train_time_sec": round(float(run_result.train_time_sec), 4),
            "val_predict_time_sec": round(float(run_result.val_predict_time_sec), 4),
            "checkpoint_size_bytes": int(ckpt_bytes),
            "checkpoint_size_mb": round(ckpt_bytes / (1024.0 * 1024.0), 2),
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "numpy_version": np.__version__,
        },
    }

    meta_path = out_dir / "transformer_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    saved_paths["metadata"] = meta_path
    return saved_paths, metadata


class TransformerSentimentPredictor:
    """Standalone reloadable inference interface for saved Phase 07/08 Transformer checkpoints."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        class_names: Mapping[int, str] | None = None,
        max_seq_len: int = 128,
        strip_html: bool = True,
        normalize_whitespace: bool = True,
        device: str | torch.device = "cpu",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.device = select_device(str(device)) if isinstance(device, str) else device
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.class_names = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
        self.max_seq_len = int(max_seq_len)
        self.strip_html = bool(strip_html)
        self.normalize_whitespace = bool(normalize_whitespace)
        self.metadata = dict(metadata or {})

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: str | Path,
        device: str = "cpu",
    ) -> "TransformerSentimentPredictor":
        """Reload fine-tuned Transformer checkpoint, tokenizer, and preprocessing rules from local disk."""
        base_dir = Path(artifacts_dir)
        ckpt_dir = base_dir / "checkpoint" if (base_dir / "checkpoint").exists() else base_dir
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Saved Transformer checkpoint directory not found: {ckpt_dir}")

        meta_path = base_dir / "transformer_metadata.json"
        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        class_names = {int(k): str(v) for k, v in meta.get("class_names", DEFAULT_CLASS_NAMES).items()}
        pre_cfg = meta.get("preprocessing", {})

        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir), local_files_only=True)

        return cls(
            model=model,
            tokenizer=tokenizer,
            class_names=class_names,
            max_seq_len=int(pre_cfg.get("max_seq_len", 128)),
            strip_html=bool(pre_cfg.get("strip_html", True)),
            normalize_whitespace=bool(pre_cfg.get("normalize_whitespace", True)),
            device=device,
            metadata=meta,
        )

    @torch.no_grad()
    def predict(self, texts: str | Sequence[str], batch_size: int = 64) -> dict[str, Any]:
        """Run single or batch sentiment prediction with consistent preprocessing."""
        if isinstance(texts, str):
            raw_list = [texts]
            single_input = True
        elif isinstance(texts, Sequence) and not isinstance(texts, (bytes, bytearray)):
            raw_list = list(texts)
            if not raw_list:
                raise ValueError("texts must contain at least one review string.")
            for idx, item in enumerate(raw_list):
                if not isinstance(item, str):
                    raise TypeError(f"Every item in texts must be str; index {idx} has type {type(item).__name__}.")
            single_input = False
        else:
            raise TypeError(f"texts must be str or Sequence[str], got {type(texts).__name__}.")

        prepared = [prepare_transformer_text(t, self.strip_html, self.normalize_whitespace) for t in raw_list]
        all_probs: list[np.ndarray] = []

        for start in range(0, len(prepared), max(1, int(batch_size))):
            chunk = prepared[start : start + max(1, int(batch_size))]
            enc = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_seq_len,
                return_attention_mask=True,
                return_tensors="pt",
            )
            logits = self.model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
            ).logits
            all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())

        probs = np.concatenate(all_probs, axis=0).astype(np.float64)
        pred_ids = np.argmax(probs, axis=-1).astype(np.int64)
        sorted_classes = sorted(self.class_names.keys())
        prob_dicts = [
            {self.class_names[c]: round(float(row[i]), 6) for i, c in enumerate(sorted_classes)}
            for row in probs
        ]
        pred_labels = [self.class_names.get(int(cid), f"Class_{int(cid)}") for cid in pred_ids.tolist()]

        return {
            "n_samples": len(raw_list),
            "single_input": single_input,
            "predictions": pred_ids.tolist(),
            "predicted_labels": pred_labels,
            "probabilities": prob_dicts,
            "probability_matrix": probs,
            "confidences": [round(float(row.max()), 6) for row in probs],
        }


def load_transformer_yaml(config_path: str | Path = DEFAULT_TRANSFORMER_CONFIG_PATH) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Transformer config file not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def generate_phase07_figures(
    run_result: TransformerRunResult,
    figures_dir: str | Path,
    curves_filename: str = "07_transformer_baseline_learning_curves.png",
    cm_filename: str = "07_transformer_baseline_confusion_matrix.png",
    class_names: Mapping[int, str] | None = None,
) -> dict[str, Path]:
    """Generate Phase 07 Transformer baseline learning curves and validation confusion matrix."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    p_curves = fig_dir / curves_filename
    epochs = [h["epoch"] for h in run_result.history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(epochs, [h["train_loss"] for h in run_result.history], "--o", label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in run_result.history], "-s", label="Validation Loss")
    axes[0].set_title("Loss per Epoch", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(epochs, [h["val_f1_macro"] for h in run_result.history], "-s", color="#1f77b4", label="Val Macro-F1")
    axes[1].plot(epochs, [h["val_accuracy"] for h in run_result.history], "--o", color="#ff7f0e", label="Val Accuracy")
    axes[1].set_title("Validation Metrics per Epoch", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    fig.suptitle(f"Phase 07 — {run_result.spec.display_name}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(p_curves, dpi=150, bbox_inches="tight")
    plt.close(fig)

    p_cm = fig_dir / cm_filename
    cm = np.asarray(run_result.val_metrics["confusion_matrix"], dtype=np.int64)
    names_map = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
    names = [names_map[k] for k in sorted(names_map.keys())]
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = (cm / row_sums) * 100.0
    annot = np.array([[f"{cm_norm[i, j]:.1f}%\n({cm[i, j]:,})" for j in range(cm.shape[1])] for i in range(cm.shape[0])])
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0.0, vmax=100.0, xticklabels=names, yticklabels=names, cbar=False, ax=ax)
    ax.set_title(
        f"Phase 07 Validation Confusion Matrix\n{run_result.spec.display_name} (Macro-F1={run_result.val_metrics['f1_macro']:.4f})",
        fontweight="bold",
    )
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("True Class", fontweight="bold")
    fig.tight_layout()
    fig.savefig(p_cm, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"learning_curves": p_curves, "confusion_matrix": p_cm}


def generate_phase08_figures(
    experiments_df: pd.DataFrame,
    winner: TransformerRunResult,
    figures_dir: str | Path,
    comparison_filename: str = "08_finetuning_strategy_comparison.png",
    cm_filename: str = "08_best_finetuned_confusion_matrix.png",
    class_names: Mapping[int, str] | None = None,
) -> dict[str, Path]:
    """Generate Phase 08 strategy comparison chart (including Phase 07 baseline if present) and confusion matrix."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    p_comp = fig_dir / comparison_filename
    plot_df = experiments_df.sort_values("val_f1_macro", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(plot_df))
    bh = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(13.5, max(4.8, 0.95 * len(plot_df) + 1.6)), sharey=True)

    b1 = axes[0].barh(y_pos + bh, plot_df["val_f1_macro"], height=bh, label="Val Macro-F1 (Primary)", color="#1f77b4")
    b2 = axes[0].barh(y_pos, plot_df["f1_neutral"], height=bh, label="Val Neutral F1", color="#7570b3")
    b3 = axes[0].barh(y_pos - bh, plot_df["val_accuracy"], height=bh, label="Val Accuracy", color="#ff7f0e")
    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            axes[0].text(min(w + 0.008, 0.99), bar.get_y() + bar.get_height() / 2.0, f"{w:.4f}", va="center", fontsize=8)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df["experiment_id"], fontsize=9)
    axes[0].set_xlim(0.0, 1.08)
    axes[0].set_xlabel("Validation Score", fontweight="bold")
    axes[0].set_title("Validation Macro-F1, Neutral F1 & Accuracy", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5)

    bars_t = axes[1].barh(y_pos, plot_df["train_time_sec"], height=0.45, color="#2ca02c")
    max_t = max(float(plot_df["train_time_sec"].max()), 0.01)
    axes[1].set_xlim(0.0, max_t * 1.28)
    for bar, (_, row) in zip(bars_t, plot_df.iterrows()):
        w = bar.get_width()
        axes[1].text(
            w + max_t * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{w:.1f}s ({row['trainable_pct']:.1f}% params)",
            va="center",
            fontsize=8,
        )
    axes[1].set_xlabel("Training Time (s) & Trainable Parameter Share", fontweight="bold")
    axes[1].set_title("Compute Cost vs. Parameter Efficiency", fontweight="bold")
    fig.suptitle("Phase 08 — Transformer Fine-Tuning Strategy Comparison", fontweight="bold")
    fig.tight_layout()
    fig.savefig(p_comp, dpi=150, bbox_inches="tight")
    plt.close(fig)

    p_cm = fig_dir / cm_filename
    cm = np.asarray(winner.val_metrics["confusion_matrix"], dtype=np.int64)
    names_map = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
    names = [names_map[k] for k in sorted(names_map.keys())]
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = (cm / row_sums) * 100.0
    annot = np.array([[f"{cm_norm[i, j]:.1f}%\n({cm[i, j]:,})" for j in range(cm.shape[1])] for i in range(cm.shape[0])])
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Purples", vmin=0.0, vmax=100.0, xticklabels=names, yticklabels=names, cbar=False, ax=ax)
    ax.set_title(
        f"Phase 08 Selected Strategy: {winner.spec.experiment_id}\nVal Macro-F1 = {winner.val_metrics['f1_macro']:.4f}",
        fontweight="bold",
    )
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("True Class", fontweight="bold")
    fig.tight_layout()
    fig.savefig(p_cm, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"strategy_comparison": p_comp, "confusion_matrix": p_cm}


def run_phase07_baseline(
    config_path: str | Path = DEFAULT_TRANSFORMER_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
    bundle: TransformerDataBundle | None = None,
    spec_override: TransformerExperimentSpec | None = None,
    device_override: str | None = None,
    local_files_only: bool = False,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute Phase 07 Transformer Baseline experiment end-to-end."""
    t0 = time.perf_counter()
    rss_start = _current_process_rss_mb()
    raw_yaml = load_transformer_yaml(config_path)
    common = raw_yaml.get("transformer_common", {})
    p07 = raw_yaml.get("phase07", {})

    seed = int(common.get("random_seed", 42))
    device_pref = device_override or str(common.get("device", "auto"))
    class_names = {int(k): str(v) for k, v in (common.get("class_names") or DEFAULT_CLASS_NAMES).items()}
    expected_classes = tuple(int(c) for c in common.get("expected_classes", [0, 1, 2]))

    if bundle is None:
        bundle = load_authoritative_splits_for_transformers(
            data_config_path=common.get("data_config_path", "configs/data_config.yaml"),
            project_root=project_root,
            preferred_text_column=str(common.get("text_column", "Text")),
            fallback_text_column=str(common.get("fallback_text_column", "cleaned_text")),
            id_column=str(common.get("id_column", "Id")),
            group_column=str(common.get("group_column", "text_group_id")),
            label_column=str(common.get("label_column", "label")),
            expected_classes=expected_classes,
            class_names=class_names,
            strip_html=bool(common.get("strip_html", True)),
            normalize_whitespace=bool(common.get("normalize_whitespace", True)),
            max_train_samples=p07.get("max_train_samples"),
            max_val_samples=p07.get("max_val_samples"),
            max_test_samples=p07.get("max_test_samples"),
            random_seed=seed,
        )

    spec = spec_override or TransformerExperimentSpec(
        experiment_id=str(p07.get("experiment_id", "p07_distilbert_baseline")),
        display_name=str(p07.get("display_name", "DistilBERT Baseline")),
        pretrained_model_name=str(p07.get("pretrained_model_name", common.get("pretrained_model_name", "distilbert-base-uncased"))),
        strategy="full_finetune",
        max_seq_len=int(p07.get("max_seq_len", 128)),
        batch_size=int(p07.get("batch_size", 32)),
        eval_batch_size=int(p07.get("eval_batch_size", 64)),
        epochs=int(p07.get("epochs", 2)),
        learning_rate=float(p07.get("learning_rate", 3e-5)),
        head_lr_multiplier=1.0,
        weight_decay=float(p07.get("weight_decay", 0.01)),
        warmup_ratio=float(p07.get("warmup_ratio", 0.06)),
        lr_scheduler=str(p07.get("lr_scheduler", "linear")),
        grad_accumulation_steps=int(p07.get("grad_accumulation_steps", 1)),
        grad_clip_norm=float(p07.get("grad_clip_norm", 1.0)),
        use_class_weights=bool(p07.get("use_class_weights", False)),
        use_amp=bool(p07.get("use_amp", False)),
        early_stopping_patience=int(p07.get("early_stopping_patience", 2)),
        early_stopping_min_delta=float(p07.get("early_stopping_min_delta", 5e-4)),
        primary_metric=str(p07.get("primary_metric", "f1_macro")),
        random_seed=seed,
        strip_html=bundle.strip_html,
        normalize_whitespace=bundle.normalize_whitespace,
    )

    run_res = train_transformer_experiment(
        spec=spec,
        bundle=bundle,
        device_preference=device_pref,
        local_files_only=local_files_only,
    )

    test_metrics: dict[str, Any] | None = None
    y_test_pred: np.ndarray | None = None
    test_probs: np.ndarray | None = None
    if bool(p07.get("evaluate_on_test", True)):
        test_metrics, y_test_pred, test_probs = evaluate_transformer_result_on_test(
            run_result=run_res,
            bundle=bundle,
            device_preference=device_pref,
        )

    data_scope = "controlled_sample" if bundle.is_subsampled else "full_dataset"
    total_sec = float(time.perf_counter() - t0)
    rss_end = _current_process_rss_mb()

    output_paths: dict[str, Path] = {}
    metadata: dict[str, Any] = {}
    if save_outputs:
        art_paths, metadata = save_transformer_artifacts(
            run_result=run_res,
            bundle=bundle,
            artifacts_dir=str(p07.get("artifacts_dir", "reports/models/phase07")),
            phase_label="Phase 07 — Transformer Baseline",
            test_metrics=test_metrics,
            y_test_pred=y_test_pred,
            test_probabilities=test_probs,
            project_root=project_root,
        )
        output_paths.update(art_paths)

        fig_paths = generate_phase07_figures(
            run_result=run_res,
            figures_dir=resolve_path(str(p07.get("figures_dir", "reports/figures")), project_root),
            curves_filename=str(p07.get("learning_curves_chart_filename", "07_transformer_baseline_learning_curves.png")),
            cm_filename=str(p07.get("confusion_matrix_chart_filename", "07_transformer_baseline_confusion_matrix.png")),
            class_names=class_names,
        )
        output_paths.update({f"figure_{k}": v for k, v in fig_paths.items()})

    summary = {
        "phase": "Phase 07 — Transformer Baseline",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_scope": data_scope,
        "is_subsampled": bool(bundle.is_subsampled),
        "test_used_for_tuning_or_selection": False,
        "data_validation": bundle.validation_summary,
        "experiment": run_res.to_experiment_record(data_scope=data_scope),
        "history": run_res.history,
        "validation_metrics": {k: v for k, v in run_res.val_metrics.items() if k != "classification_report_text"},
        "test_metrics": (
            {k: v for k, v in test_metrics.items() if k != "classification_report_text"}
            if test_metrics is not None
            else None
        ),
        "runtime_and_memory": {
            "total_pipeline_time_sec": round(total_sec, 4),
            "rss_start_mb": rss_start,
            "rss_end_mb": rss_end,
        },
    }

    if save_outputs:
        metrics_dir = resolve_path(str(p07.get("metrics_dir", "reports/metrics")), project_root)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        sum_path = metrics_dir / str(p07.get("summary_json_filename", "phase07_transformer_baseline_summary.json"))
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        output_paths["summary_json"] = sum_path

    return {
        "run_result": run_res,
        "bundle": bundle,
        "test_metrics": test_metrics,
        "y_test_pred": y_test_pred,
        "summary": summary,
        "metadata": metadata,
        "output_paths": output_paths,
    }


def run_phase08_finetuning(
    config_path: str | Path = DEFAULT_TRANSFORMER_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
    bundle: TransformerDataBundle | None = None,
    specs_override: Sequence[TransformerExperimentSpec] | None = None,
    device_override: str | None = None,
    local_files_only: bool = False,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute Phase 08 multi-strategy Transformer fine-tuning, compare with Phase 07, and persist winner."""
    t0 = time.perf_counter()
    rss_start = _current_process_rss_mb()
    raw_yaml = load_transformer_yaml(config_path)
    common = raw_yaml.get("transformer_common", {})
    p07_cfg = raw_yaml.get("phase07", {})
    p08 = raw_yaml.get("phase08", {})

    seed = int(common.get("random_seed", 42))
    device_pref = device_override or str(common.get("device", "auto"))
    primary_metric = str(p08.get("primary_metric", "f1_macro"))
    class_names = {int(k): str(v) for k, v in (common.get("class_names") or DEFAULT_CLASS_NAMES).items()}
    expected_classes = tuple(int(c) for c in common.get("expected_classes", [0, 1, 2]))

    if bundle is None:
        bundle = load_authoritative_splits_for_transformers(
            data_config_path=common.get("data_config_path", "configs/data_config.yaml"),
            project_root=project_root,
            preferred_text_column=str(common.get("text_column", "Text")),
            fallback_text_column=str(common.get("fallback_text_column", "cleaned_text")),
            id_column=str(common.get("id_column", "Id")),
            group_column=str(common.get("group_column", "text_group_id")),
            label_column=str(common.get("label_column", "label")),
            expected_classes=expected_classes,
            class_names=class_names,
            strip_html=bool(common.get("strip_html", True)),
            normalize_whitespace=bool(common.get("normalize_whitespace", True)),
            max_train_samples=p08.get("max_train_samples"),
            max_val_samples=p08.get("max_val_samples"),
            max_test_samples=p08.get("max_test_samples"),
            random_seed=seed,
        )

    if specs_override is not None:
        specs = list(specs_override)
    else:
        default_model = str(common.get("pretrained_model_name", "distilbert-base-uncased"))
        specs = []
        for item in p08.get("experiments", []):
            specs.append(
                TransformerExperimentSpec(
                    experiment_id=str(item["experiment_id"]),
                    display_name=str(item.get("display_name", item["experiment_id"])),
                    pretrained_model_name=str(item.get("pretrained_model_name", default_model)),
                    strategy=str(item["strategy"]),
                    unfreeze_last_k_layers=int(item.get("unfreeze_last_k_layers", 0)),
                    max_seq_len=int(item.get("max_seq_len", p08.get("max_seq_len", 128))),
                    batch_size=int(item.get("batch_size", p08.get("batch_size", 32))),
                    eval_batch_size=int(item.get("eval_batch_size", p08.get("eval_batch_size", 64))),
                    epochs=int(item.get("epochs", 2)),
                    learning_rate=float(item.get("learning_rate", 3e-5)),
                    head_lr_multiplier=float(item.get("head_lr_multiplier", 1.0)),
                    weight_decay=float(item.get("weight_decay", 0.01)),
                    warmup_ratio=float(item.get("warmup_ratio", 0.06)),
                    lr_scheduler=str(item.get("lr_scheduler", "cosine")),
                    grad_accumulation_steps=int(item.get("grad_accumulation_steps", 1)),
                    grad_clip_norm=float(item.get("grad_clip_norm", p08.get("grad_clip_norm", 1.0))),
                    use_class_weights=bool(item.get("use_class_weights", True)),
                    use_amp=bool(item.get("use_amp", p08.get("use_amp", False))),
                    early_stopping_patience=int(item.get("early_stopping_patience", p08.get("early_stopping_patience", 2))),
                    early_stopping_min_delta=float(item.get("early_stopping_min_delta", p08.get("early_stopping_min_delta", 5e-4))),
                    primary_metric=primary_metric,
                    random_seed=seed,
                    strip_html=bundle.strip_html,
                    normalize_whitespace=bundle.normalize_whitespace,
                )
            )

    runs: list[TransformerRunResult] = []
    for sp in specs:
        runs.append(
            train_transformer_experiment(
                spec=sp,
                bundle=bundle,
                device_preference=device_pref,
                local_files_only=local_files_only,
            )
        )

    winner = select_best_transformer_run(runs, primary_metric=primary_metric)
    data_scope = "controlled_sample" if bundle.is_subsampled else "full_dataset"

    records = [r.to_experiment_record(data_scope=data_scope) for r in runs]

    # Include Phase 07 baseline record in comparison table if saved on identical split size
    p07_summary_path = resolve_path(
        str(p07_cfg.get("metrics_dir", "reports/metrics")), project_root
    ) / str(p07_cfg.get("summary_json_filename", "phase07_transformer_baseline_summary.json"))
    phase07_comparison: dict[str, Any] = {"status": "PHASE07_SUMMARY_NOT_FOUND"}
    if p07_summary_path.exists():
        try:
            p07_sum = json.loads(p07_summary_path.read_text(encoding="utf-8"))
            p07_rec = p07_sum.get("experiment")
            p07_sizes = p07_sum.get("data_validation", {}).get("effective_split_sizes", {})
            cur_sizes = bundle.validation_summary["effective_split_sizes"]
            if isinstance(p07_rec, dict) and p07_sizes == cur_sizes:
                records.append(p07_rec)
                p07_f1 = float(p07_rec["val_f1_macro"])
                win_f1 = float(winner.val_metrics["f1_macro"])
                phase07_comparison = {
                    "status": "VERIFIED_EQUIVALENT_SPLIT",
                    "phase07_experiment_id": p07_rec["experiment_id"],
                    "phase07_val_f1_macro": p07_f1,
                    "phase08_winner_id": winner.spec.experiment_id,
                    "phase08_val_f1_macro": win_f1,
                    "delta_val_f1_macro": round(win_f1 - p07_f1, 6),
                    "improved_over_phase07": bool(win_f1 > p07_f1),
                }
            else:
                phase07_comparison = {
                    "status": "NON_EQUIVALENT_SPLIT_SIZES",
                    "phase07_sizes": p07_sizes,
                    "phase08_sizes": cur_sizes,
                }
        except Exception as exc:
            phase07_comparison = {"status": "INVALID_PHASE07_SUMMARY", "reason": str(exc)}

    experiments_df = pd.DataFrame(records).sort_values(
        by=["val_f1_macro", "val_f1_weighted", "val_accuracy", "trainable_parameters", "experiment_id"],
        ascending=[False, False, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    experiments_df.insert(0, "rank", np.arange(1, len(experiments_df) + 1, dtype=int))

    # Evaluate ONLY the validation-selected Phase 08 winner on the held-out test set
    test_metrics: dict[str, Any] | None = None
    y_test_pred: np.ndarray | None = None
    test_probs: np.ndarray | None = None
    if bool(p08.get("evaluate_winner_on_test", True)):
        test_metrics, y_test_pred, test_probs = evaluate_transformer_result_on_test(
            run_result=winner,
            bundle=bundle,
            device_preference=device_pref,
        )

    total_sec = float(time.perf_counter() - t0)
    rss_end = _current_process_rss_mb()

    output_paths: dict[str, Path] = {}
    metadata: dict[str, Any] = {}
    if save_outputs:
        art_paths, metadata = save_transformer_artifacts(
            run_result=winner,
            bundle=bundle,
            artifacts_dir=str(p08.get("artifacts_dir", "reports/models/phase08")),
            phase_label="Phase 08 — Advanced Transformer Fine-Tuning",
            test_metrics=test_metrics,
            y_test_pred=y_test_pred,
            test_probabilities=test_probs,
            project_root=project_root,
        )
        output_paths.update(art_paths)

        metrics_dir = resolve_path(str(p08.get("metrics_dir", "reports/metrics")), project_root)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        csv_path = metrics_dir / str(p08.get("experiments_csv_filename", "phase08_finetuning_experiments.csv"))
        experiments_df.to_csv(csv_path, index=False)
        output_paths["experiments_csv"] = csv_path

        fig_paths = generate_phase08_figures(
            experiments_df=experiments_df,
            winner=winner,
            figures_dir=resolve_path(str(p08.get("figures_dir", "reports/figures")), project_root),
            comparison_filename=str(p08.get("strategy_comparison_chart_filename", "08_finetuning_strategy_comparison.png")),
            cm_filename=str(p08.get("confusion_matrix_chart_filename", "08_best_finetuned_confusion_matrix.png")),
            class_names=class_names,
        )
        output_paths.update({f"figure_{k}": v for k, v in fig_paths.items()})

    summary = {
        "phase": "Phase 08 — Advanced Transformer Fine-Tuning",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_scope": data_scope,
        "is_subsampled": bool(bundle.is_subsampled),
        "primary_metric": primary_metric,
        "test_used_for_tuning_or_selection": False,
        "data_validation": bundle.validation_summary,
        "selected_winner": winner.to_experiment_record(data_scope=data_scope),
        "winner_test_metrics": (
            {k: v for k, v in test_metrics.items() if k != "classification_report_text"}
            if test_metrics is not None
            else None
        ),
        "phase07_comparison": phase07_comparison,
        "all_phase08_experiments": [
            {
                "record": r.to_experiment_record(data_scope=data_scope),
                "history": r.history,
            }
            for r in runs
        ],
        "runtime_and_memory": {
            "total_pipeline_time_sec": round(total_sec, 4),
            "rss_start_mb": rss_start,
            "rss_end_mb": rss_end,
        },
    }

    if save_outputs:
        metrics_dir = resolve_path(str(p08.get("metrics_dir", "reports/metrics")), project_root)
        sum_path = metrics_dir / str(p08.get("summary_json_filename", "phase08_transformer_finetuning_summary.json"))
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        output_paths["summary_json"] = sum_path

    return {
        "runs": runs,
        "winner": winner,
        "experiments_df": experiments_df,
        "bundle": bundle,
        "test_metrics": test_metrics,
        "y_test_pred": y_test_pred,
        "phase07_comparison": phase07_comparison,
        "summary": summary,
        "metadata": metadata,
        "output_paths": output_paths,
    }
