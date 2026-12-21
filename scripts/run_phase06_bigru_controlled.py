#!/usr/bin/env python3
"""Resumable Phase 06 Controlled Experiment Runner — BiGRU Only (30K Train Subset on CPU).

IMPORTANT SCIENTIFIC SCOPE NOTICE:
    This runner executes a *controlled experiment* on a deterministic, stratified
    30,000-review training subset drawn from the authoritative Phase 04 training
    split (397,918 rows), while evaluating on the *unchanged* full validation
    (85,268 rows) and held-out test (85,268 rows) splits.

    It is NOT a full-dataset (568,454-row) benchmark and is NOT directly
    apple-to-apple comparable to the full-dataset TextCNN, EmbeddingPoolingMLP,
    or Phase 05 LinearSVC benchmarks.

Safety & Isolation Guarantees:
    - Trains BiGRU (BiRNNSentimentClassifier) ONLY; never reruns TextCNN or MLP.
    - Never modifies Phases 00-05 artifacts or existing Phase 06 metrics/figures.
    - Persists all outputs into dedicated separate directories:
        * Gitignored model/checkpoint artifacts: reports/models/phase06_bigru_30k_cpu/
        * Experiment summary, CSVs & figures:    reports/experiments/phase06_bigru_30k_cpu/
    - Saves incremental per-epoch recoverable checkpoints (model, AdamW optimizer,
      RNG states, best_state_dict, history) so training resumes cleanly after a
      Colab disconnection.
    - Evaluates the unchanged held-out test set ONCE after best-epoch selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn

from src.data.loader import compute_file_sha256
from src.models.deep_learning import (
    DEFAULT_DL_CONFIG_PATH,
    DeepLearningPredictor,
    compute_balanced_class_weights,
    evaluate_dl_loader,
    load_dl_config,
    select_device,
    set_deterministic_seed,
)
from src.models.dl_architectures import build_dl_model, count_trainable_parameters
from src.models.dl_data import (
    create_dataloaders,
    estimate_dl_memory_mb,
    load_phase04_cleaned_splits,
    prepare_dl_data_bundle_from_dataframes,
)
from src.models.model_evaluation import summarize_error_patterns
from src.models.model_training import resolve_path
from src.models.traditional_ml import _current_process_rss_mb
from src.preprocessing.cleaning import TextCleaningConfig
from src.preprocessing.text_processor import load_phase04_config

logger = logging.getLogger(__name__)

EXPERIMENT_ID = "phase06_bigru_30k_cpu_controlled"
EXPERIMENT_LABEL = "30K_CPU_CONTROLLED_EXPERIMENT_NOT_FULL_DATASET_BENCHMARK"
DEFAULT_MODELS_DIR = "reports/models/phase06_bigru_30k_cpu"
DEFAULT_OUTPUT_DIR = "reports/experiments/phase06_bigru_30k_cpu"


def _class_distribution(y: np.ndarray, class_names: dict[int, str]) -> dict[str, Any]:
    y_arr = np.asarray(y, dtype=np.int64)
    total = int(len(y_arr))
    counts = {int(c): int((y_arr == c).sum()) for c in sorted(class_names.keys())}
    pcts = {
        class_names[c]: round((counts[c] / total) * 100.0, 4) if total else 0.0
        for c in sorted(class_names.keys())
    }
    return {
        "n_samples": total,
        "counts_by_id": {str(k): v for k, v in counts.items()},
        "counts_by_name": {class_names[k]: v for k, v in counts.items()},
        "percentages": pcts,
    }


def _save_resume_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    best_score: float,
    best_epoch: int,
    best_state_dict: dict[str, torch.Tensor],
    best_val_metrics: dict[str, Any],
    best_y_val_pred: np.ndarray,
    best_val_probs: np.ndarray,
    best_val_pred_time: float,
    no_improve_epochs: int,
    early_stopped: bool,
    history: list[dict[str, Any]],
    elapsed_train_time_sec: float,
    vocab_size: int,
    model_params: dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "epoch": int(epoch),
        "vocab_size": int(vocab_size),
        "model_params": dict(model_params),
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
        "best_score": float(best_score),
        "best_epoch": int(best_epoch),
        "best_state_dict": best_state_dict,
        "best_val_metrics": best_val_metrics,
        "best_y_val_pred": best_y_val_pred,
        "best_val_probs": best_val_probs,
        "best_val_pred_time": float(best_val_pred_time),
        "no_improve_epochs": int(no_improve_epochs),
        "early_stopped": bool(early_stopped),
        "history": list(history),
        "elapsed_train_time_sec": float(elapsed_train_time_sec),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def _save_best_inference_checkpoint(
    path: Path,
    *,
    best_state_dict: dict[str, torch.Tensor],
    vocab_size: int,
    num_classes: int,
    expected_classes: list[int],
    class_names: dict[int, str],
    model_params: dict[str, Any],
    pad_idx: int,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    checkpoint = {
        "model_key": "bigru",
        "display_name": "Bidirectional GRU (30K CPU Controlled Experiment)",
        "vocab_size": int(vocab_size),
        "num_classes": int(num_classes),
        "expected_classes": list(expected_classes),
        "class_names": {int(k): str(v) for k, v in class_names.items()},
        "model_params": dict(model_params),
        "pad_idx": int(pad_idx),
        "state_dict": best_state_dict,
    }
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)
    return path


def _plot_learning_curves(history: list[dict[str, Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    axes[0].plot(epochs, [h["train_loss"] for h in history], "--o", label="Train Loss (30K)")
    axes[0].plot(epochs, [h["val_loss"] for h in history], "-s", label="Val Loss (85.3K)")
    axes[0].set_title("Cross-Entropy Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epochs)
    axes[0].legend()

    axes[1].plot(epochs, [h["train_accuracy"] for h in history], "--o", label="Train Acc (30K)")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], "-s", label="Val Acc (85.3K)")
    axes[1].set_title("Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xticks(epochs)
    axes[1].legend()

    axes[2].plot(epochs, [h["val_f1_macro"] for h in history], "-s", color="#1f77b4", label="Val Macro-F1 (Primary)")
    axes[2].plot(epochs, [h["val_f1_weighted"] for h in history], "--^", color="#2ca02c", label="Val Weighted-F1")
    axes[2].set_title("Validation F1 Trajectory", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("F1 Score")
    axes[2].set_xticks(epochs)
    axes[2].legend()

    fig.suptitle("Phase 06 BiGRU — 30K CPU Controlled Experiment (NOT Full-Dataset Benchmark)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_confusion_matrices(
    val_cm: np.ndarray,
    test_cm: np.ndarray,
    val_f1: float,
    test_f1: float,
    class_names: list[str],
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, cm, title in [
        (axes[0], np.asarray(val_cm, dtype=np.int64), f"Validation Split (n=85,268)\nMacro-F1 = {val_f1:.4f}"),
        (axes[1], np.asarray(test_cm, dtype=np.int64), f"Held-Out Test Split (n=85,268)\nMacro-F1 = {test_f1:.4f}"),
    ]:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64) * 100.0
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm_norm[i, j]:.1f}%\n({cm[i, j]:,})"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=100.0,
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Predicted Class", fontweight="bold")
        ax.set_ylabel("True Class", fontweight="bold")

    fig.suptitle("Phase 06 BiGRU (30K CPU Controlled Experiment) — Confusion Matrices", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _build_context_comparison(
    bigru_val: dict[str, Any],
    bigru_test: dict[str, Any],
    bigru_params: int,
    bigru_train_sec: float,
    project_root: Path,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Assemble scope-labeled context comparison without claiming direct equivalence."""
    rows: list[dict[str, Any]] = [
        {
            "experiment": "Phase 06 BiGRU (THIS RUN — 30K CPU Controlled)",
            "model_key": "bigru",
            "data_scope": "controlled_30k_train__full_val_test",
            "train_samples": 30000,
            "val_samples": int(bigru_val["n_samples"]),
            "device": "cpu",
            "direct_comparison_with_full_dataset": False,
            "num_parameters": int(bigru_params),
            "val_f1_macro": round(float(bigru_val["f1_macro"]), 6),
            "val_f1_weighted": round(float(bigru_val["f1_weighted"]), 6),
            "val_accuracy": round(float(bigru_val["accuracy"]), 6),
            "val_f1_negative": round(float(bigru_val["per_class"]["Negative"]["f1_score"]), 6),
            "val_f1_neutral": round(float(bigru_val["per_class"]["Neutral"]["f1_score"]), 6),
            "val_f1_positive": round(float(bigru_val["per_class"]["Positive"]["f1_score"]), 6),
            "test_f1_macro": round(float(bigru_test["f1_macro"]), 6),
            "test_accuracy": round(float(bigru_test["accuracy"]), 6),
            "train_time_sec": round(float(bigru_train_sec), 2),
        }
    ]

    # Reference full-dataset Phase 06 models (read-only)
    p06_sum_path = project_root / "reports" / "metrics" / "phase06_deep_learning_summary.json"
    if p06_sum_path.exists():
        p06 = json.loads(p06_sum_path.read_text(encoding="utf-8"))
        sel_key = p06["selected_model"]["model_key"]
        sel_test = p06["selected_model"].get("test_metrics") or {}
        for mkey, mrec in p06.get("models", {}).items():
            vm = mrec["val_metrics"]
            rows.append(
                {
                    "experiment": f"Phase 06 {mrec['display_name']} (Full Dataset MPS)",
                    "model_key": mkey,
                    "data_scope": "full_dataset_398k_train__full_val_test",
                    "train_samples": int(p06["data_validation"]["effective_split_sizes"]["train"]),
                    "val_samples": int(vm["n_samples"]),
                    "device": mrec.get("device_used", "mps"),
                    "direct_comparison_with_full_dataset": True,
                    "num_parameters": int(mrec["num_parameters"]),
                    "val_f1_macro": round(float(vm["f1_macro"]), 6),
                    "val_f1_weighted": round(float(vm["f1_weighted"]), 6),
                    "val_accuracy": round(float(vm["accuracy"]), 6),
                    "val_f1_negative": round(float(vm["per_class"]["Negative"]["f1_score"]), 6),
                    "val_f1_neutral": round(float(vm["per_class"]["Neutral"]["f1_score"]), 6),
                    "val_f1_positive": round(float(vm["per_class"]["Positive"]["f1_score"]), 6),
                    "test_f1_macro": round(float(sel_test["f1_macro"]), 6) if mkey == sel_key and "f1_macro" in sel_test else None,
                    "test_accuracy": round(float(sel_test["accuracy"]), 6) if mkey == sel_key and "accuracy" in sel_test else None,
                    "train_time_sec": round(float(mrec["train_time_sec"]), 2),
                }
            )

    # Reference full-dataset Phase 05 LinearSVC winner (read-only)
    p05_csv_path = project_root / "reports" / "metrics" / "phase05_model_comparison.csv"
    if p05_csv_path.exists():
        p05_df = pd.read_csv(p05_csv_path)
        top = p05_df.iloc[0]
        rows.append(
            {
                "experiment": f"Phase 05 {top['model_name']} ({top['run_id']}, Full Dataset CPU)",
                "model_key": str(top["model_key"]),
                "data_scope": "full_dataset_398k_train__full_val_test",
                "train_samples": 397918,
                "val_samples": 85268,
                "device": "cpu",
                "direct_comparison_with_full_dataset": True,
                "num_parameters": None,
                "val_f1_macro": round(float(top["f1_macro"]), 6),
                "val_f1_weighted": round(float(top["f1_weighted"]), 6),
                "val_accuracy": round(float(top["accuracy"]), 6),
                "val_f1_negative": round(float(top["f1_negative"]), 6),
                "val_f1_neutral": round(float(top["f1_neutral"]), 6),
                "val_f1_positive": round(float(top["f1_positive"]), 6),
                "test_f1_macro": None,
                "test_accuracy": None,
                "train_time_sec": round(float(top["train_time_sec"]), 2),
            }
        )

    return rows, pd.DataFrame(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run resumable Phase 06 BiGRU-only 30K CPU controlled experiment."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_DL_CONFIG_PATH)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--max-train-samples", type=int, default=30000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0005)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--models-dir", type=str, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fresh", action="store_true", help="Ignore any existing resume checkpoint.")
    parser.add_argument(
        "--save-epoch-checkpoints",
        action="store_true",
        help="Also save an individual checkpoint_epoch_XX.pt snapshot after each completed epoch.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    cfg_path = args.config if args.config.is_absolute() else (project_root / args.config)
    models_dir = resolve_path(args.models_dir, project_root)
    output_dir = resolve_path(args.output_dir, project_root)
    models_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Configure CPU threading explicitly (2 vCPUs optimal per pilot benchmark)
    available_cpus = os.cpu_count() or 1
    cpu_threads = max(1, min(int(args.num_threads), available_cpus))
    torch.set_num_threads(cpu_threads)

    cfg = load_dl_config(cfg_path)
    if "bigru" not in cfg.models:
        raise KeyError("Expected 'bigru' spec in configs/deep_learning_config.yaml.")
    bigru_spec = cfg.models["bigru"]
    device = select_device("cpu")
    set_deterministic_seed(cfg.random_seed)

    rss_start = _current_process_rss_mb()
    pipeline_t0 = time.perf_counter()

    # 1. Load authoritative Phase 04 cleaned splits (READ-ONLY)
    data_cfg_path = resolve_path(cfg.data_config_path, project_root)
    cleaning_cfg = load_phase04_config(data_cfg_path).cleaning if data_cfg_path.exists() else TextCleaningConfig()
    logger.info("Loading authoritative Phase 04 cleaned splits (read-only)...")
    train_df_full, val_df_full, test_df_full, _ = load_phase04_cleaned_splits(data_cfg_path, project_root=project_root)

    full_train_dist = _class_distribution(train_df_full[cfg.label_column].to_numpy(), cfg.class_names)
    val_dist = _class_distribution(val_df_full[cfg.label_column].to_numpy(), cfg.class_names)
    test_dist = _class_distribution(test_df_full[cfg.label_column].to_numpy(), cfg.class_names)

    # 2. Stratified 30K train subset ONLY; val & test remain 100% unchanged
    logger.info(
        "Preparing deterministic stratified %d-row train subset (seed=%d); keeping val (%d) and test (%d) UNCHANGED...",
        args.max_train_samples,
        cfg.random_seed,
        len(val_df_full),
        len(test_df_full),
    )
    bundle = prepare_dl_data_bundle_from_dataframes(
        train_df=train_df_full,
        val_df=val_df_full,
        test_df=test_df_full,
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
        max_train_samples=int(args.max_train_samples),
        max_val_samples=None,
        max_test_samples=None,
        random_seed=cfg.random_seed,
        data_source="phase04_cleaned_parquets__stratified_30k_train_subset",
    )

    # Hard verification: val and test sizes must be completely untouched, zero overlaps
    assert len(bundle.train_dataset) == int(args.max_train_samples), "Train subset count mismatch."
    assert len(bundle.val_dataset) == len(val_df_full), "Validation split was altered!"
    assert len(bundle.test_dataset) == len(test_df_full), "Test split was altered!"
    src_val = bundle.validation_summary["source_split_validation"]
    assert all(v == 0 for v in src_val["id_overlaps"].values()), f"ID leakage detected: {src_val['id_overlaps']}"
    assert all(v == 0 for v in src_val["group_overlaps"].values()), f"Group leakage detected: {src_val['group_overlaps']}"

    train_subset_dist = _class_distribution(bundle.y_train, cfg.class_names)
    vocab_path = models_dir / "dl_vocabulary.json"
    bundle.vocabulary.save(vocab_path, cleaning_config=cleaning_cfg)
    if bundle.train_ids is not None:
        np.save(models_dir / "train_subset_ids.npy", np.asarray(bundle.train_ids))
    if bundle.val_ids is not None:
        np.save(models_dir / "val_ids.npy", np.asarray(bundle.val_ids))
    if bundle.test_ids is not None:
        np.save(models_dir / "test_ids.npy", np.asarray(bundle.test_ids))

    mem_est = estimate_dl_memory_mb(
        n_train=len(bundle.train_dataset),
        n_val=len(bundle.val_dataset),
        n_test=len(bundle.test_dataset),
        max_seq_len=bundle.vocabulary.max_seq_len,
        vocab_size=len(bundle.vocabulary),
        embedding_dim=int(bigru_spec.params.get("embedding_dim", 96)),
        batch_size=int(args.batch_size),
    )
    logger.info(
        "Data ready: vocab_size=%d, train=%d, val=%d, test=%d, est_mem=%.2f MB, cpu_threads=%d",
        len(bundle.vocabulary),
        len(bundle.train_dataset),
        len(bundle.val_dataset),
        len(bundle.test_dataset),
        mem_est["estimated_total_mb"],
        cpu_threads,
    )

    train_loader, val_loader, test_loader = create_dataloaders(
        bundle=bundle,
        batch_size=int(args.batch_size),
        eval_batch_size=int(args.eval_batch_size),
        num_workers=0,
        random_seed=cfg.random_seed,
    )

    # 3. Build BiGRU model & optimizer (exact existing architecture & loss)
    set_deterministic_seed(cfg.random_seed)
    model = build_dl_model(
        model_key="bigru",
        vocab_size=len(bundle.vocabulary),
        num_classes=len(cfg.expected_classes),
        params=bigru_spec.params,
        pad_idx=bundle.vocabulary.pad_idx,
    ).to(device)
    n_params = count_trainable_parameters(model)

    class_weights = compute_balanced_class_weights(bundle.y_train, cfg.expected_classes).to(device)
    criterion: nn.Module = nn.CrossEntropyLoss(weight=class_weights) if cfg.use_class_weights else nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.learning_rate),
        weight_decay=float(cfg.weight_decay),
    )

    resume_ckpt_path = models_dir / "latest_checkpoint.pt"
    best_model_path = models_dir / "best_bigru_model.pt"
    log_jsonl_path = models_dir / "training_log.jsonl"

    start_epoch = 1
    resumed_from_checkpoint = False
    best_score = -float("inf")
    best_epoch = 1
    best_state_dict: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_metrics: dict[str, Any] = {}
    best_y_val_pred = np.array([], dtype=np.int64)
    best_val_probs = np.array([], dtype=np.float64)
    best_val_pred_time = 0.0
    no_improve_epochs = 0
    early_stopped = False
    history: list[dict[str, Any]] = []
    prior_elapsed_train_sec = 0.0

    if not args.fresh and resume_ckpt_path.exists():
        logger.info("Resuming from existing incremental checkpoint: %s", resume_ckpt_path)
        ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
        if int(ckpt["vocab_size"]) != len(bundle.vocabulary):
            raise ValueError(
                f"Checkpoint vocab_size ({ckpt['vocab_size']}) != current vocab_size ({len(bundle.vocabulary)})."
            )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        best_score = float(ckpt["best_score"])
        best_epoch = int(ckpt["best_epoch"])
        best_state_dict = ckpt["best_state_dict"]
        best_val_metrics = ckpt["best_val_metrics"]
        best_y_val_pred = ckpt["best_y_val_pred"]
        best_val_probs = ckpt["best_val_probs"]
        best_val_pred_time = float(ckpt["best_val_pred_time"])
        no_improve_epochs = int(ckpt["no_improve_epochs"])
        early_stopped = bool(ckpt["early_stopped"])
        history = list(ckpt["history"])
        prior_elapsed_train_sec = float(ckpt.get("elapsed_train_time_sec", 0.0))
        random.setstate(ckpt["python_rng_state"])
        np.random.set_state(ckpt["numpy_rng_state"])
        torch.set_rng_state(ckpt["torch_rng_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        resumed_from_checkpoint = True
        logger.info(
            "Resumed cleanly at epoch %d (prior completed=%d, best_epoch=%d, best_val_f1_macro=%.4f, early_stopped=%s)",
            start_epoch,
            int(ckpt["epoch"]),
            best_epoch,
            best_score,
            early_stopped,
        )
    else:
        if log_jsonl_path.exists():
            log_jsonl_path.unlink()

    # 4. Train with incremental per-epoch checkpointing & early stopping
    session_train_t0 = time.perf_counter()
    if not early_stopped and start_epoch <= int(args.epochs):
        for epoch in range(start_epoch, int(args.epochs) + 1):
            ep_t0 = time.perf_counter()
            model.train()
            running_loss = 0.0
            running_correct = 0
            running_total = 0

            for batch_idx, (input_ids, lengths, targets) in enumerate(train_loader, start=1):
                input_ids = input_ids.to(device)
                lengths = lengths.to(device)
                targets = targets.to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(input_ids, lengths)
                loss = criterion(logits, targets)
                loss.backward()
                if cfg.grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip_norm))
                optimizer.step()

                bs = int(targets.size(0))
                running_loss += float(loss.item()) * bs
                running_correct += int((logits.argmax(dim=-1) == targets).sum().item())
                running_total += bs

                if batch_idx % 40 == 0 or batch_idx == len(train_loader):
                    logger.info(
                        "Epoch %d/%d | batch %d/%d | running_loss=%.4f | elapsed=%.1fs",
                        epoch,
                        int(args.epochs),
                        batch_idx,
                        len(train_loader),
                        running_loss / max(running_total, 1),
                        time.perf_counter() - ep_t0,
                    )

            train_loss = running_loss / max(running_total, 1)
            train_acc = running_correct / max(running_total, 1)

            val_loss, val_metrics, y_val_pred, val_probs, val_pred_t = evaluate_dl_loader(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                expected_classes=cfg.expected_classes,
                class_names=cfg.class_names,
            )
            ep_sec = float(time.perf_counter() - ep_t0)
            val_primary = float(val_metrics[cfg.primary_metric])

            ep_record = {
                "epoch": int(epoch),
                "train_loss": round(float(train_loss), 6),
                "train_accuracy": round(float(train_acc), 6),
                "val_loss": round(float(val_loss), 6),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_f1_macro": float(val_metrics["f1_macro"]),
                "val_f1_weighted": float(val_metrics["f1_weighted"]),
                "val_f1_negative": float(val_metrics["per_class"]["Negative"]["f1_score"]),
                "val_f1_neutral": float(val_metrics["per_class"]["Neutral"]["f1_score"]),
                "val_f1_positive": float(val_metrics["per_class"]["Positive"]["f1_score"]),
                "epoch_time_sec": round(ep_sec, 4),
                "val_predict_time_sec": round(val_pred_t, 4),
                "logged_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            history.append(ep_record)

            improved = val_primary > best_score + float(args.early_stopping_min_delta) or epoch == 1
            if improved:
                if val_primary > best_score:
                    best_score = val_primary
                    best_epoch = epoch
                    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_val_metrics = val_metrics
                    best_y_val_pred = y_val_pred
                    best_val_probs = val_probs
                    best_val_pred_time = val_pred_t
                    _save_best_inference_checkpoint(
                        best_model_path,
                        best_state_dict=best_state_dict,
                        vocab_size=len(bundle.vocabulary),
                        num_classes=len(cfg.expected_classes),
                        expected_classes=list(cfg.expected_classes),
                        class_names=cfg.class_names,
                        model_params=bigru_spec.params,
                        pad_idx=bundle.vocabulary.pad_idx,
                    )
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
                if no_improve_epochs >= int(args.early_stopping_patience):
                    early_stopped = True

            elapsed_total_train = prior_elapsed_train_sec + (time.perf_counter() - session_train_t0)
            _save_resume_checkpoint(
                resume_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                best_score=best_score,
                best_epoch=best_epoch,
                best_state_dict=best_state_dict,
                best_val_metrics=best_val_metrics,
                best_y_val_pred=best_y_val_pred,
                best_val_probs=best_val_probs,
                best_val_pred_time=best_val_pred_time,
                no_improve_epochs=no_improve_epochs,
                early_stopped=early_stopped,
                history=history,
                elapsed_train_time_sec=elapsed_total_train,
                vocab_size=len(bundle.vocabulary),
                model_params=bigru_spec.params,
            )
            if args.save_epoch_checkpoints:
                ep_ckpt_path = models_dir / f"checkpoint_epoch_{epoch:02d}.pt"
                _save_resume_checkpoint(
                    ep_ckpt_path,
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    best_score=best_score,
                    best_epoch=best_epoch,
                    best_state_dict=best_state_dict,
                    best_val_metrics=best_val_metrics,
                    best_y_val_pred=best_y_val_pred,
                    best_val_probs=best_val_probs,
                    best_val_pred_time=best_val_pred_time,
                    no_improve_epochs=no_improve_epochs,
                    early_stopped=early_stopped,
                    history=history,
                    elapsed_train_time_sec=elapsed_total_train,
                    vocab_size=len(bundle.vocabulary),
                    model_params=bigru_spec.params,
                )
            with log_jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ep_record) + "\n")

            logger.info(
                "Epoch %d/%d DONE in %.1fs | train_loss=%.4f | val_loss=%.4f | val_f1_macro=%.4f (best=%.4f @ ep %d) | val_acc=%.4f | early_stopped=%s",
                epoch,
                int(args.epochs),
                ep_sec,
                train_loss,
                val_loss,
                val_primary,
                best_score,
                best_epoch,
                float(val_metrics["accuracy"]),
                early_stopped,
            )
            if early_stopped:
                logger.info("Early stopping triggered after epoch %d (patience=%d).", epoch, int(args.early_stopping_patience))
                break

    total_train_time_sec = prior_elapsed_train_sec + (time.perf_counter() - session_train_t0)

    # Ensure best_bigru_model.pt exists on disk
    if not best_model_path.exists():
        _save_best_inference_checkpoint(
            best_model_path,
            best_state_dict=best_state_dict,
            vocab_size=len(bundle.vocabulary),
            num_classes=len(cfg.expected_classes),
            expected_classes=list(cfg.expected_classes),
            class_names=cfg.class_names,
            model_params=bigru_spec.params,
            pad_idx=bundle.vocabulary.pad_idx,
        )

    # 5. Single held-out Test Evaluation using best_state_dict ONLY (after model selection)
    logger.info("Evaluating selected best_epoch=%d BiGRU ONCE on unchanged held-out test set (%d rows)...", best_epoch, len(bundle.test_dataset))
    best_model = build_dl_model(
        model_key="bigru",
        vocab_size=len(bundle.vocabulary),
        num_classes=len(cfg.expected_classes),
        params=bigru_spec.params,
        pad_idx=bundle.vocabulary.pad_idx,
    ).to(device)
    best_model.load_state_dict(best_state_dict)
    _, test_metrics, y_test_pred, test_probs, test_pred_time = evaluate_dl_loader(
        model=best_model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        expected_classes=cfg.expected_classes,
        class_names=cfg.class_names,
    )

    val_error_analysis = summarize_error_patterns(
        y_true=bundle.y_val,
        y_pred=best_y_val_pred,
        expected_classes=cfg.expected_classes,
        class_names=cfg.class_names,
    )
    test_error_analysis = summarize_error_patterns(
        y_true=bundle.y_test,
        y_pred=y_test_pred,
        expected_classes=cfg.expected_classes,
        class_names=cfg.class_names,
    )

    # 6. Persist predictions, reload verification, metrics, CSVs & figures
    np.save(models_dir / "best_bigru_val_predictions.npy", np.asarray(best_y_val_pred, dtype=np.int64))
    np.save(models_dir / "best_bigru_val_probabilities.npy", np.asarray(best_val_probs, dtype=np.float32))
    np.save(models_dir / "best_bigru_test_predictions.npy", np.asarray(y_test_pred, dtype=np.int64))
    np.save(models_dir / "best_bigru_test_probabilities.npy", np.asarray(test_probs, dtype=np.float32))

    # Reload consistency verification via DeepLearningPredictor.from_artifacts
    reloaded = DeepLearningPredictor.from_artifacts(
        model_path=best_model_path,
        vocab_path=vocab_path,
        device="cpu",
    )
    sample_reviews = [
        "Excellent coffee! Fresh aroma, delicious taste, and fast delivery. Highly recommend!",
        "Terrible quality. Package arrived damaged and stale. Complete waste of money.",
        "It is okay, nothing special. Average flavor for the price.",
    ]
    sample_pred = reloaded.predict(sample_reviews, apply_cleaning=True)

    ordered_class_names = [cfg.class_names[c] for c in cfg.expected_classes]
    fig_curves = _plot_learning_curves(history, output_dir / "06_bigru_30k_learning_curves.png")
    fig_cms = _plot_confusion_matrices(
        val_cm=best_val_metrics["confusion_matrix"],
        test_cm=test_metrics["confusion_matrix"],
        val_f1=float(best_val_metrics["f1_macro"]),
        test_f1=float(test_metrics["f1_macro"]),
        class_names=ordered_class_names,
        out_path=output_dir / "06_bigru_30k_confusion_matrices.png",
    )

    ctx_rows, ctx_df = _build_context_comparison(
        bigru_val=best_val_metrics,
        bigru_test=test_metrics,
        bigru_params=n_params,
        bigru_train_sec=total_train_time_sec,
        project_root=project_root,
    )
    history_csv_path = output_dir / "phase06_bigru_30k_epoch_history.csv"
    context_csv_path = output_dir / "phase06_bigru_30k_context_comparison.csv"
    pd.DataFrame(history).to_csv(history_csv_path, index=False)
    ctx_df.to_csv(context_csv_path, index=False)

    total_pipeline_sec = float(time.perf_counter() - pipeline_t0)
    rss_end = _current_process_rss_mb()

    summary: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_scope_label": EXPERIMENT_LABEL,
        "is_full_dataset_benchmark": False,
        "direct_comparison_with_full_dataset_valid": False,
        "scope_warning": (
            "This is a 30,000-review CPU controlled experiment (7.54% of the 397,918-row training split), "
            "evaluated on the unchanged 85,268-row validation and 85,268-row test splits. "
            "It is NOT directly comparable to the full-dataset TextCNN, EmbeddingPoolingMLP, or Phase 05 LinearSVC benchmarks."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "resumed_from_checkpoint": resumed_from_checkpoint,
        "test_used_for_tuning_or_selection": False,
        "selected_model_evaluated_on_test_once": True,
        "hardware_and_runtime": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device_used": "cpu",
            "cpu_count_os": available_cpus,
            "torch_num_threads": cpu_threads,
            "total_train_time_sec": round(total_train_time_sec, 4),
            "test_predict_time_sec": round(float(test_pred_time), 4),
            "total_pipeline_time_sec": round(total_pipeline_sec, 4),
            "rss_start_mb": rss_start,
            "rss_end_mb": rss_end,
        },
        "sample_selection_and_splits": {
            "strategy": "stratified_subsample_dataframe (sklearn stratified train_test_split preserving original row order)",
            "random_seed": int(cfg.random_seed),
            "train_subset_ratio_of_full_train": round(int(args.max_train_samples) / len(train_df_full), 6),
            "full_train_distribution": full_train_dist,
            "selected_30k_train_distribution": train_subset_dist,
            "unchanged_val_distribution": val_dist,
            "unchanged_test_distribution": test_dist,
            "leakage_checks": {
                "id_overlaps": src_val["id_overlaps"],
                "group_overlaps": src_val["group_overlaps"],
                "val_split_unchanged": True,
                "test_split_unchanged": True,
            },
            "vocabulary": {
                "fitted_on": "30k_train_subset_only",
                "vocab_size": int(len(bundle.vocabulary)),
                "max_vocab_size": int(cfg.max_vocab_size),
                "min_freq": int(cfg.min_freq),
                "max_seq_len": int(cfg.max_seq_len),
                "total_train_tokens": int(bundle.vocabulary.total_train_tokens),
                "unique_train_tokens": int(bundle.vocabulary.unique_train_tokens),
            },
            "encoding_stats": bundle.validation_summary["encoding_stats"],
            "memory_estimate_mb": mem_est,
        },
        "configuration": {
            "model_key": "bigru",
            "display_name": "Bidirectional GRU (30K CPU Controlled Experiment)",
            "architecture_params": dict(bigru_spec.params),
            "num_parameters": int(n_params),
            "batch_size": int(args.batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "max_epochs": int(args.epochs),
            "learning_rate": float(cfg.learning_rate),
            "weight_decay": float(cfg.weight_decay),
            "grad_clip_norm": float(cfg.grad_clip_norm),
            "use_class_weights": bool(cfg.use_class_weights),
            "class_weights_from_30k_train": [round(float(w), 6) for w in class_weights.cpu().tolist()],
            "early_stopping_patience": int(args.early_stopping_patience),
            "early_stopping_min_delta": float(args.early_stopping_min_delta),
            "primary_metric": cfg.primary_metric,
            "random_seed": int(cfg.random_seed),
        },
        "training_outcome": {
            "epochs_ran": len(history),
            "best_epoch": int(best_epoch),
            "early_stopped": bool(early_stopped),
            "history": history,
        },
        "validation_metrics": {k: v for k, v in best_val_metrics.items() if k != "classification_report_text"},
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "classification_report_text"},
        "validation_error_analysis": val_error_analysis,
        "test_error_analysis": test_error_analysis,
        "context_comparison_non_equivalent": ctx_rows,
        "reloaded_inference_smoke_check": [
            {
                "review": txt,
                "predicted_id": cid,
                "predicted_label": lbl,
                "probabilities": probs,
            }
            for txt, cid, lbl, probs in zip(
                sample_reviews,
                sample_pred["predictions"],
                sample_pred["predicted_labels"],
                sample_pred["probabilities"],
            )
        ],
        "artifacts": {
            "models_dir_gitignored": str(models_dir.relative_to(project_root)),
            "best_model_pt": str(best_model_path.relative_to(project_root)),
            "best_model_sha256": compute_file_sha256(best_model_path),
            "best_model_size_bytes": int(best_model_path.stat().st_size),
            "resume_checkpoint_pt": str(resume_ckpt_path.relative_to(project_root)),
            "vocabulary_json": str(vocab_path.relative_to(project_root)),
            "epoch_history_csv": str(history_csv_path.relative_to(project_root)),
            "context_comparison_csv": str(context_csv_path.relative_to(project_root)),
            "figure_learning_curves": str(fig_curves.relative_to(project_root)),
            "figure_confusion_matrices": str(fig_cms.relative_to(project_root)),
        },
    }

    summary_json_path = output_dir / "phase06_bigru_30k_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (models_dir / "best_bigru_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Phase 06 BiGRU 30K CPU Controlled Experiment Completed ===")
    print(f"Scope Label     : {EXPERIMENT_LABEL}")
    print(f"Train Subset    : {len(bundle.train_dataset):,} / {len(train_df_full):,} (stratified, seed={cfg.random_seed})")
    print(f"Val / Test      : {len(bundle.val_dataset):,} / {len(bundle.test_dataset):,} (100% unchanged)")
    print(f"Epochs Ran      : {len(history)} / {int(args.epochs)} | Best Epoch: {best_epoch} | Early Stopped: {early_stopped}")
    print(f"Train Time      : {total_train_time_sec:.1f}s ({total_train_time_sec / 60.0:.2f} min) on CPU ({cpu_threads} threads)")
    print(
        f"Val Metrics     : Macro-F1={best_val_metrics['f1_macro']:.4f} | "
        f"Weighted-F1={best_val_metrics['f1_weighted']:.4f} | Acc={best_val_metrics['accuracy']:.4f}"
    )
    print(
        f"Test Metrics    : Macro-F1={test_metrics['f1_macro']:.4f} | "
        f"Weighted-F1={test_metrics['f1_weighted']:.4f} | Acc={test_metrics['accuracy']:.4f}"
    )
    print(f"Summary Saved   : {summary_json_path.relative_to(project_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
