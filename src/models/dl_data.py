"""Deep Learning data loading, train-only vocabulary, sequence encoding, and PyTorch Datasets (Phase 06).

Consumes Phase 04 cleaned splits (``train_cleaned.parquet``, ``val_cleaned.parquet``,
``test_cleaned.parquet``) without modifying any Phase 01-05 artifacts. Fits the
sequence vocabulary strictly on training texts only and applies the identical
encoding, truncation, and padding transformation to validation and test splits.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from src.data.loader import PROJECT_ROOT
from src.preprocessing.cleaning import TextCleaningConfig, clean_text
from src.preprocessing.text_processor import load_phase04_config

DEFAULT_DL_TOKEN_PATTERN = r"(?u)[^\W_]+(?:'[^\W_]+)?"


def tokenize_for_dl(
    text: Any,
    token_pattern: str = DEFAULT_DL_TOKEN_PATTERN,
    lowercase: bool = True,
) -> list[str]:
    """Deterministically tokenize a single review string safely (handles NaN/None/non-str)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    if not isinstance(text, str):
        text = str(text)
    if lowercase:
        text = text.lower()
    return re.findall(token_pattern, text)


@dataclass
class SequenceVocabulary:
    """Train-only word-to-index vocabulary with explicit ``<PAD>`` and ``<UNK>`` tokens."""

    max_vocab_size: int = 30000
    min_freq: int = 2
    max_seq_len: int = 160
    pad_token: str = "<PAD>"
    unk_token: str = "<UNK>"
    lowercase: bool = True
    token_pattern: str = DEFAULT_DL_TOKEN_PATTERN
    token_to_idx: dict[str, int] = field(default_factory=dict)
    idx_to_token: list[str] = field(default_factory=list)
    total_train_tokens: int = 0
    unique_train_tokens: int = 0
    is_fitted: bool = False

    def __post_init__(self) -> None:
        if self.max_vocab_size < 2:
            raise ValueError(f"max_vocab_size must be >= 2, got {self.max_vocab_size}.")
        if self.min_freq < 1:
            raise ValueError(f"min_freq must be >= 1, got {self.min_freq}.")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}.")

    @property
    def pad_idx(self) -> int:
        return 0

    @property
    def unk_idx(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self.idx_to_token)

    def fit(self, train_texts: Sequence[Any]) -> "SequenceVocabulary":
        """Fit vocabulary strictly on training texts."""
        counter: Counter[str] = Counter()
        total_tokens = 0
        pattern = re.compile(self.token_pattern)
        for raw in train_texts:
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                continue
            s = raw if isinstance(raw, str) else str(raw)
            if self.lowercase:
                s = s.lower()
            toks = pattern.findall(s)
            total_tokens += len(toks)
            counter.update(toks)

        self.total_train_tokens = int(total_tokens)
        self.unique_train_tokens = int(len(counter))

        # Sort deterministically: highest frequency first, then lexicographical token
        eligible = sorted(
            ((tok, freq) for tok, freq in counter.items() if freq >= self.min_freq),
            key=lambda item: (-item[1], item[0]),
        )
        max_words = max(0, self.max_vocab_size - 2)
        selected = [tok for tok, _ in eligible[:max_words]]

        self.idx_to_token = [self.pad_token, self.unk_token, *selected]
        self.token_to_idx = {tok: idx for idx, tok in enumerate(self.idx_to_token)}
        self.is_fitted = True
        return self

    def encode_text(self, text: Any, max_seq_len: int | None = None) -> tuple[list[int], int, int]:
        """Encode one text into fixed-length padded IDs, returning ``(ids, true_len, oov_count)``."""
        if not self.is_fitted:
            raise RuntimeError("SequenceVocabulary must be fitted on training texts before encoding.")
        seq_len = int(max_seq_len if max_seq_len is not None else self.max_seq_len)
        tokens = tokenize_for_dl(text, token_pattern=self.token_pattern, lowercase=self.lowercase)
        truncated = tokens[:seq_len]
        unk = self.unk_idx
        ids = [self.token_to_idx.get(tok, unk) for tok in truncated]
        oov_count = sum(1 for tok in truncated if tok not in self.token_to_idx)
        true_len = len(ids)
        if true_len < seq_len:
            ids.extend([self.pad_idx] * (seq_len - true_len))
        return ids, true_len, oov_count

    def encode_corpus(
        self,
        texts: Sequence[Any],
        max_seq_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Encode a sequence of texts into compact ``int32`` ID matrix and ``int32`` length array."""
        if not self.is_fitted:
            raise RuntimeError("SequenceVocabulary must be fitted before calling encode_corpus().")
        seq_len = int(max_seq_len if max_seq_len is not None else self.max_seq_len)
        n = len(texts)
        input_ids = np.full((n, seq_len), self.pad_idx, dtype=np.int32)
        lengths = np.zeros(n, dtype=np.int32)
        pattern = re.compile(self.token_pattern)
        vocab = self.token_to_idx
        unk = self.unk_idx

        total_tokens = 0
        oov_tokens = 0
        empty_count = 0
        truncated_count = 0

        for row_idx, raw in enumerate(texts):
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                empty_count += 1
                continue
            s = raw if isinstance(raw, str) else str(raw)
            if self.lowercase:
                s = s.lower()
            toks = pattern.findall(s)
            if not toks:
                empty_count += 1
                continue
            if len(toks) > seq_len:
                truncated_count += 1
                toks = toks[:seq_len]
            row_len = len(toks)
            lengths[row_idx] = row_len
            total_tokens += row_len
            for col_idx, tok in enumerate(toks):
                tid = vocab.get(tok, unk)
                input_ids[row_idx, col_idx] = tid
                if tid == unk:
                    oov_tokens += 1

        stats = {
            "n_samples": int(n),
            "max_seq_len": int(seq_len),
            "empty_sequences": int(empty_count),
            "truncated_sequences": int(truncated_count),
            "truncated_pct": round((truncated_count / n) * 100.0, 4) if n else 0.0,
            "total_encoded_tokens": int(total_tokens),
            "oov_tokens": int(oov_tokens),
            "oov_rate_pct": round((oov_tokens / total_tokens) * 100.0, 4) if total_tokens else 0.0,
            "mean_seq_len": round(float(lengths.mean()), 4) if n else 0.0,
            "median_seq_len": round(float(np.median(lengths)), 4) if n else 0.0,
            "p95_seq_len": round(float(np.percentile(lengths, 95)), 4) if n else 0.0,
        }
        return input_ids, lengths, stats

    def to_dict(self, cleaning_config: TextCleaningConfig | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "max_vocab_size": int(self.max_vocab_size),
            "min_freq": int(self.min_freq),
            "max_seq_len": int(self.max_seq_len),
            "pad_token": self.pad_token,
            "unk_token": self.unk_token,
            "lowercase": bool(self.lowercase),
            "token_pattern": self.token_pattern,
            "vocab_size": int(len(self.idx_to_token)),
            "total_train_tokens": int(self.total_train_tokens),
            "unique_train_tokens": int(self.unique_train_tokens),
            "idx_to_token": list(self.idx_to_token),
        }
        if cleaning_config is not None:
            payload["cleaning_config"] = cleaning_config.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SequenceVocabulary":
        idx_to_token = list(payload["idx_to_token"])
        vocab = cls(
            max_vocab_size=int(payload["max_vocab_size"]),
            min_freq=int(payload["min_freq"]),
            max_seq_len=int(payload["max_seq_len"]),
            pad_token=str(payload.get("pad_token", "<PAD>")),
            unk_token=str(payload.get("unk_token", "<UNK>")),
            lowercase=bool(payload.get("lowercase", True)),
            token_pattern=str(payload.get("token_pattern", DEFAULT_DL_TOKEN_PATTERN)),
            token_to_idx={tok: i for i, tok in enumerate(idx_to_token)},
            idx_to_token=idx_to_token,
            total_train_tokens=int(payload.get("total_train_tokens", 0)),
            unique_train_tokens=int(payload.get("unique_train_tokens", 0)),
            is_fitted=len(idx_to_token) >= 2,
        )
        return vocab

    def save(self, path: str | Path, cleaning_config: TextCleaningConfig | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(cleaning_config=cleaning_config), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> tuple["SequenceVocabulary", dict[str, Any] | None]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Saved DL vocabulary not found: {p}")
        payload = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(payload), payload.get("cleaning_config")


class SentimentSequenceDataset(Dataset):
    """Memory-efficient PyTorch Dataset holding encoded token IDs, lengths, and labels."""

    def __init__(
        self,
        input_ids: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        sample_ids: np.ndarray | None = None,
    ) -> None:
        if len(input_ids) != len(lengths) or len(input_ids) != len(labels):
            raise ValueError(
                f"Dataset length mismatch: input_ids={len(input_ids)}, lengths={len(lengths)}, labels={len(labels)}."
            )
        if sample_ids is not None and len(sample_ids) != len(input_ids):
            raise ValueError(f"sample_ids length ({len(sample_ids)}) != input_ids length ({len(input_ids)}).")
        self.input_ids = np.asarray(input_ids, dtype=np.int64)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.sample_ids = np.asarray(sample_ids) if sample_ids is not None else None

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.input_ids[idx]),
            torch.tensor(self.lengths[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


@dataclass
class Phase06DataBundle:
    """Validated train/val/test sequence datasets, fitted vocabulary, and metadata."""

    train_dataset: SentimentSequenceDataset
    val_dataset: SentimentSequenceDataset
    test_dataset: SentimentSequenceDataset
    vocabulary: SequenceVocabulary
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_ids: np.ndarray | None
    val_ids: np.ndarray | None
    test_ids: np.ndarray | None
    data_source: str
    is_subsampled: bool
    validation_summary: dict[str, Any]


def stratified_subsample_dataframe(
    df: pd.DataFrame,
    max_samples: int | None,
    label_column: str = "label",
    random_seed: int = 42,
) -> pd.DataFrame:
    """Deterministically subsample a split while preserving class balance and original row order."""
    if max_samples is None or len(df) <= max_samples:
        return df.reset_index(drop=True)
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1, got {max_samples}.")

    y = df[label_column].to_numpy()
    unique_classes, counts = np.unique(y, return_counts=True)
    can_stratify = len(unique_classes) > 1 and max_samples >= len(unique_classes) and int(counts.min()) >= 2

    indices = np.arange(len(df))
    if can_stratify:
        selected_idx, _ = train_test_split(
            indices,
            train_size=int(max_samples),
            stratify=y,
            random_state=int(random_seed),
        )
    else:
        rng = np.random.default_rng(int(random_seed))
        selected_idx = rng.choice(indices, size=int(max_samples), replace=False)

    selected_idx = np.sort(selected_idx)
    return df.iloc[selected_idx].reset_index(drop=True)


def validate_dl_split_dataframes(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_column: str = "cleaned_text",
    label_column: str = "label",
    id_column: str = "Id",
    group_column: str = "text_group_id",
    expected_classes: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Validate split integrity, label validity, and zero ID/group overlap across splits."""
    allowed = {int(c) for c in expected_classes}
    split_map = {"train": train_df, "val": val_df, "test": test_df}
    split_stats: dict[str, Any] = {}

    for name, df in split_map.items():
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError(f"Split '{name}' must be a non-empty DataFrame.")
        for col in (text_column, label_column):
            if col not in df.columns:
                raise ValueError(f"Split '{name}' missing required column {col!r}. Columns: {list(df.columns)}")
        y = df[label_column].to_numpy()
        if np.any(pd.isna(y)):
            raise ValueError(f"Split '{name}' contains missing values in {label_column!r}.")
        y_int = y.astype(np.int64)
        unexpected = sorted(set(y_int.tolist()) - allowed)
        if unexpected:
            raise ValueError(f"Split '{name}' contains unexpected class labels {unexpected}; expected {sorted(allowed)}.")
        counts = {int(c): int((y_int == c).sum()) for c in sorted(allowed)}
        split_stats[name] = {
            "n_samples": int(len(df)),
            "class_counts": counts,
            "missing_text_count": int(df[text_column].isna().sum()),
        }

    # Check ID overlap if id_column present in all splits
    id_overlaps: dict[str, int] = {}
    if all(id_column in df.columns for df in split_map.values()):
        tr_ids = set(train_df[id_column].dropna().tolist())
        va_ids = set(val_df[id_column].dropna().tolist())
        te_ids = set(test_df[id_column].dropna().tolist())
        id_overlaps = {
            "train_val": int(len(tr_ids & va_ids)),
            "train_test": int(len(tr_ids & te_ids)),
            "val_test": int(len(va_ids & te_ids)),
        }
        if any(v > 0 for v in id_overlaps.values()):
            raise ValueError(f"Data leakage detected: overlapping '{id_column}' across splits: {id_overlaps}")

    # Check text_group_id overlap if group_column present in all splits
    group_overlaps: dict[str, int] = {}
    if all(group_column in df.columns for df in split_map.values()):
        tr_g = set(train_df[group_column].dropna().tolist())
        va_g = set(val_df[group_column].dropna().tolist())
        te_g = set(test_df[group_column].dropna().tolist())
        group_overlaps = {
            "train_val": int(len(tr_g & va_g)),
            "train_test": int(len(tr_g & te_g)),
            "val_test": int(len(va_g & te_g)),
        }
        if any(v > 0 for v in group_overlaps.values()):
            raise ValueError(f"Data leakage detected: overlapping '{group_column}' across splits: {group_overlaps}")

    return {
        "status": "PASSED",
        "splits": split_stats,
        "id_overlaps": id_overlaps,
        "group_overlaps": group_overlaps,
    }


def estimate_dl_memory_mb(
    n_train: int,
    n_val: int,
    n_test: int,
    max_seq_len: int,
    vocab_size: int,
    embedding_dim: int,
    batch_size: int,
) -> dict[str, float]:
    """Estimate memory footprint (MB) for encoded sequences, embedding table, and one batch."""
    total_rows = int(n_train + n_val + n_test)
    # int64 tensors in SentimentSequenceDataset: 8 bytes/token
    seq_tensors_mb = (total_rows * max_seq_len * 8) / (1024.0 * 1024.0)
    # Embedding weights + AdamW states (param + grad + 2 moments = 4x float32)
    emb_table_mb = (vocab_size * embedding_dim * 4 * 4) / (1024.0 * 1024.0)
    # One forward batch of embeddings (batch_size x seq_len x embed_dim x float32)
    batch_embed_mb = (batch_size * max_seq_len * embedding_dim * 4) / (1024.0 * 1024.0)
    return {
        "sequence_tensors_mb": round(seq_tensors_mb, 2),
        "embedding_and_optimizer_mb": round(emb_table_mb, 2),
        "single_batch_embeddings_mb": round(batch_embed_mb, 2),
        "estimated_total_mb": round(seq_tensors_mb + emb_table_mb + batch_embed_mb, 2),
    }


def prepare_dl_data_bundle_from_dataframes(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_column: str = "cleaned_text",
    label_column: str = "label",
    id_column: str = "Id",
    group_column: str = "text_group_id",
    expected_classes: Sequence[int] = (0, 1, 2),
    max_vocab_size: int = 30000,
    min_freq: int = 2,
    max_seq_len: int = 160,
    lowercase: bool = True,
    token_pattern: str = DEFAULT_DL_TOKEN_PATTERN,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    random_seed: int = 42,
    data_source: str = "dataframes",
) -> Phase06DataBundle:
    """Validate splits, fit vocabulary strictly on train, and build PyTorch Datasets."""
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

    is_subsampled = any(
        cap is not None and len(df) > cap
        for cap, df in ((max_train_samples, train_df), (max_val_samples, val_df), (max_test_samples, test_df))
    )

    tr_df = stratified_subsample_dataframe(train_df, max_train_samples, label_column, random_seed)
    va_df = stratified_subsample_dataframe(val_df, max_val_samples, label_column, random_seed + 1)
    te_df = stratified_subsample_dataframe(test_df, max_test_samples, label_column, random_seed + 2)

    # Fit vocabulary strictly on training texts only (zero val/test leakage)
    vocab = SequenceVocabulary(
        max_vocab_size=max_vocab_size,
        min_freq=min_freq,
        max_seq_len=max_seq_len,
        lowercase=lowercase,
        token_pattern=token_pattern,
    ).fit(tr_df[text_column].tolist())

    tr_ids_mat, tr_lens, tr_enc_stats = vocab.encode_corpus(tr_df[text_column].tolist())
    va_ids_mat, va_lens, va_enc_stats = vocab.encode_corpus(va_df[text_column].tolist())
    te_ids_mat, te_lens, te_enc_stats = vocab.encode_corpus(te_df[text_column].tolist())

    y_train = tr_df[label_column].to_numpy(dtype=np.int64)
    y_val = va_df[label_column].to_numpy(dtype=np.int64)
    y_test = te_df[label_column].to_numpy(dtype=np.int64)

    train_sample_ids = tr_df[id_column].to_numpy() if id_column in tr_df.columns else None
    val_sample_ids = va_df[id_column].to_numpy() if id_column in va_df.columns else None
    test_sample_ids = te_df[id_column].to_numpy() if id_column in te_df.columns else None

    train_ds = SentimentSequenceDataset(tr_ids_mat, tr_lens, y_train, train_sample_ids)
    val_ds = SentimentSequenceDataset(va_ids_mat, va_lens, y_val, val_sample_ids)
    test_ds = SentimentSequenceDataset(te_ids_mat, te_lens, y_test, test_sample_ids)

    summary = {
        "status": "PASSED",
        "data_source": data_source,
        "is_subsampled": bool(is_subsampled),
        "vocab_size": int(len(vocab)),
        "total_train_tokens": int(vocab.total_train_tokens),
        "unique_train_tokens": int(vocab.unique_train_tokens),
        "max_seq_len": int(max_seq_len),
        "source_split_validation": val_check,
        "encoding_stats": {
            "train": tr_enc_stats,
            "val": va_enc_stats,
            "test": te_enc_stats,
        },
        "effective_split_sizes": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
    }

    return Phase06DataBundle(
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        vocabulary=vocab,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        train_ids=train_sample_ids,
        val_ids=val_sample_ids,
        test_ids=test_sample_ids,
        data_source=data_source,
        is_subsampled=is_subsampled,
        validation_summary=summary,
    )


def load_phase04_cleaned_splits(
    data_config_path: str | Path = "configs/data_config.yaml",
    project_root: Path = PROJECT_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Load persisted Phase 04 cleaned split Parquets read-only."""
    cfg_path = Path(data_config_path)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path
    p04_cfg = load_phase04_config(cfg_path)
    out_dir = Path(p04_cfg.output_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir

    paths = {
        "train": out_dir / p04_cfg.train_cleaned_filename,
        "val": out_dir / p04_cfg.val_cleaned_filename,
        "test": out_dir / p04_cfg.test_cleaned_filename,
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required Phase 04 cleaned split Parquet(s) not found: "
            f"{missing}. Run 'python scripts/run_phase03.py' and 'python scripts/run_phase04.py' first."
        )

    cols = [
        p04_cfg.id_column,
        p04_cfg.cleaning.output_column,
        p04_cfg.encoded_target_column,
        p04_cfg.group_column,
    ]
    train_df = pd.read_parquet(paths["train"], columns=cols)
    val_df = pd.read_parquet(paths["val"], columns=cols)
    test_df = pd.read_parquet(paths["test"], columns=cols)
    return train_df, val_df, test_df, paths


def create_dataloaders(
    bundle: Phase06DataBundle,
    batch_size: int = 128,
    eval_batch_size: int = 256,
    num_workers: int = 0,
    random_seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create deterministic train/val/test PyTorch DataLoaders."""
    generator = torch.Generator()
    generator.manual_seed(int(random_seed))

    train_loader = DataLoader(
        bundle.train_dataset,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        generator=generator,
    )
    val_loader = DataLoader(
        bundle.val_dataset,
        batch_size=int(eval_batch_size),
        shuffle=False,
        num_workers=int(num_workers),
    )
    test_loader = DataLoader(
        bundle.test_dataset,
        batch_size=int(eval_batch_size),
        shuffle=False,
        num_workers=int(num_workers),
    )
    return train_loader, val_loader, test_loader


def clean_and_encode_texts(
    texts: Sequence[str],
    vocabulary: SequenceVocabulary,
    cleaning_config: TextCleaningConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Phase 04 text cleaning (if configured) and encode texts into tensors for inference."""
    cfg = cleaning_config or TextCleaningConfig()
    cleaned = [clean_text(t, cfg) for t in texts]
    ids_np, lens_np, _ = vocabulary.encode_corpus(cleaned)
    return torch.from_numpy(ids_np.astype(np.int64)), torch.from_numpy(lens_np.astype(np.int64))
