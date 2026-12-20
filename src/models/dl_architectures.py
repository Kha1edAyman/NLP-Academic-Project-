"""PyTorch Deep Learning architectures for multiclass sentiment classification (Phase 06).

Implements three distinct, memory-efficient neural text architectures:
1. ``EmbeddingPoolingMLP`` (``embedding_avg_mlp``): Trainable embeddings with
   length-masked mean + max pooling followed by an MLP classifier.
2. ``TextCNN`` (``text_cnn``): Multi-scale 1D Convolutional Neural Network over
   token embeddings capturing local n-gram and negation patterns.
3. ``BiRNNSentimentClassifier`` (``bigru`` / ``bilstm``): Packed-sequence
   Bidirectional GRU or LSTM capturing sequential and contrast context.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_mean_max_pool(
    x: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Compute concatenated length-masked mean and max pooling over ``(B, L, D)``."""
    batch_size, seq_len, _ = x.shape
    device = x.device
    safe_lengths = lengths.clamp(min=1)
    positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
    mask = positions < safe_lengths.unsqueeze(1)  # (B, L)
    mask_f = mask.unsqueeze(-1).type_as(x)  # (B, L, 1)

    # Handle completely empty sequences (length == 0) safely without NaNs
    non_empty = (lengths > 0).unsqueeze(-1).type_as(x)
    summed = (x * mask_f).sum(dim=1)
    mean_pooled = (summed / safe_lengths.unsqueeze(-1).type_as(x)) * non_empty

    neg_inf = torch.finfo(x.dtype).min
    masked_for_max = x.masked_fill(~mask.unsqueeze(-1), neg_inf)
    max_pooled = masked_for_max.max(dim=1).values * non_empty

    return torch.cat([mean_pooled, max_pooled], dim=-1)


class EmbeddingPoolingMLP(nn.Module):
    """Trainable Embedding + Length-Masked Mean/Max Pooling + 2-Layer MLP."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 3,
        embedding_dim: int = 96,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.norm = nn.LayerNorm(embedding_dim * 2)
        self.fc1 = nn.Linear(embedding_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(input_ids)  # (B, L, E)
        pooled = _masked_mean_max_pool(emb, lengths)  # (B, 2E)
        h = self.norm(pooled)
        h = self.dropout(F.relu(self.fc1(h)))
        return self.fc2(h)


class TextCNN(nn.Module):
    """Multi-scale 1D-CNN (Kim, 2014) over trainable word embeddings."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 3,
        embedding_dim: int = 96,
        num_filters: int = 64,
        kernel_sizes: Sequence[int] = (3, 4, 5),
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList(
            [nn.Conv1d(in_channels=embedding_dim, out_channels=num_filters, kernel_size=k) for k in self.kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(self.kernel_sizes), num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        del lengths  # Padding embeddings are zeroed via padding_idx=0
        emb = self.embedding(input_ids).transpose(1, 2)  # (B, E, L)
        seq_len = emb.size(2)
        pooled_outputs: list[torch.Tensor] = []
        for conv, k in zip(self.convs, self.kernel_sizes):
            x = emb
            if seq_len < k:
                x = F.pad(x, (0, k - seq_len))
            feat = F.relu(conv(x))  # (B, F, L')
            pooled_outputs.append(feat.max(dim=2).values)  # (B, F)
        cat = torch.cat(pooled_outputs, dim=1)
        return self.fc(self.dropout(cat))


class BiRNNSentimentClassifier(nn.Module):
    """Packed-sequence Bidirectional GRU/LSTM with length-masked mean + max pooling."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 3,
        embedding_dim: int = 96,
        hidden_dim: int = 64,
        num_layers: int = 1,
        rnn_type: str = "gru",
        bidirectional: bool = True,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        rnn_kind = str(rnn_type).lower()
        if rnn_kind not in {"gru", "lstm"}:
            raise ValueError(f"Unsupported rnn_type {rnn_type!r}; expected 'gru' or 'lstm'.")
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        rnn_cls = nn.GRU if rnn_kind == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(out_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(input_ids))  # (B, L, E)
        safe_lengths = lengths.clamp(min=1).to("cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, safe_lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=input_ids.size(1)
        )
        pooled = _masked_mean_max_pool(out, lengths)  # (B, 2 * out_dim)
        return self.fc(self.dropout(self.norm(pooled)))


SUPPORTED_DL_ARCHITECTURES: dict[str, type[nn.Module]] = {
    "embedding_avg_mlp": EmbeddingPoolingMLP,
    "text_cnn": TextCNN,
    "bigru": BiRNNSentimentClassifier,
    "bilstm": BiRNNSentimentClassifier,
}


def build_dl_model(
    model_key: str,
    vocab_size: int,
    num_classes: int = 3,
    params: Mapping[str, Any] | None = None,
    pad_idx: int = 0,
) -> nn.Module:
    """Instantiate a validated Phase 06 PyTorch model by ``model_key``."""
    if model_key not in SUPPORTED_DL_ARCHITECTURES:
        raise ValueError(
            f"Unsupported DL model_key {model_key!r}; expected one of {sorted(SUPPORTED_DL_ARCHITECTURES)}."
        )
    kwargs = dict(params or {})
    if model_key == "bilstm" and "rnn_type" not in kwargs:
        kwargs["rnn_type"] = "lstm"
    if model_key == "bigru" and "rnn_type" not in kwargs:
        kwargs["rnn_type"] = "gru"
    cls = SUPPORTED_DL_ARCHITECTURES[model_key]
    return cls(vocab_size=int(vocab_size), num_classes=int(num_classes), pad_idx=int(pad_idx), **kwargs)


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters in ``model``."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
