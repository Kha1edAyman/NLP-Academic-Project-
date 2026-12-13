"""Deterministic, configurable tokenization utilities for Amazon Reviews (Phase 04).

This module provides:
- ``TokenizerConfig`` loaded from ``configs/data_config.yaml`` (``preprocessing.tokenizer``).
- ``ConfigurableTokenizer``: a picklable, stateless tokenizer class compatible with
  standalone batch tokenization, DataFrame pipelines, and ``TfidfVectorizer``.
- Negation-safe stopword filtering when ``remove_stopwords=True`` so sentiment-critical
  negation cues (``not``, ``no``, ``never``, ``cannot``, etc.) are preserved.
- Token-length and vocabulary summary statistics (``compute_token_statistics``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.data.loader import DEFAULT_CONFIG_PATH, load_data_config

VALID_TOKENIZER_STRATEGIES: frozenset[str] = frozenset({"regex", "whitespace"})
VALID_MISSING_POLICIES: frozenset[str] = frozenset({"empty", "raise"})
VALID_NON_STRING_POLICIES: frozenset[str] = frozenset({"coerce", "empty", "raise"})

DEFAULT_TOKEN_PATTERN = r"(?u)[^\W_]+(?:'[^\W_]+)?"

NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "nor",
        "never",
        "neither",
        "none",
        "nothing",
        "nowhere",
        "hardly",
        "barely",
        "scarcely",
        "cannot",
        "without",
        "n't",
    }
)


def _is_missing_scalar(value: Any) -> bool:
    """Safely detect None/NaN/pd.NA without failing on container objects."""
    if value is None or value is pd.NA:
        return True
    if isinstance(value, str):
        return False
    if isinstance(value, (list, tuple, dict, set, np.ndarray)):
        return False
    try:
        res = pd.isna(value)
        if res is pd.NA:
            return True
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def get_default_stopwords(
    preserve_negations: bool = True,
    custom_stopwords: Iterable[str] = (),
) -> frozenset[str]:
    """Return English stopwords optionally preserving negation words."""
    words = set(ENGLISH_STOP_WORDS)
    for w in custom_stopwords:
        cleaned = str(w).strip().lower()
        if cleaned:
            words.add(cleaned)
    if preserve_negations:
        words.difference_update(NEGATION_WORDS)
    return frozenset(words)


@dataclass(frozen=True)
class TokenizerConfig:
    """Centralized, validated configuration for Phase 04 tokenization."""

    strategy: str = "regex"
    token_pattern: str = DEFAULT_TOKEN_PATTERN
    lowercase: bool = True
    min_token_length: int = 1
    max_token_length: int | None = None
    keep_numbers: bool = True
    remove_stopwords: bool = False
    preserve_negations: bool = True
    custom_stopwords: tuple[str, ...] = ()
    missing_text_policy: str = "empty"
    non_string_policy: str = "coerce"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate tokenizer parameters and regex pattern."""
        if self.strategy not in VALID_TOKENIZER_STRATEGIES:
            raise ValueError(
                f"Unsupported tokenizer strategy {self.strategy!r}; "
                f"expected one of {sorted(VALID_TOKENIZER_STRATEGIES)}."
            )
        if not isinstance(self.token_pattern, str) or not self.token_pattern:
            raise ValueError("token_pattern must be a non-empty regex string.")
        try:
            re.compile(self.token_pattern)
        except re.error as exc:
            raise ValueError(f"Invalid token_pattern regex {self.token_pattern!r}: {exc}") from exc

        if isinstance(self.min_token_length, bool) or not isinstance(self.min_token_length, int):
            raise ValueError(
                f"min_token_length must be an int, got {self.min_token_length!r}."
            )
        if self.min_token_length < 1:
            raise ValueError(f"min_token_length must be >= 1, got {self.min_token_length}.")

        if self.max_token_length is not None:
            if isinstance(self.max_token_length, bool) or not isinstance(self.max_token_length, int):
                raise ValueError(
                    f"max_token_length must be an int or None, got {self.max_token_length!r}."
                )
            if self.max_token_length < self.min_token_length:
                raise ValueError(
                    f"max_token_length ({self.max_token_length}) cannot be less than "
                    f"min_token_length ({self.min_token_length})."
                )

        if self.missing_text_policy not in VALID_MISSING_POLICIES:
            raise ValueError(
                f"Unsupported missing_text_policy {self.missing_text_policy!r}; "
                f"expected one of {sorted(VALID_MISSING_POLICIES)}."
            )
        if self.non_string_policy not in VALID_NON_STRING_POLICIES:
            raise ValueError(
                f"Unsupported non_string_policy {self.non_string_policy!r}; "
                f"expected one of {sorted(VALID_NON_STRING_POLICIES)}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return {
            "strategy": self.strategy,
            "token_pattern": self.token_pattern,
            "lowercase": bool(self.lowercase),
            "min_token_length": int(self.min_token_length),
            "max_token_length": int(self.max_token_length) if self.max_token_length is not None else None,
            "keep_numbers": bool(self.keep_numbers),
            "remove_stopwords": bool(self.remove_stopwords),
            "preserve_negations": bool(self.preserve_negations),
            "custom_stopwords": list(self.custom_stopwords),
            "missing_text_policy": self.missing_text_policy,
            "non_string_policy": self.non_string_policy,
        }


def load_tokenizer_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> TokenizerConfig:
    """Load and validate ``preprocessing.tokenizer`` settings from YAML config."""
    raw_cfg = load_data_config(config_path)
    pre_cfg = raw_cfg.get("preprocessing", {})
    if not isinstance(pre_cfg, dict) or "tokenizer" not in pre_cfg:
        raise ValueError(f"Missing 'preprocessing.tokenizer' section in {config_path}.")
    sec = pre_cfg["tokenizer"] or {}
    if not isinstance(sec, dict):
        raise ValueError(f"Invalid 'preprocessing.tokenizer' section in {config_path}.")

    custom_sw = sec.get("custom_stopwords", []) or []
    return TokenizerConfig(
        strategy=str(sec.get("strategy", "regex")),
        token_pattern=str(sec.get("token_pattern", DEFAULT_TOKEN_PATTERN)),
        lowercase=bool(sec.get("lowercase", True)),
        min_token_length=int(sec.get("min_token_length", 1)),
        max_token_length=(
            int(sec["max_token_length"]) if sec.get("max_token_length") is not None else None
        ),
        keep_numbers=bool(sec.get("keep_numbers", True)),
        remove_stopwords=bool(sec.get("remove_stopwords", False)),
        preserve_negations=bool(sec.get("preserve_negations", True)),
        custom_stopwords=tuple(str(w) for w in custom_sw),
        missing_text_policy=str(sec.get("missing_text_policy", "empty")),
        non_string_policy=str(sec.get("non_string_policy", "coerce")),
    )


class ConfigurableTokenizer:
    """Picklable, deterministic word tokenizer driven by :class:`TokenizerConfig`."""

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config if config is not None else TokenizerConfig()
        self._pattern = re.compile(self.config.token_pattern)
        self._stopwords: frozenset[str] = (
            get_default_stopwords(
                preserve_negations=self.config.preserve_negations,
                custom_stopwords=self.config.custom_stopwords,
            )
            if self.config.remove_stopwords
            else frozenset()
        )

    def _coerce(self, text: Any) -> str:
        if _is_missing_scalar(text):
            if self.config.missing_text_policy == "raise":
                raise ValueError("Encountered missing (None/NaN) text value during tokenization.")
            return ""
        if isinstance(text, str):
            return text
        if self.config.non_string_policy == "raise":
            raise TypeError(
                f"Expected string text value, got {type(text).__name__} ({text!r})."
            )
        if self.config.non_string_policy == "empty":
            return ""
        return str(text)

    def tokenize(self, text: Any) -> list[str]:
        """Tokenize a single string into a list of filtered tokens."""
        s = self._coerce(text)
        if not s:
            return []
        if self.config.lowercase:
            s = s.lower()

        if self.config.strategy == "whitespace":
            raw_tokens = s.split()
        else:
            raw_tokens = self._pattern.findall(s)

        if not raw_tokens:
            return []

        min_len = self.config.min_token_length
        max_len = self.config.max_token_length
        keep_nums = self.config.keep_numbers
        stopwords = self._stopwords

        if (
            min_len == 1
            and max_len is None
            and keep_nums
            and not stopwords
        ):
            return raw_tokens

        filtered: list[str] = []
        for tok in raw_tokens:
            t_len = len(tok)
            if t_len < min_len:
                continue
            if max_len is not None and t_len > max_len:
                continue
            if not keep_nums and tok.isdigit():
                continue
            if stopwords and tok.lower() in stopwords:
                continue
            filtered.append(tok)
        return filtered

    def __call__(self, text: Any) -> list[str]:
        """Make instance directly usable as a scikit-learn ``tokenizer`` callable."""
        return self.tokenize(text)

    def tokenize_batch(self, texts: Iterable[Any]) -> list[list[str]]:
        """Tokenize an iterable of texts into a list of token lists."""
        return [self.tokenize(t) for t in texts]

    def tokenize_to_str(self, text: Any) -> str:
        """Tokenize ``text`` and join tokens with single spaces."""
        return " ".join(self.tokenize(text))


def tokenize_text(text: Any, config: TokenizerConfig | None = None) -> list[str]:
    """Tokenize a single text string using ``config``."""
    return ConfigurableTokenizer(config).tokenize(text)


def tokenize_texts(
    texts: Iterable[Any],
    config: TokenizerConfig | None = None,
) -> list[list[str]]:
    """Tokenize a batch of texts using ``config``."""
    return ConfigurableTokenizer(config).tokenize_batch(texts)


def compute_token_statistics(
    tokenized_texts: Iterable[Sequence[str]],
) -> dict[str, Any]:
    """Compute summary length and vocabulary statistics over tokenized documents."""
    lengths: list[int] = []
    vocab: set[str] = set()
    total_tokens = 0
    empty_docs = 0

    for tokens in tokenized_texts:
        n = len(tokens)
        lengths.append(n)
        if n == 0:
            empty_docs += 1
        else:
            total_tokens += n
            vocab.update(tokens)

    n_docs = len(lengths)
    if n_docs == 0:
        return {
            "document_count": 0,
            "total_tokens": 0,
            "unique_token_count": 0,
            "empty_token_doc_count": 0,
            "mean_tokens": 0.0,
            "std_tokens": 0.0,
            "min_tokens": 0,
            "p50_tokens": 0.0,
            "p95_tokens": 0.0,
            "p99_tokens": 0.0,
            "max_tokens": 0,
        }

    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "document_count": int(n_docs),
        "total_tokens": int(total_tokens),
        "unique_token_count": int(len(vocab)),
        "empty_token_doc_count": int(empty_docs),
        "mean_tokens": round(float(arr.mean()), 4),
        "std_tokens": round(float(arr.std()), 4),
        "min_tokens": int(arr.min()),
        "p50_tokens": round(float(np.percentile(arr, 50)), 4),
        "p95_tokens": round(float(np.percentile(arr, 95)), 4),
        "p99_tokens": round(float(np.percentile(arr, 99)), 4),
        "max_tokens": int(arr.max()),
    }


def summarize_texts_tokens(
    texts: Iterable[Any],
    tokenizer: ConfigurableTokenizer | None = None,
    reference_vocab: set[str] | frozenset[str] | None = None,
    collect_vocab: bool = False,
) -> tuple[np.ndarray, dict[str, Any], set[str] | None, int]:
    """Stream-tokenize ``texts`` without retaining all token lists in memory.

    Returns ``(token_counts, stats_dict, vocab_if_requested, oov_token_count)``.
    """
    tok = tokenizer if tokenizer is not None else ConfigurableTokenizer()
    lengths: list[int] = []
    split_vocab: set[str] = set()
    total_tokens = 0
    empty_docs = 0
    oov_count = 0

    for item in texts:
        tokens = tok.tokenize(item)
        n = len(tokens)
        lengths.append(n)
        if n == 0:
            empty_docs += 1
        else:
            total_tokens += n
            split_vocab.update(tokens)
            if reference_vocab is not None:
                for t in tokens:
                    if t not in reference_vocab:
                        oov_count += 1

    arr = np.asarray(lengths, dtype=np.int32)
    n_docs = int(len(arr))
    if n_docs == 0:
        stats: dict[str, Any] = {
            "document_count": 0,
            "total_tokens": 0,
            "unique_token_count": 0,
            "empty_token_doc_count": 0,
            "mean_tokens": 0.0,
            "std_tokens": 0.0,
            "min_tokens": 0,
            "p50_tokens": 0.0,
            "p95_tokens": 0.0,
            "p99_tokens": 0.0,
            "max_tokens": 0,
        }
    else:
        stats = {
            "document_count": n_docs,
            "total_tokens": int(total_tokens),
            "unique_token_count": int(len(split_vocab)),
            "empty_token_doc_count": int(empty_docs),
            "mean_tokens": round(float(arr.mean()), 4),
            "std_tokens": round(float(arr.std()), 4),
            "min_tokens": int(arr.min()),
            "p50_tokens": round(float(np.percentile(arr, 50)), 4),
            "p95_tokens": round(float(np.percentile(arr, 95)), 4),
            "p99_tokens": round(float(np.percentile(arr, 99)), 4),
            "max_tokens": int(arr.max()),
        }

    return arr, stats, (split_vocab if collect_vocab else None), int(oov_count)
