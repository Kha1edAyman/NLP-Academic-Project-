"""Leakage-safe TF-IDF feature engineering and sparse matrix I/O (Phase 04).

This module strictly enforces the training-only fitting invariant:
- ``TfidfVectorizer`` is fitted **exclusively** on the training split.
- Validation and test splits use ``transform()`` **only** (never ``fit()`` or
  ``fit_transform()``).
- Sparse matrices are persisted in compressed ``scipy.sparse.csr_matrix`` (``.npz``)
  format, and the fitted vectorizer is persisted via ``joblib`` for reloadable
  downstream modeling and inference (Phases 05–08).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.loader import DEFAULT_CONFIG_PATH, load_data_config
from src.preprocessing.tokenizer import (
    ConfigurableTokenizer,
    TokenizerConfig,
    get_default_stopwords,
)

logger = logging.getLogger(__name__)

VALID_NORMS: frozenset[str | None] = frozenset({"l1", "l2", None})
VALID_DTYPES: frozenset[str] = frozenset({"float32", "float64"})
VALID_STOP_WORDS_MODES: frozenset[str] = frozenset({"english", "english_negation_safe"})
DEFAULT_TFIDF_TOKEN_PATTERN = r"(?u)\b\w+\b"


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


def _prepare_texts(texts: Iterable[Any], allow_empty: bool = False) -> list[str]:
    """Convert an iterable of document texts into a clean list of strings."""
    out: list[str] = []
    for item in texts:
        if _is_missing_scalar(item):
            out.append("")
        elif isinstance(item, str):
            out.append(item)
        else:
            out.append(str(item))
    if not out and not allow_empty:
        raise ValueError("Input document sequence is empty; expected at least 1 document.")
    return out


def _resolve_dtype(dtype_name: str) -> Any:
    """Map validated string dtype name to NumPy floating dtype."""
    if dtype_name == "float32":
        return np.float32
    if dtype_name == "float64":
        return np.float64
    raise ValueError(f"Unsupported dtype {dtype_name!r}; expected one of {sorted(VALID_DTYPES)}.")


@dataclass(frozen=True)
class TfidfConfig:
    """Centralized, validated configuration for Phase 04 TF-IDF vectorization."""

    ngram_range: tuple[int, int] = (1, 2)
    min_df: int | float = 5
    max_df: int | float = 0.95
    max_features: int | None = 100000
    sublinear_tf: bool = True
    norm: str | None = "l2"
    use_idf: bool = True
    smooth_idf: bool = True
    lowercase: bool = True
    stop_words: str | tuple[str, ...] | None = None
    token_pattern: str = DEFAULT_TFIDF_TOKEN_PATTERN
    use_custom_tokenizer: bool = False
    dtype: str = "float32"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate TF-IDF hyperparameters."""
        if not isinstance(self.ngram_range, (tuple, list)) or len(self.ngram_range) != 2:
            raise ValueError(f"ngram_range must be a 2-tuple (min_n, max_n), got {self.ngram_range!r}.")
        min_n, max_n = self.ngram_range
        if (
            isinstance(min_n, bool)
            or isinstance(max_n, bool)
            or not isinstance(min_n, int)
            or not isinstance(max_n, int)
            or min_n < 1
            or max_n < min_n
        ):
            raise ValueError(f"Invalid ngram_range {self.ngram_range!r}; require 1 <= min_n <= max_n.")

        for name in ("min_df", "max_df"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val):
                raise ValueError(f"{name} must be a finite int or float, got {val!r}.")
            if isinstance(val, int) and val < 1:
                raise ValueError(f"{name} as int must be >= 1, got {val}.")
            if isinstance(val, float) and (val <= 0.0 or val > 1.0):
                raise ValueError(f"{name} as float must be in (0.0, 1.0], got {val}.")

        if isinstance(self.min_df, int) and isinstance(self.max_df, int) and self.max_df < self.min_df:
            raise ValueError(
                f"max_df ({self.max_df}) cannot be less than min_df ({self.min_df})."
            )
        if isinstance(self.min_df, float) and isinstance(self.max_df, float) and self.max_df < self.min_df:
            raise ValueError(
                f"max_df ({self.max_df}) cannot be less than min_df ({self.min_df})."
            )

        if self.max_features is not None:
            if isinstance(self.max_features, bool) or not isinstance(self.max_features, int):
                raise ValueError(f"max_features must be int or None, got {self.max_features!r}.")
            if self.max_features < 1:
                raise ValueError(f"max_features must be >= 1, got {self.max_features}.")

        if self.norm not in VALID_NORMS:
            raise ValueError(f"norm must be one of {sorted(x for x in VALID_NORMS if x)} or None, got {self.norm!r}.")

        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(VALID_DTYPES)}, got {self.dtype!r}.")

        if self.stop_words is not None:
            if isinstance(self.stop_words, str):
                if self.stop_words not in VALID_STOP_WORDS_MODES:
                    raise ValueError(
                        f"Unsupported stop_words string {self.stop_words!r}; "
                        f"expected one of {sorted(VALID_STOP_WORDS_MODES)} or None."
                    )
            elif not isinstance(self.stop_words, (tuple, list)):
                raise ValueError(
                    f"stop_words must be None, mode string, or sequence of strings, got {type(self.stop_words).__name__}."
                )

        if not self.use_custom_tokenizer:
            if not isinstance(self.token_pattern, str) or not self.token_pattern:
                raise ValueError("token_pattern must be a non-empty regex string.")
            try:
                re.compile(self.token_pattern)
            except re.error as exc:
                raise ValueError(f"Invalid token_pattern regex {self.token_pattern!r}: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        sw: Any
        if isinstance(self.stop_words, (tuple, list)):
            sw = list(self.stop_words)
        else:
            sw = self.stop_words
        return {
            "ngram_range": [int(self.ngram_range[0]), int(self.ngram_range[1])],
            "min_df": self.min_df,
            "max_df": self.max_df,
            "max_features": int(self.max_features) if self.max_features is not None else None,
            "sublinear_tf": bool(self.sublinear_tf),
            "norm": self.norm,
            "use_idf": bool(self.use_idf),
            "smooth_idf": bool(self.smooth_idf),
            "lowercase": bool(self.lowercase),
            "stop_words": sw,
            "token_pattern": self.token_pattern,
            "use_custom_tokenizer": bool(self.use_custom_tokenizer),
            "dtype": self.dtype,
        }


def load_tfidf_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> TfidfConfig:
    """Load and validate ``feature_engineering.tfidf`` settings from YAML config."""
    raw_cfg = load_data_config(config_path)
    fe_cfg = raw_cfg.get("feature_engineering", {})
    if not isinstance(fe_cfg, dict) or "tfidf" not in fe_cfg:
        raise ValueError(f"Missing 'feature_engineering.tfidf' section in {config_path}.")
    sec = fe_cfg["tfidf"] or {}
    if not isinstance(sec, dict):
        raise ValueError(f"Invalid 'feature_engineering.tfidf' section in {config_path}.")

    ngram_raw = sec.get("ngram_range", [1, 2])
    if not isinstance(ngram_raw, (list, tuple)) or len(ngram_raw) != 2:
        raise ValueError(f"'feature_engineering.tfidf.ngram_range' must have 2 integers, got {ngram_raw!r}.")
    ngram_tuple = (int(ngram_raw[0]), int(ngram_raw[1]))

    sw_raw = sec.get("stop_words", None)
    if isinstance(sw_raw, list):
        sw_val: str | tuple[str, ...] | None = tuple(str(w) for w in sw_raw)
    else:
        sw_val = sw_raw

    return TfidfConfig(
        ngram_range=ngram_tuple,
        min_df=sec.get("min_df", 5),
        max_df=sec.get("max_df", 0.95),
        max_features=(
            int(sec["max_features"]) if sec.get("max_features") is not None else None
        ),
        sublinear_tf=bool(sec.get("sublinear_tf", True)),
        norm=sec.get("norm", "l2"),
        use_idf=bool(sec.get("use_idf", True)),
        smooth_idf=bool(sec.get("smooth_idf", True)),
        lowercase=bool(sec.get("lowercase", True)),
        stop_words=sw_val,
        token_pattern=str(sec.get("token_pattern", DEFAULT_TFIDF_TOKEN_PATTERN)),
        use_custom_tokenizer=bool(sec.get("use_custom_tokenizer", False)),
        dtype=str(sec.get("dtype", "float32")),
    )


def _resolve_stop_words(stop_words: str | tuple[str, ...] | None) -> str | list[str] | None:
    """Resolve stop_words setting to a scikit-learn-compatible value."""
    if stop_words is None:
        return None
    if stop_words == "english":
        return "english"
    if stop_words == "english_negation_safe":
        return sorted(get_default_stopwords(preserve_negations=True))
    return [str(w).lower() for w in stop_words]


def build_tfidf_vectorizer(
    config: TfidfConfig | None = None,
    tokenizer_config: TokenizerConfig | None = None,
) -> TfidfVectorizer:
    """Instantiate an unfitted ``TfidfVectorizer`` matching ``config``."""
    cfg = config if config is not None else TfidfConfig()
    resolved_sw = _resolve_stop_words(cfg.stop_words)
    np_dtype = _resolve_dtype(cfg.dtype)

    kwargs: dict[str, Any] = {
        "ngram_range": cfg.ngram_range,
        "min_df": cfg.min_df,
        "max_df": cfg.max_df,
        "max_features": cfg.max_features,
        "sublinear_tf": cfg.sublinear_tf,
        "norm": cfg.norm,
        "use_idf": cfg.use_idf,
        "smooth_idf": cfg.smooth_idf,
        "lowercase": cfg.lowercase,
        "stop_words": resolved_sw,
        "dtype": np_dtype,
    }
    if cfg.use_custom_tokenizer:
        kwargs["tokenizer"] = ConfigurableTokenizer(tokenizer_config)
        kwargs["token_pattern"] = None
    else:
        kwargs["token_pattern"] = cfg.token_pattern

    return TfidfVectorizer(**kwargs)


class TfidfFeatureExtractor:
    """Leakage-safe wrapper around scikit-learn's ``TfidfVectorizer``."""

    def __init__(
        self,
        config: TfidfConfig | None = None,
        tokenizer_config: TokenizerConfig | None = None,
    ) -> None:
        self.config = config if config is not None else TfidfConfig()
        self.tokenizer_config = tokenizer_config
        self.vectorizer_: TfidfVectorizer | None = None
        self.is_fitted_: bool = False
        self.fit_doc_count_: int = 0

    def _require_fitted(self) -> TfidfVectorizer:
        if not self.is_fitted_ or self.vectorizer_ is None or not hasattr(self.vectorizer_, "vocabulary_"):
            raise RuntimeError(
                "TfidfFeatureExtractor must be fitted on the training split before calling transform()."
            )
        return self.vectorizer_

    def fit(self, train_texts: Iterable[Any]) -> "TfidfFeatureExtractor":
        """Fit the TF-IDF vocabulary and IDF weights strictly on ``train_texts``."""
        docs = _prepare_texts(train_texts, allow_empty=False)
        vec = build_tfidf_vectorizer(self.config, tokenizer_config=self.tokenizer_config)
        vec.fit(docs)
        self.vectorizer_ = vec
        self.is_fitted_ = True
        self.fit_doc_count_ = len(docs)
        return self

    def transform(self, texts: Iterable[Any]) -> sp.csr_matrix:
        """Transform documents using the training-fitted TF-IDF vectorizer (transform-only)."""
        vec = self._require_fitted()
        docs = _prepare_texts(texts, allow_empty=True)
        if not docs:
            return sp.csr_matrix((0, len(vec.vocabulary_)), dtype=_resolve_dtype(self.config.dtype))
        mat = vec.transform(docs)
        return sp.csr_matrix(mat)

    def fit_transform(self, train_texts: Iterable[Any]) -> sp.csr_matrix:
        """Fit on ``train_texts`` and return its CSR TF-IDF matrix in one pass."""
        docs = _prepare_texts(train_texts, allow_empty=False)
        vec = build_tfidf_vectorizer(self.config, tokenizer_config=self.tokenizer_config)
        mat = vec.fit_transform(docs)
        self.vectorizer_ = vec
        self.is_fitted_ = True
        self.fit_doc_count_ = len(docs)
        return sp.csr_matrix(mat)

    @property
    def vocabulary_size(self) -> int:
        """Return size of the learned vocabulary."""
        vec = self._require_fitted()
        return int(len(vec.vocabulary_))

    def get_vocabulary(self) -> dict[str, int]:
        """Return a copy of the learned term-to-column mapping."""
        vec = self._require_fitted()
        return dict(vec.vocabulary_)

    def get_feature_names(self) -> np.ndarray:
        """Return ordered feature names corresponding to matrix columns."""
        vec = self._require_fitted()
        return vec.get_feature_names_out()

    def save(self, path: str | Path) -> Path:
        """Persist the underlying fitted ``TfidfVectorizer`` via joblib."""
        vec = self._require_fitted()
        return save_vectorizer(vec, path)

    @classmethod
    def from_vectorizer(
        cls,
        vectorizer: TfidfVectorizer,
        config: TfidfConfig | None = None,
    ) -> "TfidfFeatureExtractor":
        """Wrap an already-fitted scikit-learn ``TfidfVectorizer``."""
        if not isinstance(vectorizer, TfidfVectorizer) or not hasattr(vectorizer, "vocabulary_"):
            raise ValueError("Expected a fitted TfidfVectorizer instance.")
        inferred_cfg = config
        if inferred_cfg is None:
            dtype_str = "float32" if np.dtype(vectorizer.dtype) == np.float32 else "float64"
            sw = vectorizer.stop_words
            if isinstance(sw, list):
                sw_cfg: str | tuple[str, ...] | None = tuple(sw)
            else:
                sw_cfg = sw
            inferred_cfg = TfidfConfig(
                ngram_range=tuple(vectorizer.ngram_range),
                min_df=vectorizer.min_df,
                max_df=vectorizer.max_df,
                max_features=vectorizer.max_features,
                sublinear_tf=bool(vectorizer.sublinear_tf),
                norm=vectorizer.norm,
                use_idf=bool(vectorizer.use_idf),
                smooth_idf=bool(vectorizer.smooth_idf),
                lowercase=bool(vectorizer.lowercase),
                stop_words=sw_cfg,
                token_pattern=vectorizer.token_pattern or DEFAULT_TFIDF_TOKEN_PATTERN,
                use_custom_tokenizer=vectorizer.tokenizer is not None,
                dtype=dtype_str,
            )
        tokenizer_cfg = (
            getattr(vectorizer.tokenizer, "config", None)
            if vectorizer.tokenizer is not None
            else None
        )
        inst = cls(config=inferred_cfg, tokenizer_config=tokenizer_cfg)
        inst.vectorizer_ = vectorizer
        inst.is_fitted_ = True
        return inst

    @classmethod
    def load(cls, path: str | Path) -> "TfidfFeatureExtractor":
        """Load a persisted ``TfidfVectorizer`` (or extractor) from disk."""
        vec = load_vectorizer(path)
        return cls.from_vectorizer(vec)


def save_vectorizer(vectorizer: TfidfVectorizer, path: str | Path) -> Path:
    """Save a fitted ``TfidfVectorizer`` to ``path`` using joblib."""
    if not isinstance(vectorizer, TfidfVectorizer) or not hasattr(vectorizer, "vocabulary_"):
        raise ValueError("Cannot save an unfitted or invalid TfidfVectorizer.")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, out_path)
    return out_path


def load_vectorizer(path: str | Path) -> TfidfVectorizer:
    """Load a fitted ``TfidfVectorizer`` persisted with :func:`save_vectorizer`."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"TF-IDF vectorizer file not found: {in_path}")
    obj = joblib.load(in_path)
    if isinstance(obj, TfidfFeatureExtractor):
        return obj._require_fitted()
    if not isinstance(obj, TfidfVectorizer) or not hasattr(obj, "vocabulary_"):
        raise TypeError(f"Loaded object from {in_path} is not a fitted TfidfVectorizer.")
    return obj


def save_sparse_matrix(matrix: sp.spmatrix, path: str | Path) -> Path:
    """Persist a sparse feature matrix in compressed CSR ``.npz`` format."""
    if not sp.issparse(matrix):
        raise TypeError(f"Expected a scipy sparse matrix, got {type(matrix).__name__}.")
    csr = sp.csr_matrix(matrix)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out_path, csr, compressed=True)
    return out_path


def load_sparse_matrix(path: str | Path) -> sp.csr_matrix:
    """Load a compressed CSR ``.npz`` sparse matrix from ``path``."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Sparse matrix file not found: {in_path}")
    mat = sp.load_npz(in_path)
    return sp.csr_matrix(mat)


def validate_tfidf_outputs(
    X_train: sp.spmatrix,
    X_val: sp.spmatrix,
    X_test: sp.spmatrix,
    vectorizer: TfidfVectorizer,
    expected_train_rows: int,
    expected_val_rows: int,
    expected_test_rows: int,
) -> dict[str, Any]:
    """Validate shapes, sparsity format, finiteness, and training-only vocabulary support."""
    errors: list[str] = []

    if not hasattr(vectorizer, "vocabulary_") or not vectorizer.vocabulary_:
        errors.append("Vectorizer has no fitted vocabulary_.")
        vocab_size = 0
    else:
        vocab_size = int(len(vectorizer.vocabulary_))

    splits = {
        "train": (X_train, expected_train_rows),
        "val": (X_val, expected_val_rows),
        "test": (X_test, expected_test_rows),
    }

    split_stats: dict[str, dict[str, Any]] = {}
    for name, (mat, expected_rows) in splits.items():
        if not isinstance(mat, sp.csr_matrix):
            errors.append(f"X_{name} must be scipy.sparse.csr_matrix, got {type(mat).__name__}.")
            continue
        rows, cols = mat.shape
        if rows != expected_rows:
            errors.append(f"X_{name} row count {rows} != expected {expected_rows}.")
        if vocab_size and cols != vocab_size:
            errors.append(f"X_{name} feature count {cols} != vocabulary size {vocab_size}.")
        if mat.nnz > 0 and not np.isfinite(mat.data).all():
            errors.append(f"X_{name} contains non-finite (NaN/Inf) TF-IDF values.")
        total_cells = rows * cols
        density = (mat.nnz / total_cells) if total_cells > 0 else 0.0
        split_stats[name] = {
            "shape": [int(rows), int(cols)],
            "format": mat.format,
            "dtype": str(mat.dtype),
            "nnz": int(mat.nnz),
            "density": round(float(density), 8),
            "sparsity_pct": round(float((1.0 - density) * 100.0), 6) if total_cells > 0 else 100.0,
        }

    # Mathematical training-only vocabulary support check:
    # Every term in vocabulary_ MUST appear in at least 1 training document (and >= min_df if int).
    zero_train_support_terms = 0
    below_min_df_terms = 0
    if isinstance(X_train, sp.csr_matrix) and vocab_size > 0 and X_train.shape[1] == vocab_size:
        col_nnz = X_train.getnnz(axis=0)
        zero_train_support_terms = int((col_nnz == 0).sum())
        if zero_train_support_terms > 0:
            errors.append(
                f"Detected {zero_train_support_terms} vocabulary term(s) with 0 occurrences in X_train; "
                "possible cross-split vocabulary leakage."
            )
        if isinstance(vectorizer.min_df, int) and vectorizer.min_df > 1:
            below_min_df_terms = int((col_nnz < vectorizer.min_df).sum())
            if below_min_df_terms > 0:
                errors.append(
                    f"Detected {below_min_df_terms} vocabulary term(s) below min_df={vectorizer.min_df} in X_train."
                )

    is_valid = len(errors) == 0
    return {
        "is_valid": is_valid,
        "status": "PASSED" if is_valid else "FAILED",
        "errors": errors,
        "vocabulary_size": vocab_size,
        "zero_train_support_terms": zero_train_support_terms,
        "below_min_df_terms": below_min_df_terms,
        "splits": split_stats,
    }


def check_oov_terms_not_in_vocabulary(
    train_texts: Sequence[str] | Iterable[str],
    eval_texts: Sequence[str] | Iterable[str],
    vectorizer: TfidfVectorizer,
    max_samples_to_report: int = 10,
) -> dict[str, Any]:
    """Verify explicitly that terms unique to ``eval_texts`` do not appear in ``vectorizer.vocabulary_``.

    Intended for leakage auditing in tests and verification checks.
    """
    analyzer = vectorizer.build_analyzer()
    train_terms: set[str] = set()
    for doc in _prepare_texts(train_texts, allow_empty=True):
        train_terms.update(analyzer(doc))

    eval_only_terms: set[str] = set()
    for doc in _prepare_texts(eval_texts, allow_empty=True):
        for term in analyzer(doc):
            if term not in train_terms:
                eval_only_terms.add(term)

    vocab = vectorizer.vocabulary_
    leaked_terms = sorted(t for t in eval_only_terms if t in vocab)
    return {
        "train_analyzer_term_count": int(len(train_terms)),
        "eval_only_term_count": int(len(eval_only_terms)),
        "leaked_term_count": int(len(leaked_terms)),
        "leaked_term_samples": leaked_terms[:max_samples_to_report],
        "no_leakage": len(leaked_terms) == 0,
    }
