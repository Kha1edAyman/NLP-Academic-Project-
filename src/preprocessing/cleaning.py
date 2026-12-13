"""Deterministic, configurable text cleaning for Amazon Reviews (Phase 04).

This module implements non-destructive text cleaning designed specifically around
the text quality findings from Phase 02 EDA:

- Preserves the raw ``Text`` column untouched and never mutates input DataFrames.
- Uses strictly positional DataFrame indexing so non-unique indices are handled safely.
- Decodes HTML entities (``&amp;``, ``&quot;``, etc.) and removes HTML tags
  (e.g., ``<br />``, ``<a>``) by substituting spaces so adjacent words never merge.
- Handles URLs and email addresses via explicit configurable policies
  (``"remove"``, ``"placeholder"``, or ``"keep"``).
- Expands common English contractions (e.g., ``"don't" -> "do not"``) before
  punctuation handling so sentiment-bearing negations are preserved.
- Optionally normalizes elongated character repetitions (e.g., ``"goooood" -> "good"``)
  and controls digit/punctuation/whitespace handling deterministically.
"""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.data.loader import DEFAULT_CONFIG_PATH, load_data_config

logger = logging.getLogger(__name__)

VALID_UNICODE_FORMS: frozenset[str | None] = frozenset({None, "NFC", "NFKC", "NFKD", "NFD"})
VALID_URL_EMAIL_POLICIES: frozenset[str] = frozenset({"remove", "placeholder", "keep"})
VALID_PUNCTUATION_POLICIES: frozenset[str] = frozenset({"space", "remove", "keep"})
VALID_MISSING_POLICIES: frozenset[str] = frozenset({"empty", "raise"})
VALID_NON_STRING_POLICIES: frozenset[str] = frozenset({"coerce", "empty", "raise"})
VALID_EMPTY_AFTER_POLICIES: frozenset[str] = frozenset({"keep", "placeholder", "raise"})

# Control & replacement characters (keeps standard ASCII printable & Unicode text).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\ufffd]+")
# HTML comments and real HTML tags starting with an ASCII letter (preserves "<3" or "3 < 5").
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:-]*(?:\s+[^<>]*)?/?>")
# URLs and emails
_URL_RE = re.compile(
    r"(?:https?://|ftp://|www\.)[^\s<>\"'\)\]]+",
    flags=re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    flags=re.IGNORECASE,
)
_APOSTROPHE_VARIANTS_RE = re.compile(r"[\u2018\u2019\u02bc\u2032`]")
_APOSTROPHE_TOKEN_RE = re.compile(r"\b[a-zA-Z0-9]+(?:'[a-zA-Z]+)+\b")
_WHITESPACE_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"\d+")
# Punctuation / symbols excluding alphanumeric and whitespace
_NON_WORD_SPACE_RE = re.compile(r"[^\w\s]+")
_UNDERSCORE_RE = re.compile(r"_+")

# Explicit English contraction map (lowercase keys). Ordered longest-first at compile time.
CONTRACTION_MAP: dict[str, str] = {
    "ain't": "is not",
    "aren't": "are not",
    "can't": "cannot",
    "can't've": "cannot have",
    "could've": "could have",
    "couldn't": "could not",
    "couldn't've": "could not have",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hadn't've": "had not have",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'd've": "he would have",
    "he'll": "he will",
    "he's": "he is",
    "here's": "here is",
    "how'd": "how did",
    "how'll": "how will",
    "how's": "how is",
    "i'd": "i would",
    "i'd've": "i would have",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it'd": "it would",
    "it'll": "it will",
    "it's": "it is",
    "let's": "let us",
    "ma'am": "madam",
    "might've": "might have",
    "mightn't": "might not",
    "must've": "must have",
    "mustn't": "must not",
    "needn't": "need not",
    "o'clock": "oclock",
    "shan't": "shall not",
    "she'd": "she would",
    "she'll": "she will",
    "she's": "she is",
    "should've": "should have",
    "shouldn't": "should not",
    "shouldn't've": "should not have",
    "that'd": "that would",
    "that'll": "that will",
    "that's": "that is",
    "there'd": "there would",
    "there'll": "there will",
    "there's": "there is",
    "they'd": "they would",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "wasn't": "was not",
    "we'd": "we would",
    "we'll": "we will",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what'll": "what will",
    "what're": "what are",
    "what's": "what is",
    "what've": "what have",
    "when's": "when is",
    "where'd": "where did",
    "where's": "where is",
    "who'll": "who will",
    "who's": "who is",
    "who've": "who have",
    "why's": "why is",
    "won't": "will not",
    "won't've": "will not have",
    "would've": "would have",
    "wouldn't": "would not",
    "wouldn't've": "would not have",
    "y'all": "you all",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have",
}


@dataclass(frozen=True)
class TextCleaningConfig:
    """Centralized, validated configuration for Phase 04 text cleaning."""

    source_column: str = "Text"
    output_column: str = "cleaned_text"
    allow_overwrite: bool = False
    unicode_form: str | None = "NFKC"
    decode_html_entities: bool = True
    remove_html_tags: bool = True
    url_policy: str = "remove"
    url_placeholder: str = "urltoken"
    email_policy: str = "remove"
    email_placeholder: str = "emailtoken"
    remove_control_chars: bool = True
    lowercase: bool = True
    expand_contractions: bool = True
    normalize_elongated: bool = True
    max_char_repeat: int = 2
    remove_numbers: bool = False
    punctuation_policy: str = "space"
    collapse_whitespace: bool = True
    strip_whitespace: bool = True
    missing_text_policy: str = "empty"
    non_string_policy: str = "coerce"
    empty_after_cleaning_policy: str = "keep"
    empty_placeholder: str = "emptytoken"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all cleaning parameters and policies."""
        for attr in ("source_column", "output_column"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Configuration field '{attr}' must be a non-empty string.")

        if self.source_column == self.output_column:
            raise ValueError(
                "output_column must differ from source_column so raw text is always preserved."
            )

        if self.unicode_form not in VALID_UNICODE_FORMS:
            raise ValueError(
                f"Unsupported unicode_form {self.unicode_form!r}; "
                f"expected one of {sorted(x for x in VALID_UNICODE_FORMS if x is not None)} or None."
            )

        if self.url_policy not in VALID_URL_EMAIL_POLICIES:
            raise ValueError(
                f"Unsupported url_policy {self.url_policy!r}; "
                f"expected one of {sorted(VALID_URL_EMAIL_POLICIES)}."
            )
        if self.email_policy not in VALID_URL_EMAIL_POLICIES:
            raise ValueError(
                f"Unsupported email_policy {self.email_policy!r}; "
                f"expected one of {sorted(VALID_URL_EMAIL_POLICIES)}."
            )
        if self.punctuation_policy not in VALID_PUNCTUATION_POLICIES:
            raise ValueError(
                f"Unsupported punctuation_policy {self.punctuation_policy!r}; "
                f"expected one of {sorted(VALID_PUNCTUATION_POLICIES)}."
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
        if self.empty_after_cleaning_policy not in VALID_EMPTY_AFTER_POLICIES:
            raise ValueError(
                f"Unsupported empty_after_cleaning_policy {self.empty_after_cleaning_policy!r}; "
                f"expected one of {sorted(VALID_EMPTY_AFTER_POLICIES)}."
            )
        if isinstance(self.max_char_repeat, bool) or not isinstance(self.max_char_repeat, int):
            raise ValueError(f"max_char_repeat must be an int, got {self.max_char_repeat!r}.")
        if self.max_char_repeat < 1:
            raise ValueError(f"max_char_repeat must be >= 1, got {self.max_char_repeat}.")

        if self.url_policy == "placeholder" and not str(self.url_placeholder).strip():
            raise ValueError("url_placeholder must be non-empty when url_policy='placeholder'.")
        if self.email_policy == "placeholder" and not str(self.email_placeholder).strip():
            raise ValueError("email_placeholder must be non-empty when email_policy='placeholder'.")
        if self.empty_after_cleaning_policy == "placeholder" and not str(self.empty_placeholder).strip():
            raise ValueError(
                "empty_placeholder must be non-empty when empty_after_cleaning_policy='placeholder'."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return {
            "source_column": self.source_column,
            "output_column": self.output_column,
            "allow_overwrite": bool(self.allow_overwrite),
            "unicode_form": self.unicode_form,
            "decode_html_entities": bool(self.decode_html_entities),
            "remove_html_tags": bool(self.remove_html_tags),
            "url_policy": self.url_policy,
            "url_placeholder": self.url_placeholder,
            "email_policy": self.email_policy,
            "email_placeholder": self.email_placeholder,
            "remove_control_chars": bool(self.remove_control_chars),
            "lowercase": bool(self.lowercase),
            "expand_contractions": bool(self.expand_contractions),
            "normalize_elongated": bool(self.normalize_elongated),
            "max_char_repeat": int(self.max_char_repeat),
            "remove_numbers": bool(self.remove_numbers),
            "punctuation_policy": self.punctuation_policy,
            "collapse_whitespace": bool(self.collapse_whitespace),
            "strip_whitespace": bool(self.strip_whitespace),
            "missing_text_policy": self.missing_text_policy,
            "non_string_policy": self.non_string_policy,
            "empty_after_cleaning_policy": self.empty_after_cleaning_policy,
            "empty_placeholder": self.empty_placeholder,
        }


@dataclass
class CleaningResult:
    """Result container returned by :func:`clean_dataframe`."""

    df: pd.DataFrame
    stats: dict[str, Any]


def load_cleaning_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> TextCleaningConfig:
    """Load and validate ``preprocessing.cleaning`` settings from YAML config."""
    raw_cfg = load_data_config(config_path)
    pre_cfg = raw_cfg.get("preprocessing", {})
    if not isinstance(pre_cfg, dict) or "cleaning" not in pre_cfg:
        raise ValueError(f"Missing 'preprocessing.cleaning' section in {config_path}.")
    sec = pre_cfg["cleaning"] or {}
    if not isinstance(sec, dict):
        raise ValueError(f"Invalid 'preprocessing.cleaning' section in {config_path}.")

    return TextCleaningConfig(
        source_column=str(sec.get("source_column", "Text")),
        output_column=str(sec.get("output_column", "cleaned_text")),
        allow_overwrite=bool(sec.get("allow_overwrite", False)),
        unicode_form=sec.get("unicode_form", "NFKC"),
        decode_html_entities=bool(sec.get("decode_html_entities", True)),
        remove_html_tags=bool(sec.get("remove_html_tags", True)),
        url_policy=str(sec.get("url_policy", "remove")),
        url_placeholder=str(sec.get("url_placeholder", "urltoken")),
        email_policy=str(sec.get("email_policy", "remove")),
        email_placeholder=str(sec.get("email_placeholder", "emailtoken")),
        remove_control_chars=bool(sec.get("remove_control_chars", True)),
        lowercase=bool(sec.get("lowercase", True)),
        expand_contractions=bool(sec.get("expand_contractions", True)),
        normalize_elongated=bool(sec.get("normalize_elongated", True)),
        max_char_repeat=int(sec.get("max_char_repeat", 2)),
        remove_numbers=bool(sec.get("remove_numbers", False)),
        punctuation_policy=str(sec.get("punctuation_policy", "space")),
        collapse_whitespace=bool(sec.get("collapse_whitespace", True)),
        strip_whitespace=bool(sec.get("strip_whitespace", True)),
        missing_text_policy=str(sec.get("missing_text_policy", "empty")),
        non_string_policy=str(sec.get("non_string_policy", "coerce")),
        empty_after_cleaning_policy=str(sec.get("empty_after_cleaning_policy", "keep")),
        empty_placeholder=str(sec.get("empty_placeholder", "emptytoken")),
    )


def _is_missing_scalar(value: Any) -> bool:
    """Safely check whether a scalar value is None/NaN/pd.NA without crashing on containers."""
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


def _coerce_input_text(value: Any, config: TextCleaningConfig) -> str:
    """Convert raw input value to string according to missing/non-string policies."""
    if _is_missing_scalar(value):
        if config.missing_text_policy == "raise":
            raise ValueError("Encountered missing (None/NaN) text value during cleaning.")
        return ""
    if isinstance(value, str):
        return value
    if config.non_string_policy == "raise":
        raise TypeError(
            f"Expected string text value, got {type(value).__name__} ({value!r})."
        )
    if config.non_string_policy == "empty":
        return ""
    return str(value)


def _expand_contraction_match(match: re.Match[str]) -> str:
    """Expand a matched contraction or possessive using CONTRACTION_MAP."""
    token = match.group(0)
    low = token.lower()
    expanded = CONTRACTION_MAP.get(low)
    if expanded is not None:
        if token.isupper():
            return expanded.upper()
        if token[0].isupper():
            return expanded[0].upper() + expanded[1:]
        return expanded
    if low.endswith("n't") and len(low) > 3:
        return token[:-3] + (" NOT" if token.isupper() else " not")
    if low.endswith("'s") and len(low) > 2:
        return token[:-2]
    return token


def _clean_single_str(
    raw: str,
    config: TextCleaningConfig,
    elongated_re: re.Pattern[str] | None,
    elongated_repl: str,
) -> str:
    """Apply deterministic cleaning transformations to a non-null string."""
    s = raw

    if config.unicode_form is not None and s and not s.isascii():
        s = unicodedata.normalize(config.unicode_form, s)

    if config.decode_html_entities and "&" in s:
        s = html.unescape(s)

    if config.remove_control_chars and s:
        s = _CONTROL_CHARS_RE.sub(" ", s)

    if config.remove_html_tags and "<" in s:
        s = _HTML_COMMENT_RE.sub(" ", s)
        s = _HTML_TAG_RE.sub(" ", s)

    if config.url_policy != "keep" and s and ("://" in s or "www." in s or "WWW." in s):
        repl = " " if config.url_policy == "remove" else f" {config.url_placeholder} "
        s = _URL_RE.sub(repl, s)

    if config.email_policy != "keep" and "@" in s:
        repl = " " if config.email_policy == "remove" else f" {config.email_placeholder} "
        s = _EMAIL_RE.sub(repl, s)

    if config.lowercase and s:
        s = s.lower()

    if config.expand_contractions and s:
        if not s.isascii() or "`" in s:
            s = _APOSTROPHE_VARIANTS_RE.sub("'", s)
        if "'" in s:
            s = _APOSTROPHE_TOKEN_RE.sub(_expand_contraction_match, s)

    if config.normalize_elongated and elongated_re is not None and s:
        s = elongated_re.sub(elongated_repl, s)

    if config.remove_numbers and s:
        s = _DIGITS_RE.sub(" ", s)

    if config.punctuation_policy == "space" and s:
        s = _NON_WORD_SPACE_RE.sub(" ", s)
        if "_" in s:
            s = _UNDERSCORE_RE.sub(" ", s)
    elif config.punctuation_policy == "remove" and s:
        s = _NON_WORD_SPACE_RE.sub("", s)
        if "_" in s:
            s = _UNDERSCORE_RE.sub("", s)

    if config.collapse_whitespace and s:
        s = _WHITESPACE_RE.sub(" ", s)

    if config.strip_whitespace and s:
        s = s.strip()

    if not s:
        if config.empty_after_cleaning_policy == "raise":
            raise ValueError(
                f"Text became empty after cleaning (original={raw!r})."
            )
        if config.empty_after_cleaning_policy == "placeholder":
            return config.empty_placeholder

    return s


def _build_elongated_regex(config: TextCleaningConfig) -> tuple[re.Pattern[str] | None, str]:
    """Compile the elongated-character regex and replacement for ``config.max_char_repeat``."""
    if not config.normalize_elongated:
        return None, ""
    return (
        re.compile(rf"([a-zA-Z])\1{{{config.max_char_repeat},}}"),
        r"\1" * config.max_char_repeat,
    )


def clean_text(text: Any, config: TextCleaningConfig | None = None) -> str:
    """Clean a single review string deterministically using ``config``."""
    cfg = config if config is not None else TextCleaningConfig()
    raw = _coerce_input_text(text, cfg)
    elongated_re, elongated_repl = _build_elongated_regex(cfg)
    return _clean_single_str(raw, cfg, elongated_re, elongated_repl)


def clean_texts(
    texts: Iterable[Any],
    config: TextCleaningConfig | None = None,
) -> list[str]:
    """Clean an iterable of review texts deterministically.

    Uses a per-call pure memoization cache on identical raw strings because cleaning
    is strictly stateless and deterministic, accelerating repeated-review batches
    without altering outputs.
    """
    cfg = config if config is not None else TextCleaningConfig()
    elongated_re, elongated_repl = _build_elongated_regex(cfg)
    cache: dict[str, str] = {}
    cleaned: list[str] = []

    for item in texts:
        raw = _coerce_input_text(item, cfg)
        cached = cache.get(raw)
        if cached is not None:
            cleaned.append(cached)
            continue
        out = _clean_single_str(raw, cfg, elongated_re, elongated_repl)
        if len(cache) < 250_000:
            cache[raw] = out
        cleaned.append(out)

    return cleaned


def clean_dataframe(
    df: pd.DataFrame,
    config: TextCleaningConfig | None = None,
) -> CleaningResult:
    """Return a copy of ``df`` with ``config.output_column`` appended.

    - Never mutates ``df`` or modifies ``config.source_column``.
    - Operates positionally so DataFrames with non-unique indices work cleanly.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    cfg = config if config is not None else TextCleaningConfig()
    if cfg.source_column not in df.columns:
        raise ValueError(
            f"Source text column '{cfg.source_column}' not found in DataFrame columns "
            f"{list(df.columns)}."
        )
    if cfg.output_column in df.columns and not cfg.allow_overwrite:
        raise ValueError(
            f"Target output column '{cfg.output_column}' already exists in DataFrame and "
            "allow_overwrite=False."
        )

    raw_values = df[cfg.source_column].tolist()
    cleaned_values = clean_texts(raw_values, config=cfg)

    out_df = df.copy(deep=False)
    out_df[cfg.output_column] = pd.Series(cleaned_values, index=df.index, dtype="object")

    n_rows = len(out_df)
    empty_before = sum(1 for v in raw_values if _is_missing_scalar(v) or (isinstance(v, str) and not v.strip()))
    empty_after = sum(1 for c in cleaned_values if not c)
    changed_count = sum(
        1
        for r, c in zip(raw_values, cleaned_values)
        if (r if isinstance(r, str) else "") != c
    )

    stats = {
        "row_count": int(n_rows),
        "source_column": cfg.source_column,
        "output_column": cfg.output_column,
        "empty_or_missing_before_count": int(empty_before),
        "empty_after_cleaning_count": int(empty_after),
        "modified_row_count": int(changed_count),
        "mean_raw_char_length": round(
            float(np.mean([len(v) if isinstance(v, str) else 0 for v in raw_values])) if n_rows else 0.0,
            4,
        ),
        "mean_cleaned_char_length": round(
            float(np.mean([len(c) for c in cleaned_values])) if n_rows else 0.0,
            4,
        ),
    }

    return CleaningResult(df=out_df, stats=stats)
