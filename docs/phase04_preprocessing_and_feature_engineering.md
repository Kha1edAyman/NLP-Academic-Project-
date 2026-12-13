# Phase 04 Documentation — Text Preprocessing & Feature Engineering

- **Project:** Amazon Reviews Sentiment Analysis
- **Phase:** Phase 04 — Text Cleaning, Tokenization & Leakage-Safe TF-IDF Vectorization
- **Configuration Source:** [`configs/data_config.yaml`](../configs/data_config.yaml)
- **Source Modules:**
  - [`src/preprocessing/cleaning.py`](../src/preprocessing/cleaning.py)
  - [`src/preprocessing/tokenizer.py`](../src/preprocessing/tokenizer.py)
  - [`src/features/vectorizer.py`](../src/features/vectorizer.py)
  - [`src/preprocessing/text_processor.py`](../src/preprocessing/text_processor.py)
- **CLI Entrypoint:** [`scripts/run_phase04.py`](../scripts/run_phase04.py)
- **Notebook:** [`notebooks/04_data_preprocessing.ipynb`](../notebooks/04_data_preprocessing.ipynb)
- **Automated Tests:** [`tests/test_preprocessing.py`](../tests/test_preprocessing.py)

---

## 1. Pipeline Architecture & Leakage-Safety Contract

Phase 04 consumes the leakage-safe, group-aware Phase 03 splits (`train.parquet`, `val.parquet`, `test.parquet`) via [`src/data/phase03_pipeline.py`](../src/data/phase03_pipeline.py) (`load_phase03_splits()`) without ever modifying or overwriting any Phase 03 artifact on disk.

```text
Phase 03 Splits (train / val / test)  [READ-ONLY, SHA-256 verified]
        │
        ▼
[1] Deterministic Text Cleaning (src/preprocessing/cleaning.py)
        │  - Preserves raw "Text" untouched
        │  - Appends "cleaned_text" independently per split
        ▼
[2] Negation-Safe Tokenization & Diagnostics (src/preprocessing/tokenizer.py)
        │  - Streams token counts & length percentiles per split
        │  - Measures val/test OOV token rates against train vocabulary (read-only)
        ▼
[3] TF-IDF Vectorization (src/features/vectorizer.py)
        │  - fit_transform() on TRAIN ONLY
        │  - transform() ONLY on VALIDATION and TEST
        ▼
[4] Integrity & Leakage Verification (src/preprocessing/text_processor.py)
        │  - Row count == input count; ID & label alignment == 100%
        │  - Raw Text equality == 100%; CSR finiteness & zero train-support check == 0
        ▼
Phase 04 Persisted Artifacts (DataSet/processed/phase04/ + reports/metrics/)
```

---

## 2. Deterministic Text Cleaning (`src/preprocessing/cleaning.py`)

Guided by Phase 02 EDA findings (`25.92%` HTML tags, `0.33%` HTML entities, `2.07%` URLs, `1.71%` elongated words, `34.96%` numeric digits), `TextCleaningConfig` applies a stateless, deterministic pipeline in `clean_text()` / `clean_texts()` / `clean_dataframe()`:

1. **Missing & Non-String Handling:** Safely detects `None`, `np.nan`, and `pd.NA` (`missing_text_policy`: `"empty"` default or `"raise"`) and non-string values (`non_string_policy`: `"coerce"`, `"empty"`, or `"raise"`).
2. **Unicode Normalization:** Applies `NFKC` normalization (consistent with Phase 03).
3. **HTML Entity Decoding & Tag Stripping:** Calls `html.unescape()` (`decode_html_entities=True`), removes HTML comments, and replaces HTML tags (`<br />`, `<p>`, `<a ...>`, etc.) with a space `" "` so adjacent words (e.g., `Good<br />product`) never merge, while preserving non-tag tokens such as `<3`.
4. **Control Character Removal:** Replaces `\x00-\x1f`, `\x7f-\x9f`, and `\ufffd` with spaces.
5. **URL & Email Handling:** Configurable `url_policy` and `email_policy` (`"remove"` default, `"placeholder"`, or `"keep"`).
6. **Lowercasing & Contraction Expansion:** Lowercases text (`lowercase=True`), normalizes apostrophe variants, expands English contractions (`"don't" -> "do not"`, `"can't" -> "cannot"`, `"isn't" -> "is not"`, etc.) and strips possessive `'s` *before* punctuation handling so sentiment-bearing negations remain intact.
7. **Elongated Character Normalization:** Caps repetitions of 3+ consecutive letters (`max_char_repeat=2`, e.g., `"sooooo" -> "soo"`, `"goooood" -> "good"`).
8. **Punctuation & Whitespace:** Replaces punctuation and underscores with spaces (`punctuation_policy="space"` so hyphenated/slashed phrases like `"well-made"` stay separate tokens), preserves digits by default (`remove_numbers=False` so `"5 stars"` remains informative), and collapses/strips whitespace.
9. **Immutability & Positional Safety:** Input DataFrames are never mutated, `output_column` cannot equal `source_column`, and non-unique DataFrame indices are handled safely.

---

## 3. Tokenization (`src/preprocessing/tokenizer.py`)

`ConfigurableTokenizer` provides a picklable, deterministic tokenizer driven by `TokenizerConfig`:
- **Default Strategy:** `regex` (`(?u)[^\W_]+(?:'[^\W_]+)?`), supporting `whitespace` as an alternative.
- **Negation-Safe Stopword Policy:** `remove_stopwords` defaults to `false` so downstream TF-IDF n-grams (`"not good"`, `"never works"`) retain full context. When `remove_stopwords=true` and `preserve_negations=true`, `NEGATION_WORDS` (`no`, `not`, `nor`, `never`, `neither`, `cannot`, `without`, etc.) are explicitly exempted from removal.
- **Streaming Statistics (`summarize_texts_tokens`):** Computes per-split `token_count` and length percentiles without holding all token lists in memory simultaneously.

---

## 4. TF-IDF Vectorization & Leakage Verification (`src/features/vectorizer.py`)

Configured under `feature_engineering.tfidf` in `configs/data_config.yaml`:
- **`ngram_range`:** `[1, 2]` (unigrams + bigrams)
- **`min_df`:** `5`
- **`max_df`:** `0.95`
- **`max_features`:** `100,000`
- **`sublinear_tf`:** `true`
- **`norm`:** `"l2"`
- **`use_idf` / `smooth_idf`:** `true` / `true`
- **`stop_words`:** `null` (also supports `"english_negation_safe"` or `"english"`)
- **`dtype`:** `"float32"`
- **Storage Format:** Compressed `scipy.sparse.csr_matrix` (`.npz`) + `joblib`-serialized `TfidfVectorizer`.

### Proof of Training-Only Fitting
1. `TfidfFeatureExtractor.fit_transform()` is called exclusively on `train_cleaned["cleaned_text"]` (`397,918` rows).
2. `TfidfFeatureExtractor.transform()` is called on `val_cleaned["cleaned_text"]` (`85,268` rows) and `test_cleaned["cleaned_text"]` (`85,268` rows) — guarded at runtime so `transform()` raises `RuntimeError` if unfitted.
3. `validate_tfidf_outputs()` verifies `(X_train.getnnz(axis=0) >= min_df).all()` across all `100,000` vocabulary columns (`zero_train_support_terms = 0`), mathematically proving that every term in `vocabulary_` originated in the training split and zero validation/test-only terms leaked into the vocabulary.

---

## 5. Verified Full-Dataset Results

Full metrics are stored in [`reports/metrics/phase04_preprocessing_summary.json`](../reports/metrics/phase04_preprocessing_summary.json).

| Split | Input Rows | Output Rows | Mean Raw Chars | Mean Cleaned Chars | Mean Tokens | P95 Tokens | OOV vs Train (%) | TF-IDF Shape | Non-Zero Entries | Sparsity (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **Train** | `397,918` | `397,918` | `437.57` | `417.62` | `81.77` | `223` | — | `(397918, 100000)` | `45,482,571` | `99.8857%` |
| **Val** | `85,268` | `85,268` | `432.50` | `412.88` | `80.89` | `217` | `0.1968%` | `(85268, 100000)` | `9,603,151` | `99.8874%` |
| **Test** | `85,268` | `85,268` | `433.66` | `413.99` | `81.09` | `220` | `0.1985%` | `(85268, 100000)` | `9,620,539` | `99.8872%` |

- **Empty before / empty after cleaning:** `0` / `0` across all splits.
- **Vocabulary size:** `100,000` (`float32` CSR matrices).
- **Phase 03 split SHA-256 verification:** Unchanged before and after Phase 04 execution.

---

## 6. Reproducibility & Handover Instructions (Phase 05+)

### Reproduce Phase 04 from CLI
```bash
python scripts/run_phase04.py
```

### Run Automated Tests
```bash
python -m pytest -v
# Or:
python -m unittest discover -s tests -v
```

### Consume Phase 04 Outputs in Phase 05 (Baselines & Traditional ML)
```python
from src.preprocessing.text_processor import (
    load_phase04_tfidf_data,
    load_phase04_cleaned_splits,
    load_phase04_metadata,
)

# Load CSR sparse matrices, int64 label arrays, and fitted TfidfVectorizer
X_train, X_val, X_test, y_train, y_val, y_test, vectorizer = load_phase04_tfidf_data()

# Or load cleaned DataFrames (preserving raw Text + cleaned_text + token_count)
train_df, val_df, test_df = load_phase04_cleaned_splits()
```
- **Target encoding:** `0 = Negative`, `1 = Neutral`, `2 = Positive` (`y_train`, `y_val`, `y_test`, `int64`).
- **Imbalance reminder:** Training split retains the `~10.41:1` Positive-to-Neutral imbalance; apply `class_weight="balanced"` or resampling strictly on `X_train, y_train` in Phase 05–06.
- **Generated Artifacts Directory:** `DataSet/processed/phase04/` (gitignored; contains `*_cleaned.parquet`, `X_*_tfidf.npz`, `y_*.npy`, `tfidf_vectorizer.joblib`, `phase04_metadata.json`).
