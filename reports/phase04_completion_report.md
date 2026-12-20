# Phase 04 Completion Report — Text Preprocessing & Feature Engineering

- **Project:** Amazon Reviews Sentiment Analysis (NLP Academic Project)
- **Phase:** Phase 04 — Text Preprocessing & Feature Engineering
- **Branch:** `feature/preprocessing`
- **Base / HEAD Commit:** `a8569ad1c08cfd25454f09bf16ef85372a0543da` (identical to `origin/develop`)
- **Report Path:** `reports/phase04_completion_report.md`
- **Documentation:** [`docs/phase04_preprocessing_and_feature_engineering.md`](../docs/phase04_preprocessing_and_feature_engineering.md)
- **Date:** 2026-12-13

---

## 1. Executive Summary

Phase 04 (Text Cleaning, Tokenization, and Leakage-Safe TF-IDF Vectorization) has been implemented, integrated with Phase 03, executed end-to-end on the full `568,454`-row Amazon Customer Reviews splits (`397,918` train / `85,268` val / `85,268` test), verified through both CLI and Jupyter notebook execution, and validated with `59` automated unit, leakage-proof, and integration tests (`59/59` passing under both `python -m pytest -v` and `python -m unittest discover -s tests -v`).

### Acceptance Criteria Verification Matrix

| Criterion | Status | Verification Evidence |
|---|---|---|
| Correct existing branch used (`feature/preprocessing`) | **PASS** | `git branch` confirms `* feature/preprocessing` |
| No new branch created | **PASS** | Branch list unchanged; no `git checkout -b` / `git branch` creation performed |
| Latest `develop` safely integrated | **PASS** | `git rev-list --left-right --count origin/develop...HEAD` = `0 0` (`a8569ad`) |
| Phase 03 APIs inspected and reused | **PASS** | `run_phase04_pipeline` calls `load_phase03_splits()` and `load_splitting_config()` |
| Raw `Text` preserved | **PASS** | `_series_exact_equal` verified `True` on all 3 splits; verified on reloaded Parquets |
| `cleaned_text` produced correctly | **PASS** | `cleaned_text` populated across all `568,454` rows; `0` empty after cleaning |
| Cleaning is configurable & deterministic | **PASS** | `TextCleaningConfig` loaded from `configs/data_config.yaml`; determinism verified in tests |
| Tokenization works correctly | **PASS** | `ConfigurableTokenizer` + streaming `summarize_texts_tokens` verified across all splits |
| TF-IDF fits training only | **PASS** | `TfidfFeatureExtractor.fit_transform()` called strictly on `train` (`397,918` rows) |
| Validation and test use transform only | **PASS** | `TfidfFeatureExtractor.transform()` called on `val` and `test`; runtime guard before `fit()` |
| No cross-split vocabulary leakage | **PASS** | `zero_train_support_terms = 0` on full dataset; OOV sentinel & reference-IDF tests pass |
| Sparse matrices saved correctly | **PASS** | `scipy.sparse.save_npz` CSR `.npz` matrices saved & reloaded cleanly |
| Vectorizer saved and reloadable | **PASS** | `tfidf_vectorizer.joblib` (`3.56 MB`) saved & reloaded via `joblib.load` / `load_vectorizer` |
| Metadata saved correctly | **PASS** | `phase04_metadata.json` & `phase04_preprocessing_summary.json` saved with SHA-256 & shapes |
| Original Phase 03 splits untouched | **PASS** | SHA-256 of `train.parquet`, `val.parquet`, `test.parquet`, `phase03_metadata.json` identical before/after |
| Output row counts match input counts | **PASS** | `397,918` / `85,268` / `85,268` (`568,454` total) exact match across Parquet, `.npz`, `.npy` |
| Label alignment verified | **PASS** | `np.array_equal(y_split, df["label"])` and ID alignment verified across all 3 splits |
| CLI works | **PASS** | `python scripts/run_phase04.py` succeeded (`rc=0`) on full dataset and in temp-dir test |
| Notebook completed | **PASS** | `notebooks/04_data_preprocessing.ipynb` implemented with 11 cells & 2 saved figures |
| Notebook execution verified | **PASS** | `jupyter nbconvert --to notebook --execute --inplace` succeeded (`rc=0`, 189,014 bytes) |
| Documentation completed | **PASS** | `docs/phase04_preprocessing_and_feature_engineering.md` created |
| Automated tests completed | **PASS** | `19` comprehensive tests in `tests/test_preprocessing.py` |
| Full previous test suite passes | **PASS** | `16` (`test_data.py`) + `24` (`test_phase03.py`) = `40/40` passing |
| New tests pass | **PASS** | `19/19` (`test_preprocessing.py`) passing (`59/59` total) |
| No accidental large files tracked | **PASS** | Large `.parquet`, `.npz`, `.npy`, `.joblib` artifacts live in gitignored `DataSet/processed/phase04/` |
| No unrelated files modified | **PASS** | Only Phase 04 files + `configs/data_config.yaml` Phase 04 sections touched |
| Independent self-review completed | **PASS** | Reviewed regex runtime, `pd.NA` equality, `sklearn` stopword types, memory footprint, CLI flags |
| All discovered Phase 04 bugs fixed | **PASS** | All 6 discovered issues fixed and verified by regression tests |

---

## 2. Files Created & Modified

### Exact Files Created
| File | Purpose |
|---|---|
| `scripts/run_phase04.py` | CLI entrypoint (`--config`, `--project-root`, `--no-save`) executing `run_phase04_pipeline` and printing a structured summary. |
| `docs/phase04_preprocessing_and_feature_engineering.md` | Technical documentation covering cleaning, tokenization, TF-IDF config, leakage proof, full-dataset metrics, and Phase 05 handover APIs. |
| `reports/metrics/phase04_preprocessing_summary.json` | Machine-readable JSON summary of configs, input/output row counts, cleaning stats, token stats, OOV rates, TF-IDF shapes, and validation checks. |
| `reports/figures/04_cleaning_and_token_lengths.png` | Visualization comparing raw vs. cleaned character length and training token-length percentiles (`P50`, `P95`, `P99`). |
| `reports/figures/04_tfidf_top_features.png` | Visualization of top 15 unigrams and top 15 bigrams by mean training TF-IDF weight. |
| `reports/phase04_completion_report.md` | This mandatory Phase 04 completion & review report. |

### Exact Files Modified
| File | Purpose |
|---|---|
| `configs/data_config.yaml` | Appended `preprocessing` (`cleaning`, `tokenizer`) and `feature_engineering` (`tfidf`, output paths) sections without altering any Phase 01–03 config keys. |
| `src/preprocessing/cleaning.py` | Implemented `TextCleaningConfig`, `load_cleaning_config`, `clean_text`, `clean_texts`, `clean_dataframe`, and `CleaningResult` (previously empty placeholder). |
| `src/preprocessing/tokenizer.py` | Implemented `TokenizerConfig`, `load_tokenizer_config`, `ConfigurableTokenizer`, `get_default_stopwords`, `tokenize_text`, `tokenize_texts`, `compute_token_statistics`, and `summarize_texts_tokens` (previously empty placeholder). |
| `src/features/vectorizer.py` | Implemented `TfidfConfig`, `load_tfidf_config`, `TfidfFeatureExtractor`, `build_tfidf_vectorizer`, `save_vectorizer`, `load_vectorizer`, `save_sparse_matrix`, `load_sparse_matrix`, `validate_tfidf_outputs`, and `check_oov_terms_not_in_vocabulary` (previously empty placeholder). |
| `src/preprocessing/text_processor.py` | Implemented `Phase04Config`, `load_phase04_config`, `run_phase04_pipeline`, `save_phase04_artifacts`, `load_phase04_cleaned_splits`, `load_phase04_tfidf_data`, and `load_phase04_metadata` (previously empty placeholder). |
| `notebooks/04_data_preprocessing.ipynb` | Implemented and freshly executed the 11-cell Phase 04 notebook (previously empty placeholder). |
| `tests/test_preprocessing.py` | Implemented 19 unit, leakage-proof, and end-to-end integration tests for Phase 04 (previously empty placeholder). |

---

## 3. Pipeline Architecture & Module Behavior

### Pipeline Architecture
1. **Input Loading (`src.data.phase03_pipeline.load_phase03_splits`):** Reads `DataSet/processed/{train,val,test}.parquet` read-only and captures pre-run SHA-256 hashes of all Phase 03 files.
2. **Input Disjointness Guard (`_validate_input_splits`):** Verifies required columns (`Text`, `Id`, `label`), non-empty splits, zero missing labels, zero cross-split `Id` overlaps, and zero cross-split `text_group_id` overlaps.
3. **Cleaning (`src.preprocessing.cleaning.clean_dataframe`):** Cleans `Text` independently per split into `cleaned_text` while keeping raw `Text` and input DataFrames untouched.
4. **Streaming Tokenization (`src.preprocessing.tokenizer.summarize_texts_tokens`):** Computes per-row `token_count`, split length percentiles, and val/test OOV token counts relative to training tokens without retaining ~46M token strings in RAM.
5. **TF-IDF Vectorization (`src.features.vectorizer.TfidfFeatureExtractor`):** Fits strictly on `train_cleaned["cleaned_text"]` (`fit_transform`) and transforms `val_cleaned["cleaned_text"]` and `test_cleaned["cleaned_text"]` (`transform`).
6. **Validation & Persistence (`save_phase04_artifacts`):** Verifies row counts, raw `Text` preservation, `Id` and `label` alignment, CSR finiteness, `zero_train_support_terms == 0`, and unchanged Phase 03 SHA-256 digests before persisting artifacts.

### Cleaning Behavior (`TextCleaningConfig`)
- `unicode_form="NFKC"`, `decode_html_entities=True`, `remove_html_tags=True` (replaces HTML tags and comments with spaces to prevent word merging such as `Good<br />product -> good product`, while preserving `<3`).
- `url_policy="remove"`, `email_policy="remove"`, `remove_control_chars=True`.
- `lowercase=True`, `expand_contractions=True` (normalizes apostrophe variants, expands `CONTRACTION_MAP` entries such as `don't -> do not`, `can't -> cannot`, and strips possessive `'s` before punctuation removal), `normalize_elongated=True` (`max_char_repeat=2`).
- `remove_numbers=False` (preserves numeric sentiment cues like `5 stars`), `punctuation_policy="space"`, `collapse_whitespace=True`, `strip_whitespace=True`.
- Edge-case policies: `missing_text_policy="empty"`, `non_string_policy="coerce"`, `empty_after_cleaning_policy="keep"`.

### Tokenization Behavior (`TokenizerConfig`)
- `strategy="regex"` with `token_pattern=r"(?u)[^\W_]+(?:'[^\W_]+)?"`, `lowercase=True`, `min_token_length=1`, `max_token_length=null`, `keep_numbers=True`.
- `remove_stopwords=False` by default so TF-IDF bigrams preserve negations (`"do not"`, `"not good"`). When `remove_stopwords=True` and `preserve_negations=True`, `NEGATION_WORDS` (`no`, `not`, `nor`, `never`, `neither`, `none`, `nothing`, `nowhere`, `hardly`, `barely`, `scarcely`, `cannot`, `without`, `n't`) are protected from stopword removal.

### TF-IDF Configuration (`TfidfConfig`)
- `ngram_range=(1, 2)`, `min_df=5`, `max_df=0.95`, `max_features=100000`, `sublinear_tf=True`, `norm="l2"`, `use_idf=True`, `smooth_idf=True`, `lowercase=True`, `stop_words=None`, `token_pattern=r"(?u)\b\w+\b"`, `use_custom_tokenizer=False`, `dtype="float32"`.

---

## 4. Proof That Vocabulary Fitting Used Training Only

1. **Code Path Guarantee:** `run_phase04_pipeline()` invokes `extractor.fit_transform(tr_cleaned["cleaned_text"].tolist())` exclusively on the training split, then invokes `extractor.transform(...)` on `val_cleaned` and `test_cleaned`. `TfidfFeatureExtractor.transform()` raises `RuntimeError` if called prior to `fit()`.
2. **Full-Dataset Mathematical Verification (`validate_tfidf_outputs`):** On the `397,918 × 100,000` training matrix, `X_train.getnnz(axis=0)` was checked across every column in `vectorizer.vocabulary_`:
   - `zero_train_support_terms = 0` (every single one of the `100,000` vocabulary terms appears in at least `min_df = 5` training documents; `below_min_df_terms = 0`). Any term occurring only in `val` or `test` would necessarily have `nnz == 0` in `X_train`.
3. **Notebook Sentinel Probe:** Transforming unseen OOV token `"zzzunseensentinelxyz123"` with the reloaded `tfidf_vectorizer.joblib` confirmed absence from `vocabulary_` and `nnz == 0`.
4. **Automated Leakage Unit Tests (`test_strict_no_cross_split_vocabulary_or_idf_leakage`):** Proved that unique `val`-only and `test`-only tokens are absent from `vocabulary_`, OOV documents yield `nnz == 0`, an independent `TfidfVectorizer` fitted on `train_texts` alone yields identical `vocabulary_` and `idf_` weights (whereas fitting on `train + val` alters both), and injecting a zero-train-support term fails validation.

---

## 5. Quantitative Results & Artifact Inventory

### Input & Output Row Counts
| Split | Phase 03 Input Rows | Phase 04 Cleaned Rows | TF-IDF Rows | Label Array Length | Empty After Cleaning |
|---|---:|---:|---:|---:|---:|
| **Train** | `397,918` | `397,918` | `397,918` | `397,918` | `0` |
| **Validation** | `85,268` | `85,268` | `85,268` | `85,268` | `0` |
| **Test** | `85,268` | `85,268` | `85,268` | `85,268` | `0` |
| **Total** | **`568,454`** | **`568,454`** | **`568,454`** | **`568,454`** | **`0`** |

### Tokenization & OOV Statistics
- **Train:** `32,537,207` total tokens, `93,741` unique tokens, `mean = 81.7686`, `median = 57.0`, `P95 = 223.0`, `P99 = 395.0`, `max = 3,453`.
- **Validation:** `6,897,054` total tokens, `46,245` unique tokens, `mean = 80.8868`, `val_oov_token_count = 13,574` (`0.1968%`).
- **Test:** `6,914,447` total tokens, `45,949` unique tokens, `mean = 81.0908`, `test_oov_token_count = 13,724` (`0.1985%`).

### TF-IDF Matrix Shapes, Vocabulary Size & Storage Format
- **Vocabulary Size:** `100,000`
- **Sparse Storage Format:** `scipy.sparse.csr_matrix` saved via compressed `scipy.sparse.save_npz(..., compressed=True)`, `dtype = float32`
  - `X_train`: `(397918, 100000)`, `nnz = 45,482,571`, `density = 0.00114301` (`99.8857%` sparse)
  - `X_val`: `(85268, 100000)`, `nnz = 9,603,151`, `density = 0.00112623` (`99.8874%` sparse)
  - `X_test`: `(85268, 100000)`, `nnz = 9,620,539`, `density = 0.00112827` (`99.8872%` sparse)

### Generated Artifact Locations (Gitignored `DataSet/processed/phase04/` + Tracked Metrics)
| Artifact | Location | Size (Bytes) | SHA-256 |
|---|---|---:|---|
| Cleaned Train Parquet | `DataSet/processed/phase04/train_cleaned.parquet` | `219,367,324` | `cc2d04661d8439f698a138128694309b23bd1883f8adbff059bdc922e06fa4ec` |
| Cleaned Val Parquet | `DataSet/processed/phase04/val_cleaned.parquet` | `47,119,080` | `3ab541cedee547fc85bc74e694c44b6955dc5e1e943cfdea7694f640ce7e12ca` |
| Cleaned Test Parquet | `DataSet/processed/phase04/test_cleaned.parquet` | `47,137,073` | `91f0da0671b5f84a18dbd9ca619620707dd356af9ea9ec0588ab5248c9adce64` |
| Train TF-IDF Matrix | `DataSet/processed/phase04/X_train_tfidf.npz` | `253,371,726` | `26253631a732f0fc2acefcb8b7183a1f93cdd6c92861dab23e783583697f013a` |
| Val TF-IDF Matrix | `DataSet/processed/phase04/X_val_tfidf.npz` | `52,712,872` | `2b7c0e963e881652e018ea7d7ded95d45fd6c3e04914377cfd293a84708f7563` |
| Test TF-IDF Matrix | `DataSet/processed/phase04/X_test_tfidf.npz` | `52,685,375` | `7bc00c10269b23bca5ba8edecb5d3fb837e0952996428c3ab8f46564f60f1cdb` |
| Train Labels | `DataSet/processed/phase04/y_train.npy` | `3,183,472` | `1ae20940aaa9f2860f95408733f76469bdd951c1a44a6619aace7a98c81e73ee` |
| Val Labels | `DataSet/processed/phase04/y_val.npy` | `682,272` | `7d17452d4ac97dbe0fef902c6e68fd13ab3c604bfaf1fa6b4b94da885fb67052` |
| Test Labels | `DataSet/processed/phase04/y_test.npy` | `682,272` | `6cfca7e31190e0f1db093813b08441acd8424c9920b7a4f88a1dc55d8ef4b838` |
| Fitted TF-IDF Vectorizer | `DataSet/processed/phase04/tfidf_vectorizer.joblib` | `3,558,254` | `7867a5e84085210eeef072928914b2e94f7267941de80b8d29f50fbe2025c509` |
| Phase 04 Metadata | `DataSet/processed/phase04/phase04_metadata.json` | — | — |
| Phase 04 Summary Metrics | `reports/metrics/phase04_preprocessing_summary.json` | `6,724` | `af2b7a853b2abcea948aea9098d09ed862d578b8ef22402650661a973b63e25d` |

Original Phase 03 SHA-256 digests verified identical before and after Phase 04:
- `train.parquet`: `ec550635a79617cc2a3c94dfbbdce7aa4bb8ae4a8c1be4cd4e29f734e0099cd1`
- `val.parquet`: `fd8fab7ad87f724a1cede9cd8aab10f593045df5a95d9eed51dfbebf860249d9`
- `test.parquet`: `fb3bf879ea13d51266f86f2ea0fcbc82e2de44ac5d12312ac652a6c5ab960b65`
- `phase03_metadata.json`: `c4ffc6bdf09506722bb10a722df690a9f582d29f87fd65aeeb9225ac45af31b6`

---

## 6. Test & Execution Verification Results

- **Unit Tests (`tests/test_preprocessing.py` — `TestTextCleaning`, `TestTokenizer`, `TestTfidfVectorizerAndLeakageProof`):** `15/15` **PASS** (covers HTML/entity/URL/email cleaning, contractions/negation, elongation, `pd.NA`/non-string/empty inputs, non-unique DataFrame indices, invalid config rejection, picklable negation-safe tokenization, and mathematical + empirical TF-IDF leakage proofs).
- **Integration Tests (`tests/test_preprocessing.py` — `TestPhase04EndToEndIntegration`):** `4/4` **PASS** (covers YAML config loading, full Phase 03 → Phase 04 Parquet + `.npz` + `.joblib` roundtrip via `load_phase04_*` helpers, Phase 03 SHA-256 immutability, CLI subprocess execution via `scripts/run_phase04.py --project-root`, `pd.NA` preservation in raw `Text`, and overlapping-split rejection).
- **Full Regression Suite (`python -m pytest -v` and `python -m unittest discover -s tests -v`):** **`59/59` PASS** (`16` Phase 01–02 tests in `test_data.py` + `24` Phase 03 tests in `test_phase03.py` + `19` Phase 04 tests in `test_preprocessing.py`, executed in `15.11s` under pytest).
- **CLI Full-Dataset Execution (`python scripts/run_phase04.py`):** **PASS** (`rc=0`, `226.47s` total wall time on `568,454` rows).
- **Notebook Execution (`python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/04_data_preprocessing.ipynb`):** **PASS** (`rc=0`, all 11 cells executed cleanly, `221.31s` pipeline step).

---

## 7. Performance & Memory Observations

1. **Cleaning Throughput:** Initial 80-branch alternation regex (`_CONTRACTION_RE`) plus per-row possessive/n't regexes took `19.44s` on `50,000` real reviews (`~215s` projected for 568k). Replacing this with apostrophe-guarded single-pass `\b[a-zA-Z0-9]+(?:'[a-zA-Z]+)+\b` lookup, ASCII/URL fast-path guards, and per-batch pure string memoization reduced `50,000`-row runtime to `4.86s` (`4.0x` speedup) and full `568,454`-row cleaning to `~43.8s`.
2. **Streaming Token Statistics Memory:** Instead of retaining ~46M Python token strings simultaneously across all three splits, `summarize_texts_tokens` streams one review at a time and retains only `int32` lengths plus a unique vocabulary set, executing across all `568,454` reviews in `~24.9s`.
3. **Sparse Precision (`float32`):** Using `float32` CSR matrices cuts in-memory sparse data arrays by 50% vs. `float64` (`~364 MB` combined compressed `.npz` on disk for all 3 splits).

---

## 8. Bugs Discovered and Fixed

1. **`pd.NA` truthiness crash risk in `_is_missing_scalar` (`cleaning.py`):** `pd.isna(pd.NA)` returns `pd.NA` rather than `bool`, which caused `_is_missing_scalar(pd.NA)` to return `False` and coerce `pd.NA` to `"<NA>"`. Fixed by explicitly checking `value is pd.NA` and `res is pd.NA`.
2. **`pd.NA` comparison `TypeError` in `_series_exact_equal` (`text_processor.py`):** `va == vb` evaluates to `pd.NA` when comparing nullable/Arrow `pd.NA` values, raising `TypeError: boolean value of NA is ambiguous` in `if va == vb:`. Fixed by checking `None`/`pd.NA`/`NaN` identity before `==` and covered by `test_pipeline_preserves_pd_na_in_raw_text_without_crashing`.
3. **`scikit-learn 1.8` `stop_words` type validation (`vectorizer.py`):** Confirmed `TfidfVectorizer` rejects `frozenset` for `stop_words` (`InvalidParameterError`), requiring `list`, `"english"`, or `None`. Fixed `_resolve_stop_words` to return a sorted `list[str]`.
4. **Missing `load_tfidf_config` import (`text_processor.py`):** Caught immediately via `load_phase04_config()` verification and fixed.
5. **Regex backtracking/alternation slowdown (`cleaning.py`):** Eliminated `~75%` of cleaning CPU time via apostrophe-guarded contraction lookup and ASCII/URL pre-checks.
6. **CLI testability (`scripts/run_phase04.py`):** Added `--project-root` CLI flag so subprocess integration tests execute `scripts/run_phase04.py` end-to-end against temporary directories without touching repo `DataSet/`.

---

## 9. Remaining Limitations

- **TF-IDF Vocabulary Cap (`max_features = 100,000`):** Caps the `(1, 2)`-gram vocabulary at the top 100k training n-grams (`min_df = 5`, `max_df = 0.95`); rare terms or higher-order n-grams beyond 100k are excluded by design (configurable in `configs/data_config.yaml`).
- **Rule-Based Contractions & English Focus:** Contraction expansion targets standard English contractions; non-English reviews (`0.19%` non-ASCII) are preserved via `NFKC` normalization without translation.
- **No Lemmatization/Stemming by Default:** Intentionally omitted in Phase 04 to avoid conflating inflections (`disappointing` vs `disappointed`) before Phase 05–08 model comparisons.
- **Duplicate Group Distribution Unchanged:** Cross-product duplicates remain inside their assigned Phase 03 split (atomic group integrity preserved, `0` cross-split leakage).

---

## 10. Reproduction & Phase 05 Consumption Instructions

### Exact Command to Reproduce Phase 04
```bash
# Prerequisite: Phase 03 splits present in DataSet/processed/ (otherwise run `python scripts/run_phase03.py` first)
python scripts/run_phase04.py
```

### Exact Instructions for Phase 05 (Baselines & Traditional ML)
```python
from src.preprocessing.text_processor import (
    load_phase04_tfidf_data,
    load_phase04_cleaned_splits,
)

# Recommended for Phase 05-06 TF-IDF models:
X_train, X_val, X_test, y_train, y_val, y_test, vectorizer = load_phase04_tfidf_data()

# Optional: load cleaned DataFrames (includes Text, cleaned_text, token_count, label, sentiment, Score, Id)
train_df, val_df, test_df = load_phase04_cleaned_splits()
```
- **Labels:** `0 = Negative`, `1 = Neutral`, `2 = Positive` (`np.int64`).
- **Class Imbalance:** `~78.07%` Positive / `14.43%` Negative / `7.50%` Neutral; evaluate using **Macro-F1**, per-class F1, and PR-AUC, and apply class weighting or resampling **only on `X_train, y_train`**.

---

## 11. Final Git Summary

- **Current Branch Name:** `feature/preprocessing`
- **Current HEAD:** `a8569ad1c08cfd25454f09bf16ef85372a0543da`
- **No Branch Created or Switched:** Confirmed (remained on `feature/preprocessing` throughout).
- **No Commit or Push Performed:** Confirmed (all work left uncommitted in working tree for review).
- **Files Changed (`git status`):**
  - **Modified:**
    - `configs/data_config.yaml`
    - `notebooks/04_data_preprocessing.ipynb`
    - `src/features/vectorizer.py`
    - `src/preprocessing/cleaning.py`
    - `src/preprocessing/text_processor.py`
    - `src/preprocessing/tokenizer.py`
    - `tests/test_preprocessing.py`
  - **Untracked:**
    - `docs/phase04_preprocessing_and_feature_engineering.md`
    - `reports/figures/04_cleaning_and_token_lengths.png`
    - `reports/figures/04_tfidf_top_features.png`
    - `reports/metrics/phase04_preprocessing_summary.json`
    - `reports/phase04_completion_report.md`
    - `scripts/run_phase04.py`
