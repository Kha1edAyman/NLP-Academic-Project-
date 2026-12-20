# Independent Code Review — Phase 04 (Text Preprocessing & Feature Engineering)

| Field | Value |
|---|---|
| **Project** | Amazon Reviews Sentiment Analysis (`NLP-Academic-Project-`) |
| **PR Source Branch** | `origin/feature/preprocessing` (`da77ae9`) |
| **Target Branch** | `origin/develop` (`a8569ad`) |
| **Merge Base** | `a8569ad1c08cfd25454f09bf16ef85372a0543da` |
| **Working Branch During Review** | `develop` (untouched) |
| **Review Date** | 2026-12-13 |
| **Final Recommendation** | **APPROVE WITH DOCUMENTED LIMITATIONS** |

---

## 1. Executive Summary

Phase 04 (`origin/feature/preprocessing` at `da77ae9`) is **technically sound, leakage-safe, well-tested, and ready for Phase 05 (Traditional ML)**. Independent inspection of all 13 changed files, execution of all **59/59 unit and integration tests** (`unittest` under Python `3.11.9`), adversarial edge-case testing, and an isolated full-dataset (`568,454 × 10`) end-to-end execution confirm:

- **Zero Critical, High, or Medium defects** were found.
- **Zero data or vocabulary leakage:** `TfidfVectorizer` is fitted strictly on `train_cleaned["cleaned_text"]` (`397,918` rows), validation and test splits use `transform()` only, `296,195` validation-only terms have `0` leakage into `vocabulary_`, and `zero_train_support_terms == 0`.
- **Full Phase 01–03 integration preserved:** Phase 03 split Parquet files remain byte-for-byte untouched, raw `Text` is preserved, `label`/`Id`/`text_group_id` alignment is 100% exact, and all 40 prior tests continue to pass.
- **Documented Low-severity limitations:** `reports/phase04_completion_report.md` §11 has pre-commit Git metadata (`HEAD a8569ad` / "uncommitted"); `nnz` differs by ~`0.0001%` (`43` out of `45.48M` in train) at the `max_features=100,000` tie-breaking boundary under `scikit-learn 1.9.0`; `pytest` was not installed in the local Python environment; and `Summary` is left uncleaned for optional Phase 05–08 ablation.

---

## 2. Complete Changed-Files Inventory (`origin/develop...origin/feature/preprocessing`)

| File | Status | Purpose & Quality Assessment |
|---|---|---|
| `configs/data_config.yaml` | Modified (`+73`) | Appends `preprocessing` (`cleaning`, `tokenizer`) and `feature_engineering` (`tfidf`, output paths) without altering Phase 01–03 keys. Clean and centralized. |
| `src/preprocessing/cleaning.py` | Modified (`547` lines) | Deterministic non-destructive text cleaner (`TextCleaningConfig`, `clean_text`, `clean_texts`, `clean_dataframe`). Positional, `pd.NA`-safe, memoized. |
| `src/preprocessing/tokenizer.py` | Modified (`403` lines) | Configurable negation-safe tokenizer (`TokenizerConfig`, `ConfigurableTokenizer`, `summarize_texts_tokens`). Picklable and streaming-memory safe. |
| `src/features/vectorizer.py` | Modified (`546` lines) | Leakage-safe `TfidfFeatureExtractor`, CSR `.npz` & `joblib` I/O, `validate_tfidf_outputs`, and `check_oov_terms_not_in_vocabulary`. |
| `src/preprocessing/text_processor.py` | Modified (`696` lines) | End-to-end `run_phase04_pipeline`, `save_phase04_artifacts`, and Phase 05+ loaders (`load_phase04_tfidf_data`, `load_phase04_cleaned_splits`, `load_phase04_metadata`). |
| `scripts/run_phase04.py` | Added (`86` lines) | CLI entrypoint supporting `--config`, `--project-root`, `--no-save`. Clean and portable. |
| `tests/test_preprocessing.py` | Added (`683` lines) | 19 unit, leakage-proof, CLI subprocess, and integration tests. Strong behavioral assertions. |
| `notebooks/04_data_preprocessing.ipynb` | Modified (`912` lines) | 11-cell notebook executed sequentially (`1..5`, `0` errors) using `src/` modules. Minor Windows path/TqdmWarning artifacts in saved outputs. |
| `docs/phase04_preprocessing_and_feature_engineering.md` | Added (`138` lines) | Accurate technical specification and Phase 05 handover guide. |
| `reports/metrics/phase04_preprocessing_summary.json` | Added (`236` lines) | Machine-readable Phase 04 summary metrics. |
| `reports/figures/04_cleaning_and_token_lengths.png` | Added (`91,624` B) | Visually verified: clean raw vs. cleaned char-length bar chart & train token-length histogram (`P50=57`, `P95=223`, `P99=395`). |
| `reports/figures/04_tfidf_top_features.png` | Added (`61,915` B) | Visually verified: top 15 unigrams and bigrams (`do not`, `the best`, `i love`, etc.). |
| `reports/phase04_completion_report.md` | Added (`244` lines) | Comprehensive completion report; §11 Git metadata predates commit `da77ae9`. |

No unrelated files or large binary datasets were added (`git diff --check` exited `0`).

---

## 3. Architecture Review

Clean separation of responsibilities across `cleaning.py` (stateless text normalization), `tokenizer.py` (tokenization & streaming statistics), `vectorizer.py` (train-only TF-IDF & sparse persistence), `text_processor.py` (orchestration, consistency validation, downstream loaders), and `scripts/run_phase04.py` (CLI). All configurations use frozen validated `@dataclass` objects loaded from `configs/data_config.yaml`, with consistent type hints, docstrings, logging, and explicit error messages.

---

## 4. Phase 01–03 Integration Review

- **Input Consumption:** `run_phase04_pipeline()` calls `src.data.phase03_pipeline.load_phase03_splits()` (`train.parquet`, `val.parquet`, `test.parquet`).
- **Disjointness & Immutability:** `_validate_input_splits()` verifies required columns (`Text`, `Id`, `label`), non-empty splits, zero missing labels, zero `Id` overlap, and zero `text_group_id` overlap. Pre/post SHA-256 checks (`_collect_phase03_hashes`) confirm Phase 03 files on disk are untouched.
- **Full-Dataset Verification:** On `568,454` rows (`397,918` / `85,268` / `85,268`), all Phase 03 columns (`Id`, `Text`, `Summary`, `Score`, `sentiment`, `label`, `text_group_id`) matched Phase 03 identically (`columns preserved: True`), appending only `cleaned_text` and `token_count`.

---

## 5. Text Preprocessing Review

- **HTML & Entities:** Decodes HTML entities (`&amp;` etc.) and replaces HTML comments/tags (`<br />`, `<a>`) with spaces so words never merge (`"<br />Great<br />taste &amp; smell"` → `'great taste smell'`), while preserving `<3` (`"love it <3"` → `'love it 3'`).
- **URLs & Emails:** Removed by default (`url_policy="remove"`, `email_policy="remove"`).
- **Negation & Contractions:** `expand_contractions=True` expands apostrophized contractions (`"I don't like it!!!"` → `'i do not like it'`, `"John's coffee isn't hot"` → `'john coffee is not hot'`) before punctuation spacing. Unapostrophized typos (`"dont"`, `"wont"`) remain as-is.
- **Stemming / Lemmatization / Stopwords:** All disabled by default (`remove_stopwords=False`, no stemming/lemmatization) — well-justified to preserve negation bigrams (`"do not"`, `"not good"`) and inflectional sentiment cues. When `remove_stopwords=True` and `preserve_negations=True`, `NEGATION_WORDS` are protected.
- **Raw `Text` Preservation & Missing Values:** Raw `Text` is never modified; `pd.NA`, `None`, `np.nan` map cleanly to `""` under `missing_text_policy="empty"` (`0` empty rows after cleaning on the 568K dataset).
- **Emojis & Elongations:** `punctuation_policy="space"` strips emojis/emoticons (`":("`, `"😀"`), and `max_char_repeat=2` turns `"Sooooo"` → `"soo"` (keeping `"soo"` distinct from `"so"`). Acceptable for Traditional ML TF-IDF; raw `Text` remains intact for Transformers.

---

## 6. TF-IDF and Leakage Assessment

- **Training-Only Fitting:** `TfidfFeatureExtractor.fit_transform()` runs strictly on `tr_cleaned["cleaned_text"]`; `val` and `test` call `transform()` only (`RuntimeError` if unfitted).
- **Sparse Integrity & Alignment:** Matrices remain `scipy.sparse.csr_matrix` (`float32`), saved as compressed `.npz`; `y_train`, `y_val`, `y_test` (`int64`) match `label` arrays identically.
- **Independent Leakage Proof (Full Dataset):**
  - Independent `TfidfVectorizer` refit on `train_cleaned` only produced **identical** `vocabulary_`, `X_train`, and `X_val` (`< 1e-6`).
  - Counterfactual fit on `train + val + test` produced a different vocabulary (`True`).
  - Among `296,195` validation-only terms, **0** leaked into `vocabulary_`.
  - `joblib` roundtrip reload matched `X_val` transforms (`< 1e-6`).

---

## 7. Test Execution Results

All tests were executed against an isolated `git archive` extraction of `origin/feature/preprocessing` (`da77ae9`) in `/tmp/phase04-review` (removed after testing) using `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3` (`Python 3.11.9`, `pandas 2.3.3`, `numpy 2.3.5`, `scikit-learn 1.9.0`, `scipy 1.16.3`, `joblib 1.5.3`).

| Check | Command | Result | Details |
|---|---|---|---|
| **Full Test Suite (`unittest`)** | `PYTHONDONTWRITEBYTECODE=1 ... -m unittest discover -s tests -v` | **59 passed, 0 failed, 0 skipped** (`1.758s`) | `16` Phase 01–02 (`test_data.py`) + `24` Phase 03 (`test_phase03.py`) + `19` Phase 04 (`test_preprocessing.py`, including CLI subprocess test). |
| **`pytest` Runner** | `... -m pytest -v` | **NOT RUN** | `pytest` is not installed in the existing local Python environment. |
| **Adversarial Edge Cases** | `verify_phase04.py` | **PASSED** | Tested 1M-char text (`0.05s`), `pd.NA`/`None`/`np.nan`/list/int, empty DataFrame, non-DataFrame, missing `Text`/`label`, `NaN` label, overlapping IDs/groups, partial splits, unicode + duplicate indices, empty vocabulary (`ValueError`), transform-before-fit (`RuntimeError`). |
| **Full Real-Data Pipeline** | `verify_phase04.py` (`Phase 03 → Phase 04`, temp dir) | **PASSED** (`80.9s`, `max_rss=1,520 MB`) | `PASSED`, vocab=`100,000`, `X_train=(397918, 100000)`, `X_val=(85268, 100000)`, `X_test=(85268, 100000)`, `0` empty `cleaned_text` rows (`1` Cyrillic training row `Id=233939` has `nnz=0` in TF-IDF). |

---

## 8. Notebook and CLI Review

- `notebooks/04_data_preprocessing.ipynb`: 11 cells, logical order, sequential execution (`1..5`, `0` errors), uses `src/` modules cleanly without duplicating logic. Saved outputs match our independent full-dataset metrics (except minor Windows paths `C:\Users\HP\...` and `TqdmWarning`).
- `scripts/run_phase04.py`: `--help`, `--config`, `--project-root`, `--no-save` all verified (`--project-root` tested end-to-end in `test_preprocessing.py`).

---

## 9. Performance and Memory Observations

- Full `568,454`-row Phase 04 pipeline completed in `80.9s` with `max_rss = 1,520 MB` (`~1.52 GB` peak RAM).
- `float32` CSR matrices keep disk artifacts compact (`X_train_tfidf.npz`: `241.93 MB`, `X_val_tfidf.npz`: `49.65 MB`, `X_test_tfidf.npz`: `49.63 MB`, `tfidf_vectorizer.joblib`: `3.39 MB`).
- Streaming tokenization (`summarize_texts_tokens`) avoids materializing 46M token strings in memory.

---

## 10. Classified Findings

No **Critical**, **High**, or **Medium** findings were identified.

| ID | Severity | File & Location | Explanation & Impact | Recommended Correction |
|---|---|---|---|---|
| **L-01** | **Low** | `reports/phase04_completion_report.md` §11 (L223–244) | Reports `Current HEAD: a8569ad...`, `No Commit or Push Performed`, and 6 files as `Untracked` (written just before commit `da77ae9`). | Update §11 to cite commit `da77ae9` if desired (non-blocking). |
| **L-02** | **Low** | `reports/metrics/phase04_preprocessing_summary.json` (`tfidf_summary.splits.*.nnz`) | Independent rerun under `scikit-learn 1.9.0` matched all sections 100% except `nnz` (`45,482,614` vs `45,482,571` in train; `~0.0001%` difference) due to `max_features=100,000` tie-breaking across sklearn versions. | Informational; pin `scikit-learn` version if exact tie-breaking parity across machines is required. |
| **L-03** | **Low** | `src/preprocessing/cleaning.py:321–335`, `tokenizer.py:51–65`, `vectorizer.py:41–55` | `_is_missing_scalar()` helper is duplicated across three modules. | Extract to a shared utility in a future cleanup. |
| **L-04** | **Low** | `notebooks/04_data_preprocessing.ipynb` (Cells 3, 9) | Saved cell outputs contain Windows-specific paths (`C:\Users\HP\...`) and a `TqdmWarning`. | Print relative paths on next notebook refresh. |
| **L-05** | **Low** | `configs/data_config.yaml:118`, `src/preprocessing/cleaning.py:418–425` | `cleaned_text` is built from `Text` only (`Summary` preserved raw for optional `Summary + Text` ablation); `punctuation_policy="space"` strips emoticons/emojis and `max_char_repeat=2` leaves `"sooooo"` as `"soo"`. | Documented design choices for Traditional ML; no action needed unless `Summary + Text` is added in Phase 05–08. |

---

## 11. Required Fixes

**None required before merging.** All items in Section 10 are Low-severity and non-blocking.

---

## 12. Remaining Limitations

1. `pytest` could not be executed locally because `pytest` is not installed in the existing Python environment (`unittest` verified all `59/59` tests).
2. `04_data_preprocessing.ipynb` was verified via saved outputs (`1..5`) and independent pipeline execution rather than live `nbconvert` re-execution.
3. `1` non-English (Cyrillic) training review (`Id=233939`) maps to an all-zero TF-IDF vector under `min_df=5` / `max_features=100,000`.

---

## 13. Readiness for Phase 05 (Traditional ML)

**Ready.** After merging `feature/preprocessing` into `develop` and running `python scripts/run_phase03.py` + `python scripts/run_phase04.py` locally, Fatma can directly call:
```python
from src.preprocessing.text_processor import load_phase04_tfidf_data
X_train, X_val, X_test, y_train, y_val, y_test, vectorizer = load_phase04_tfidf_data()
```
All matrices are `float32` CSR sparse (`397,918 × 100,000` train, `85,268 × 100,000` val/test) with aligned `int64` labels (`0, 1, 2`).

---

## 14. Final Recommendation

**APPROVE WITH DOCUMENTED LIMITATIONS**

All Phase 04 deliverables are implemented cleanly, pass all `59/59` automated tests, integrate seamlessly with Phases 01–03, and demonstrate verified zero-leakage TF-IDF vectorization on the full `568,454`-row dataset. Ready to merge into `develop`.
