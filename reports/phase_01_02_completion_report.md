# Phase 01 & Phase 02 Technical Completion Report — Amazon Reviews Sentiment Analysis

- **Project:** Amazon Reviews Sentiment Analysis (NLP Academic Project)
- **Author / Owner:** Nada (Phase 01 — Data Access & Understanding; Phase 02 — Exploratory Data Analysis)
- **Branch:** `feature/data-eda` (HEAD `efeca99`, plus uncommitted review-correction changes ready for second review)
- **Report Path:** `reports/phase_01_02_completion_report.md`
- **Code Review Corrections Report:** `reports/reviews/nadia_phase_01_02_corrections_report.md`
- **Date:** 2026-12-12

---

## A. Executive Summary

### Assignment Overview

Complete all deliverables assigned to **Nadia** for **Phase 01 (Data Access & Understanding)** and **Phase 02 (Exploratory Data Analysis)** on branch `feature/data-eda`, and resolve all eight medium findings (**M-01 through M-08**) raised during the independent technical review prior to a second Team Leader review.

### Phase Completion Status

| Phase              | Scope                                                                                                                        | Status              | Verification Summary                                                                                                                                                                                                                                                                                           |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Phase 01** | Data Access, Reproducible Versioning, `01_data_understanding.ipynb`, `src/data/validation.py`, Unit Tests, Documentation | **COMPLETED** | Immutable HF commit SHA pinned; SHA-256 verified against file bytes & HF LFS; 15/15 notebook cells freshly executed with 0 errors; 16/16 unit tests pass on Python 3.14.6 & Python 3.10.11; two-tier validation policy implemented (`PASSED_WITH_WARNINGS` default / `FAILED` in strict helpfulness mode). |
| **Phase 02** | `02_eda.ipynb` (Tasks 01–08), Figures, Metrics Summaries, Evidence-Based Recommendations                                  | **COMPLETED** | 17/17 notebook cells freshly executed with 0 errors; 12 figures saved to `reports/figures/`; JSON summaries regenerated in `reports/metrics/`; M-01 through M-05 corrections verified.                                                                                                                     |

- **Successfully completed:** All Phase 01 and Phase 02 deliverables plus all eight code-review corrections (**M-01** through **M-08**).
- **Partially completed:** None.
- **Limitations:** `pytest` is not installed in the local Python environment, so tests are implemented using `unittest.TestCase` (compatible with both `python -m unittest` and `pytest`) and executed via `unittest` on both Python 3.14.6 and Python 3.10.11; token-level `Summary` vs. `Text` lexical overlap uses a reproducible `n = 50,000` sample (`seed = 42`), while all other statistics run on the full `568,454`-row dataset.

### Summary of Eight Code Review Corrections (M-01 through M-08)

- **M-01 (Whitespace terminology):** Separated `Repeated Spaces (2+ consecutive spaces)` (`276,677`, `48.67%`) and `Double Spaces After Punctuation` (`263,393`, `46.34%` — `95.20%` of repeated-space rows) from genuine whitespace defects (`3+` spaces, tabs/newlines, leading/trailing whitespace: all `0`, `0.00%`).
- **M-02 (Elongated words):** Evaluated elongated words on a temporary, non-destructive analytical view after stripping HTML tags, URLs, HTML entities, and standalone `www` tokens, reducing the count from `21,091` (`3.71%` raw) to **`9,731` (`1.71%`)** by removing `11,360` URL/HTML false positives.
- **M-03 (No hardcoded validation results):** Added `build_validation_checks_table(validation_result)` in `src/data/validation.py` and eliminated hardcoded counts/classifications in both notebooks; verified dynamically via unit test.
- **M-04 (Exact cross-product duplicate count):** Distinguished **`173,357` cross-product duplicate rows (`30.50%`)** across `57,862` multi-product `(UserId, Time, Text)` groups from **`1,205` same-product duplicates (`0.21%`)** on `(UserId, ProductId, Time, Text)` (`173,357 + 1,205 = 174,562` combined).
- **M-05 (Supported EDA insights only):** Separated observed metrics from untested hypotheses across `02_eda.ipynb`, `docs/dataset_documentation.md`, and this report; removed unquantified claims and causal language.
- **M-06 (Two-tier validation policy):** Updated `src/data/validation.py` with `status = "PASSED" | "PASSED_WITH_WARNINGS" | "FAILED"` and `strict_helpfulness: bool = False` (configurable in `configs/data_config.yaml`). Isolated `HelpfulnessNumerator > HelpfulnessDenominator` rows emit a non-blocking warning by default (`is_valid = True`, `status = "PASSED_WITH_WARNINGS"`) and escalate to an error when `strict_helpfulness=True`.
- **M-07 (Expanded unit test coverage):** Expanded `tests/test_data.py` from 13 to **16 deterministic unit tests**, adding missing `Score` values, duplicate column names, cross-product vs. same-product duplicate decomposition, default vs. strict helpfulness policy, `Time`/negative-numeric edge cases, and dynamic checks-table updates.
- **M-08 (Updated completion report & Git metadata):** Refreshed all Git state, metrics, validation policy descriptions, and execution outputs in this report and created `reports/reviews/nadia_phase_01_02_corrections_report.md`.

---

## B. Initial Repository Audit & Commit History

- **Base commit before Phase 01–02 work:** `3067ecf` (`Integrate Hugging Face dataset loader`, aligned with `origin/develop`).
- **PR commit currently at HEAD on `feature/data-eda`:** `efeca99` (`feat: complete data understanding and EDA phases`, pushed to `origin/feature/data-eda`, 24 files changed).
- **Current correction cycle:** Working tree on `feature/data-eda` holds uncommitted review corrections resolving M-01 through M-08 without modifying `main`, `develop`, or unrelated team modules.

---

## C. Dataset Source & Reproducibility

| Metadata Field                             | Verified Value                                                                                                                                       |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Hugging Face Repository**          | `nadammdouh/amazon-reviews-dataset` (`repo_type: dataset`, `private: False`, `gated: False`)                                                 |
| **Source File**                      | `Amazon Customer Reviews.csv`                                                                                                                      |
| **Pinned Commit SHA (`revision`)** | `21a29ac81a1accede2625f4fd773a51e5df9d2d1`                                                                                                         |
| **Git LFS Blob ID**                  | `4ee429b0d4b1679769a83e089a2e34ba2678a451`                                                                                                         |
| **Exact File Size**                  | `301,472,546` bytes (`287.51 MB`)                                                                                                                |
| **Verified SHA-256 Checksum**        | `414428bdb3418c3d7d0acbf8aa9bccd808616938fa3e36e1fda218cc2d47af8a` (verified unchanged after all corrections)                                      |
| **HF Created / Modified (UTC)**      | `2026-12-11T19:07:25+00:00` / `2026-12-11T19:11:01+00:00`                                                                                        |
| **Verified Dimensions**              | `568,454` rows × `10` columns                                                                                                                   |
| **Access Method**                    | Centralized `src.data.loader.load_dataset()` using `hf_hub_download` (no API token required; offline cache-first lookup for 40-char commit SHAs) |

---

## D. Phase 01 — Data Understanding Results

Executed in `notebooks/01_data_understanding.ipynb`; machine-readable metrics stored in `reports/metrics/phase01_validation_summary.json`.

### 1. Dataset Structure & Memory

- **Shape:** `568,454` rows × `10` columns
- **Memory Footprint:**
  - `pandas 2.3.3` (Jupyter kernel, `object` strings): `43.37 MB` (`deep=False`), `445.77 MB` (`deep=True`)
  - `pandas 3.0.3` (CLI Python 3.14, Arrow-backed `str` dtype): `313.06 MB` (`deep=False` and `deep=True`)
- **Cardinality:** `568,454` unique `Id`s, `74,258` unique `ProductId`s, `256,059` unique `UserId`s, `218,399` unique `ProfileName`s, `393,579` unique `Text`s.

### 2. Missing Values & Blank Strings

| Column                     | Missing (`NaN`) | Missing % | Non-Missing | Empty (`""`) | Whitespace-Only | Non-String |
| -------------------------- | ----------------: | --------: | ----------: | -------------: | --------------: | ---------: |
| `Id`                     |                 0 |   0.0000% |     568,454 |            N/A |             N/A |        N/A |
| `ProductId`              |                 0 |   0.0000% |     568,454 |              0 |               0 |          0 |
| `UserId`                 |                 0 |   0.0000% |     568,454 |              0 |               0 |          0 |
| `ProfileName`            |                26 |   0.0046% |     568,428 |              0 |               0 |          0 |
| `HelpfulnessNumerator`   |                 0 |   0.0000% |     568,454 |            N/A |             N/A |        N/A |
| `HelpfulnessDenominator` |                 0 |   0.0000% |     568,454 |            N/A |             N/A |        N/A |
| `Score`                  |                 0 |   0.0000% |     568,454 |            N/A |             N/A |        N/A |
| `Time`                   |                 0 |   0.0000% |     568,454 |            N/A |             N/A |        N/A |
| `Summary`                |                27 |   0.0047% |     568,427 |              0 |               0 |          0 |
| `Text`                   |                 0 |   0.0000% |     568,454 |              0 |               0 |          0 |

### 3. Duplicate Analysis (Corrected — M-04)

| Duplicate Granularity                                                                  |  Extra Duplicate Rows |           % of Dataset | Definition / Notes                                                                         |
| -------------------------------------------------------------------------------------- | --------------------: | ---------------------: | ------------------------------------------------------------------------------------------ |
| Exact duplicate rows (all 10 columns)                                                  |                 `0` |            `0.0000%` | `Id` is strictly unique (`1..568,454`)                                                 |
| Duplicate `Id`                                                                       |                 `0` |            `0.0000%` | Primary key integrity confirmed                                                            |
| Duplicate across all columns except `Id`                                             |               `281` |            `0.0494%` | Identical review rows assigned different `Id`s                                           |
| **Same-product duplicates** `(UserId, ProductId, Time, Text)`                  |   **`1,205`** |  **`0.2120%`** | Repeated submissions on the exact same product & timestamp                                 |
| **Cross-product duplicates** (distinct `ProductId` per `UserId, Time, Text`) | **`173,357`** | **`30.4962%`** | Computed after removing same-product repeats; spans `57,862` multi-product review groups |
| All `(UserId, Time, Text)` duplicates (same + cross product)                         |           `174,562` |           `30.7082%` | Exact identity: `173,357 + 1,205 = 174,562`                                              |
| Duplicate `(UserId, Text)`                                                           |           `174,848` |           `30.7585%` | Same reviewer posting identical text                                                       |
| Duplicate `Text` (any user/product)                                                  |           `174,875` |           `30.7633%` | `232,915` rows involved (`40.97%`); `393,579` unique texts                           |
| Unique `Text` with conflicting `Score`                                             |   `95` unique texts |                     — | Identical review text associated with >1 distinct `Score`                                |

### 4. Score Validation & Data Integrity

- **`Score`:** `int64`, `0` missing, `0` non-numeric/boolean, `0` non-integer, `0` out-of-range (`[1, 5]`).
- **`Time`:** `0` missing/non-numeric/non-positive; covers `1999-10-08` to `2012-10-26` (UTC).
- **Negative numeric values:** `0` across all 5 numeric columns.
- **Helpfulness:** `2` rows (`0.0004%`: `Id = 44737` with `3/2`, `Id = 64422` with `3/1`) violate `HelpfulnessNumerator <= HelpfulnessDenominator`; `270,052` rows (`47.51%`) have `HelpfulnessDenominator == 0` (normal unvoted reviews, not an error).

### 5. Validation Module Policy (`src/data/validation.py` — M-03, M-06)

- **Default policy (`strict_helpfulness=False`, configured in `configs/data_config.yaml`):** Returns `status = "PASSED_WITH_WARNINGS"`, `is_valid = True`, `has_warnings = True`, `error_count = 0`, `warning_count = 7` on the real dataset—confirming structural usability for NLP modeling while transparently surfacing all 7 data-quality warnings (including the 2 helpfulness rows, 53 optional missing cells, duplicates, and 95 conflicting-score texts).
- **Strict opt-in (`strict_helpfulness=True`):** Escalates `HelpfulnessNumerator > HelpfulnessDenominator` to an Error (`status = "FAILED"`, `is_valid = False`, `error_count = 1`) for helpfulness-dependent pipelines.
- **Dynamic summary helper:** `build_validation_checks_table(validation_result)` constructs the notebook's quality checks table directly from `ValidationResult` with zero hardcoded counts or classifications.

---

## E. Phase 02 — EDA Findings & Insights

Executed in `notebooks/02_eda.ipynb`; machine-readable metrics stored in `reports/metrics/phase02_eda_summary.json`.

### 1. Rating Distribution (`Score`, Full Dataset)

- `1`: `52,268` (`9.19%`), `2`: `29,769` (`5.24%`), `3`: `42,640` (`7.50%`), `4`: `80,655` (`14.19%`), `5`: `363,122` (`63.88%`).
- Mean = `4.1832`, Median = `5.0`, Std = `1.3104`, Skewness = `-1.461`, Max/Min (`5:2`) ratio = `12.20x`.

### 2. Exploratory Candidate Class Distributions (Non-Final — Deferred to Phase 03)

- **Binary candidate (`Score 3` excluded):** `443,777` Positive (`84.40%` of retained) vs. `82,037` Negative (`15.60%` of retained); `42,640` (`7.50%`) excluded; imbalance `5.41:1`.
- **3-Class candidate:** `78.07%` Positive, `14.43%` Negative, `7.50%` Neutral (`10.41:1` Pos:Neu).
- **Unique-text 3-Class (`n = 393,579`):** `77.94%` Positive, `14.50%` Negative, `7.56%` Neutral.

### 3. Review Length & Short Reviews (`Text`, Full Dataset)

- **Characters:** Mean `436.22`, Std `445.34`, Min `12`, Median `302`, P95 `1,202`, P99 `2,166`, Max `21,409` (`6.84%` IQR outliers `> 1,049`).
- **Words:** Mean `80.26`, Std `79.46`, Min `3`, Median `56`, P75 `98`, P90 `161`, P95 `218`, P99 `388`, Max `3,432` (`6.54%` IQR outliers `> 195.5`).
- **Sequence budgets:** `>64` words: `43.27%`; `>128` words: `15.78%`; `>256` words: `3.31%`; `>384` words: `1.03%`; `>512` words: `0.40%`.
- **Empty & short reviews:** Missing `0`, empty `0`, whitespace-only `0`, zero alphanumeric words `0`, `<=1` word `0`, `<=3` words `2` (`0.0004%`), `<=5` words `4` (`0.0007%`), `<=10` words `149` (`0.0262%`).

### 4. Text Quality & Formatting Patterns (Corrected — M-01, M-02)

| Pattern                                                                | Matching Reviews |         Share (%) | Notes                                                                                                       |
| ---------------------------------------------------------------------- | ---------------: | ----------------: | ----------------------------------------------------------------------------------------------------------- |
| Repeated Spaces (`2+` consecutive spaces)                            |          276,677 |          48.6718% | `95.20%` are double spaces after sentence punctuation                                                     |
| Double Spaces After Punctuation (`[.!?]  +`)                         |          263,393 |          46.3350% | Standard typographic habit, not necessarily a defect                                                        |
| Numeric Digits                                                         |          198,704 |          34.9552% | Quantities, prices, ratings                                                                                 |
| HTML Tags (`<br />`, `<a>`, etc.)                                  |          147,324 |          25.9166% | Replace `<br />` with space before stripping tags                                                         |
| Repeated Punctuation (`!!`, `??`, `...`)                         |           98,650 |          17.3541% | Expressive punctuation                                                                                      |
| ALL-CAPS Words (`4+` letters)                                        |           73,285 |          12.8920% | Emphasis / acronyms                                                                                         |
| Special Symbols (`@#$%*~^`)                                          |           48,305 |           8.4976% | Currency/symbol characters                                                                                  |
| URLs (`http/https/www`)                                              |           11,785 |           2.0732% | Frequently inside `<a href="...">`                                                                        |
| **Elongated Words (`3+` repeated letters; URL/HTML-excluded)** |  **9,731** | **1.7118%** | Non-destructive analytical view; removed `11,360` false positives vs. raw regex (`21,091`, `3.7102%`) |
| HTML Entities (`&amp;`, `&quot;`, etc.)                            |            1,857 |           0.3267% | Decode with `html.unescape()`                                                                             |
| Non-ASCII / Unicode Characters                                         |            1,083 |           0.1905% | Accented/Unicode characters                                                                                 |
| Control / Replacement Chars                                            |                4 |           0.0007% | Malformed control chars                                                                                     |
| Excessive Spaces (`3+` consecutive spaces)                           |                0 |           0.0000% | None observed                                                                                               |
| Tabs or Newlines (`\t`, `\r`, `\n`)                              |                0 |           0.0000% | None observed                                                                                               |
| Leading or Trailing Whitespace                                         |                0 |           0.0000% | None observed                                                                                               |

### 5. `Summary` vs. `Text` (Observed Statistics vs. Untested Hypothesis — M-05)

- `Summary`: `27` missing (`0.0047%`), `0` blank, Mean `4.11` words (`23.45` chars), Median `4` words (`20` chars), P95 `9` words, Max `42` words.
- Exact case-insensitive `Summary == Text` (full dataset): `30` rows (`0.0053%`).
- Reproducible sample (`n = 50,000`, `seed = 42`): exact substring of `Text` in `6.70%`; `83.03%` contain `>=1` token absent from `Text` (mean `50.34%` novel words; mean word Jaccard `0.0444`).
- **Hypothesis (untested):** Whether combining `Summary + Text` improves classification metrics over `Text` only must be tested experimentally in Phases 04–08.

### 6. Additional EDA (Correlational Observations — Non-Causal)

- **Temporal volume & shift (1999–2012):** `63.67%` of reviews occur in 2011–2012 (`163,299` in 2011; `198,659` in 2012). Mean `Score` moves from `4.39` (2007) to `4.12` (2012) (`Spearman(Time, Score) = -0.1244`).
- **Length by rating:** `Score = 3` reviews are longest (`Mean = 95.65`, `Median = 70` words); `Scores 1–2` average `87.32–90.04` words; `Score = 5` reviews are shortest (`Mean = 74.17`, `Median = 52` words).
- **Helpfulness by rating (validated rows):** For `Denominator >= 5`, mean helpfulness ratio rises from `53.2%` (`Score 1`) to `89.7%` (`Score 5`); `Spearman(Score, HelpRatio) = +0.3920` across `n = 298,400` validated voted reviews. Correlation does not imply causation, and helpfulness votes are post-publication metadata unavailable at inference time.

---

## F. Key Findings & Important Insights

1. **Train/Test Leakage Risk from Cross-Product & Same-Product Duplicate Reviews (Confirmed — Ahmed, Phase 03):** `174,875` duplicate `Text` rows (`30.76%`), decomposed into `173,357` cross-product duplicates (`30.50%`) across `57,862` multi-product groups + `1,205` same-product duplicates (`0.21%`) + `313` cross-timestamp/user duplicates.
2. **Severe Positive Imbalance (Confirmed — Phases 03–08 & Evaluation):** `78.07%` 4–5 stars (`5.41:1` binary / `10.41:1` 3-class Pos:Neu), persisting on unique texts (`77.94%` Pos); Accuracy alone is insufficient.
3. **HTML Tags & URLs in Raw Text (Confirmed — Yasmin, Phase 04):** `25.92%` HTML tags (`<br />`, `<a>`) and `2.07%` URLs; raw regexes without HTML/URL removal misclassify `www.` as elongated words (`11,360` false positives).
4. **Benign Double-Space Typography vs. Formatting Defects (Confirmed — Yasmin, Phase 04):** `95.20%` of the `276,677` repeated-space rows are double spaces after sentence punctuation, with `0` tabs/newlines or `3+` spaces.
5. **Lexical Novelty in `Summary` (Observed distribution; modeling impact is an untested hypothesis — Phases 04–08):** `83.03%` of sampled summaries add tokens absent from `Text`; requires ablation testing before concluding whether `Summary + Text` improves classification.
6. **Longer Minority-Class Reviews & Truncation Trade-offs (Confirmed length pattern; optimal `max_length` is a hypothesis — Mazhar, Phases 07–08):** `Scores 1–3` average `87.3–95.7` words vs. `74.2` for `Score 5`; `15.78%` exceed `128` words and `3.31%` exceed `256` words.
7. **Conflicting Labels (`95` texts) & Star-Rating Proxy Limitations (Confirmed — Ahmed, Phase 03):** `95` unique texts map to multiple distinct `Score` values; `Score = 3` (`7.50%`) requires an explicit label decision.
8. **Temporal Concentration & Mild Rating Drift (Confirmed — Ahmed & Khaled):** `63.67%` of reviews occur in 2011–2012 with negative share rising from `9.70%` (2007) to `15.89%` (2012).
9. **Isolated Helpfulness Anomalies (Confirmed — Two-tier policy in `src/data/validation.py`):** `2` rows (`Id = 44737`, `64422`) violate `Numerator <= Denominator`; surfaced transparently as non-blocking warnings by default (or strict-mode errors).

---

## G. Recommendations for Other Team Members

> Recommendations only—no downstream modules were implemented and no final modeling decisions were locked in.

- **Ahmed (Phase 03 — Label Engineering & Data Splitting):** Deduplicate on `(UserId, Time, Text)` / `Text` or use `Text`-grouped stratified splitting to prevent `30.76%` leakage (`173,357` cross-product + `1,205` same-product); define a policy for the `95` conflicting-score texts; decide Binary vs. 3-Class with explicit imbalance handling; optionally add a temporal holdout check.
- **Yasmin (Phase 04 — Text Preprocessing):** Replace `<br />` with spaces before stripping HTML (`25.92%`), decode entities (`0.33%`), clean URLs (`2.07%`), collapse repeated spaces (`48.67%`) to single spaces; test light (Transformer) vs. normalized (Traditional ML, preserving negations `not`/`no`/`never` and guarding the `149` short `<=10`-word reviews) cleaning profiles; support a configurable `Text` vs. `Summary + Text` ablation (filling `27` missing summaries with `""`).
- **Fatma (Phase 05–06 — Traditional ML):** Benchmark TF-IDF `(1, 2)` n-grams with `sublinear_tf=True` and `class_weight="balanced"`, evaluating on **Macro-F1**, per-class F1, and PR-AUC; test `Text` vs. `Summary + Text` experimentally.
- **Mazhar (Phase 07–08 — Deep Learning & Transformers):** Use length percentiles (`P95 = 218`, `P99 = 388` words) to tune `max_sequence_length` (`256` words for CNN/BiLSTM covers `96.69%`; test `256` vs. `384`/`512` tokens for Transformers accounting for ~1.3× subword expansion), with weighted loss functions and mixed precision.

---

## H. Testing, Notebook Execution & Environment Summary

### 1. Unit Tests (`tests/test_data.py`)

- **Python `3.14.6` / `pandas 3.0.3`:** `python -m unittest discover -s tests -p "test_data.py" -v` → **`Ran 16 tests in 0.391s — OK`** (`16` passed, `0` failed, `0` skipped).
- **Python `3.10.11` / `pandas 2.3.3`:** `python -m unittest discover -s tests -p "test_data.py" -v` → **`Ran 16 tests in 0.356s — OK`** (`16` passed, `0` failed, `0` skipped).

### 2. Notebook Execution Status (Freshly Executed After Corrections)

| Notebook                                  | Execution Status                                | Errors | Notes                                                                                                                                                                         |
| ----------------------------------------- | ----------------------------------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `notebooks/01_data_understanding.ipynb` | **FULLY EXECUTED** (`15/15` code cells) | `0`  | Executed via `jupyter nbconvert --to notebook --execute --inplace` (`1m04s`, Python 3.10.11 / pandas 2.3.3); regenerated 3 figures + `phase01_validation_summary.json`. |
| `notebooks/02_eda.ipynb`                | **FULLY EXECUTED** (`17/17` code cells) | `0`  | Executed via `jupyter nbconvert --to notebook --execute --inplace` (`1m31s`, Python 3.10.11 / pandas 2.3.3); regenerated 9 figures + `phase02_eda_summary.json`.        |

---

## I. Final Git Status & Handover

- **Active branch:** `feature/data-eda`
- **Current HEAD commit:** `efeca99` (`feat: complete data understanding and EDA phases`, synced with `origin/feature/data-eda`)
- **Uncommitted working-tree changes:** Corrections to `configs/data_config.yaml`, `src/data/validation.py`, `tests/test_data.py`, `notebooks/01_data_understanding.ipynb`, `notebooks/02_eda.ipynb`, `docs/dataset_documentation.md`, `reports/figures/` (regenerated), `reports/metrics/` (regenerated), `reports/phase_01_02_completion_report.md`, and new `reports/reviews/nadia_phase_01_02_corrections_report.md`.
- **No commit created, nothing pushed, `develop` and `main` untouched.** Full finding-by-finding resolution details are documented in `reports/reviews/nadia_phase_01_02_corrections_report.md`.
