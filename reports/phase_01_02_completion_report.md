# Phase 01 & Phase 02 Technical Completion Report — Amazon Reviews Sentiment Analysis

**Project:** Amazon Reviews Sentiment Analysis (NLP Academic Project)
**Author / Owner:** Nada (Phase 01 — Data Access & Understanding; Phase 02 — Exploratory Data Analysis)
**Branch:** `feature/data-eda` (HEAD `3067ecf`, aligned with `origin/develop`)
**Report Path:** `reports/phase_01_02_completion_report.md`
**Date:** 2026-12-12

---

## A. Executive Summary

### Assignment Overview

Complete all deliverables assigned to **Nadia** for **Phase 01 (Data Access & Understanding)** and **Phase 02 (Exploratory Data Analysis)** within the collaborative Amazon Reviews Sentiment Analysis repository, keeping all changes strictly isolated on `feature/data-eda` and cleanly hand-off ready for downstream team members (**Ahmed**, **Yasmin**, **Fatma**, **Mazhar**) and **Team Leader (Khaled)** review.

### Phase Completion Status

| Phase              | Scope                                                                                                                        | Status              | Verification Summary                                                                                                                                                           |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Phase 01** | Data Access, Reproducible Versioning, `01_data_understanding.ipynb`, `src/data/validation.py`, Unit Tests, Documentation | **COMPLETED** | Immutable HF commit SHA pinned; SHA-256 verified against file bytes & HF LFS; 15/15 notebook cells executed with 0 errors; 13/13 unit tests pass on Python 3.14 & Python 3.10. |
| **Phase 02** | `02_eda.ipynb` (Tasks 01–08), Figures, Metrics Summaries, Evidence-Based Recommendations                                  | **COMPLETED** | 17/17 notebook cells executed with 0 errors; 12 total figures saved to `reports/figures/`; JSON summaries saved to `reports/metrics/`.                                     |

- **Successfully completed:** Every required artifact across Phase 01 and Phase 02 was implemented, executed end-to-end on the full `568,454`-row dataset, tested, visually inspected, and documented.
- **Partially completed:** None.
- **Could not be completed:** None. (Note: `pytest` is not installed in the local Python environment, so tests were implemented with `unittest.TestCase`—fully compatible with both `python -m unittest` and `pytest`—and executed via `unittest` on both Python 3.14.6 and Python 3.10.11.)
- **Overall quality & readiness:** Phase 01 and Phase 02 are scientifically verified, reproducible offline once cached, memory-efficient, non-destructive (the raw dataset is never silently modified or committed), and ready for Team Leader review and PR into `develop`.

### Top Discoveries

1. **Severe cross-variant text duplication (`30.76%`):** `174,875` extra rows duplicate `Text` (`393,579` unique texts out of `568,454` rows), with `174,562` (`99.82%` of text duplicates) matching `(UserId, Time, Text)` across different `ProductId`s. Random splitting without deduplication or grouping will cause major train/validation/test data leakage.
2. **Strong positive rating skew:** `Score = 5` accounts for `63.88%` (`363,122`) and `Scores 4–5` account for `78.07%` (`443,777`), creating a `5.41:1` Positive:Negative imbalance in the binary candidate and `10.41:1` Positive:Neutral imbalance in the 3-class candidate.
3. **Prevalent HTML & formatting noise:** `25.92%` (`147,324`) of reviews contain HTML tags (notably `<br />`), `48.67%` (`276,677`) contain excessive whitespace, and `2.07%` (`11,785`) contain URLs.
4. **High additive signal in `Summary`:** On a reproducible `50,000`-row sample (`seed = 42`), `83.03%` of review summaries contain at least one token absent from `Text` (mean `50.34%` novel words per summary), strongly supporting a `Text` vs `Summary + Text` ablation in Phases 04–08.
5. **Two genuine helpfulness integrity anomalies:** Exactly `2` rows (`Id = 44737` and `Id = 64422`, `0.0004%`) violate `HelpfulnessNumerator <= HelpfulnessDenominator`, while `270,052` rows (`47.51%`) have `0` helpfulness votes (normal unvoted reviews, not errors).

---

## B. Initial Repository Audit

Before modifying any files, the repository was inspected via Git and file-system checks.

### Git & Working-Tree State Before Changes

- **Active branch:** `feature/data-eda`
- **HEAD commit:** `3067ecf` (`Integrate Hugging Face dataset loader`), identical to `origin/develop` (2 commits ahead of `origin/feature/data-eda`, which was at `ba61cab Initial commit`; `main` at `4090676`).
- **Working tree:** Clean (`nothing to commit, working tree clean`).
- **Remote sync:** `git fetch origin` succeeded with zero conflicts and confirmed `feature/data-eda` already contained `origin/develop`.

### Initial Project Structure & Component Status

| Area                      | Existing Before Work                                                                                                                                                                                                               | Missing / Empty Before Work                                                                                                                  |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **Data Loader**     | `src/data/loader.py` (53 lines): implemented `load_data_config()`, `get_dataset_path()`, and `load_dataset()` via `huggingface_hub.hf_hub_download`.                                                                     | No pinned commit SHA, no SHA-256 calculation/verification helpers, no metadata accessor, no cache-first offline shortcut for pinned commits. |
| **Data Validation** | `src/data/validation.py` existed as a `0`-byte empty placeholder.                                                                                                                                                              | Entire validation module needed implementation.                                                                                              |
| **Configuration**   | `configs/data_config.yaml` (5 lines): specified `repo_id`, `repo_type`, `revision: "main"`, `filename`.                                                                                                                  | Mutable `main` reference; no checksum/file metadata; no schema, validation bounds, or EDA parameters.                                      |
| **Notebooks**       | `notebooks/info.ipynb` (4 cells): exploratory smoke check loading `df` and running `head()` and `info()`. `01_data_understanding.ipynb`, `02_eda.ipynb`, and `00`/`03`–`10` existed as `0`-byte placeholders. | Full Phase 01 (`01_data_understanding.ipynb`) and Phase 02 (`02_eda.ipynb`) notebooks.                                                   |
| **Tests**           | `tests/test_data.py` (and `test_models.py`, `test_pipeline.py`, `test_preprocessing.py`) existed as `0`-byte placeholders.                                                                                               | All unit tests for validation and data config loading.                                                                                       |
| **Documentation**   | `README.md` (1 line: `# NLP-Academic-Project-`); `docs/dataset_documentation.md` (`0` bytes).                                                                                                                              | Full dataset documentation and project README instructions.                                                                                  |
| **Reports**         | `reports/` directory did not exist.                                                                                                                                                                                              | `reports/figures/`, `reports/metrics/`, and completion report.                                                                           |
| **Dependencies**    | `requirements.txt` (3 lines: `pandas`, `huggingface_hub`, `pyyaml`).                                                                                                                                                       | Plotting/numerical EDA dependencies (`numpy`, `matplotlib`, `seaborn`).                                                                |
| **`.gitignore`**  | Ignored `DataSet/*.csv`, `DataSet/{raw,interim,processed}/*`, `__pycache__/`, `*.py[cod]`.                                                                                                                                 | Already properly configured; no changes required.                                                                                            |

---

## C. Dataset Source & Reproducibility

### Verified Source Metadata

| Metadata Field                             | Verified Value                                                                                                                                                     |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Hugging Face Repository**          | `nadammdouh/amazon-reviews-dataset` (`repo_type: dataset`, `private: False`, `gated: False`)                                                               |
| **Source File**                      | `Amazon Customer Reviews.csv`                                                                                                                                    |
| **Pinned Commit SHA (`revision`)** | `21a29ac81a1accede2625f4fd773a51e5df9d2d1`                                                                                                                       |
| **Git LFS Blob ID**                  | `4ee429b0d4b1679769a83e089a2e34ba2678a451`                                                                                                                       |
| **Exact File Size**                  | `301,472,546` bytes (`287.51 MB`)                                                                                                                              |
| **Verified SHA-256 Checksum**        | `414428bdb3418c3d7d0acbf8aa9bccd808616938fa3e36e1fda218cc2d47af8a` (locally computed via streaming SHA-256; matches HF Hub LFS `sha256` identically)           |
| **HF Created At (UTC)**              | `2026-12-11T19:07:25+00:00`                                                                                                                                      |
| **HF Last Modified (UTC)**           | `2026-12-11T19:11:01+00:00`                                                                                                                                      |
| **Verified Dimensions**              | `568,454` rows × `10` columns                                                                                                                                 |
| **Access Method**                    | Centralized `src.data.loader.load_dataset()` using `hf_hub_download` (no HF token required for public dataset; optional `HF_TOKEN` env var supported if set) |
| **Local Cache Location**             | `C:\Users\IT\.cache\huggingface\hub\datasets--nadammdouh--amazon-reviews-dataset\snapshots\21a29ac81a1accede2625f4fd773a51e5df9d2d1\Amazon Customer Reviews.csv` |

### Previously Known Information vs Runtime-Verified Information

| Attribute         | Previously Known / Assumed                                                                                       | Verified at Runtime                                                                                                                                                                                                                                                                                 |
| ----------------- | ---------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Repository & File | `nadammdouh/amazon-reviews-dataset` / `Amazon Customer Reviews.csv`                                          | **Confirmed exact match.**                                                                                                                                                                                                                                                                    |
| Revision          | Mutable `main` branch in `configs/data_config.yaml`                                                          | **Resolved & pinned** to immutable commit SHA `21a29ac81a1accede2625f4fd773a51e5df9d2d1`.                                                                                                                                                                                                   |
| Checksum          | Not recorded                                                                                                     | **Computed & verified:** `414428bdb3418c3d7d0acbf8aa9bccd808616938fa3e36e1fda218cc2d47af8a`.                                                                                                                                                                                                |
| Shape             | ~`568,454` rows × `10` columns                                                                              | **Confirmed:** exactly `568,454` rows × `10` columns.                                                                                                                                                                                                                                    |
| Column Names      | `Id, ProductId, UserId, ProfileName, HelpfulnessNumerator, HelpfulnessDenominator, Score, Time, Summary, Text` | **Confirmed exact match** in exact order.                                                                                                                                                                                                                                                     |
| Dtypes & Memory   | `5 int64`, `5 object`, `43.4+ MB` (from `info.ipynb` under pandas 2.x)                                   | **Verified environment-dependent behavior:** under **pandas 2.3.3** (Jupyter kernel), string columns are `object` (`43.37 MB` shallow, `445.77 MB` deep); under **pandas 3.0.3** (CLI Python 3.14), string columns are Arrow-backed `str` (`313.06 MB` shallow & deep). |

### Cache Behavior & Reproducibility Notes

- `src/data/loader.py` checks `local_files_only=True` first whenever `not force_download` and `revision` matches a 40-character hexadecimal commit SHA. Once downloaded to the Hugging Face cache, subsequent runs load offline without redundant HTTP HEAD requests.
- Passing `verify_checksum=True` validates the cached file's SHA-256 digest against `configs/data_config.yaml`.
- **Reproducibility limitation:** On Windows without Developer Mode enabled, `huggingface_hub` issues a symlink warning and stores a full copy in the cache snapshot directory instead of a symlink (functional behavior and checksum integrity are unaffected).

---

## D. Phase 01 — Data Understanding Results

All Phase 01 analyses were executed in `notebooks/01_data_understanding.ipynb` using `src/data/loader.py` and `src/data/validation.py` without modifying the DataFrame. Machine-readable output is stored in `reports/metrics/phase01_validation_summary.json`.

### 1. Dataset Structure

- **Shape:** `568,454` rows × `10` columns
- **Memory Usage:**
  - `pandas 2.3.3` (`01_data_understanding.ipynb` kernel): `43.37 MB` (`deep=False`), `445.77 MB` (`deep=True`)
  - `pandas 3.0.3` (CLI verification): `313.06 MB` (`deep=False` and `deep=True`)
- **Entity Cardinality:** `568,454` unique `Id`s (`100.00%`), `74,258` unique `ProductId`s (`13.06%`), `256,059` unique `UserId`s (`45.04%`), `218,399` unique `ProfileName`s (`38.42%`), `393,579` unique `Text`s (`69.24%`).

#### Descriptive Statistics (Numerical Columns, `n = 568,454`)

| Column                     | Dtype     |          Mean |        Std |         Min |           P25 |  Median (P50) |           P75 |        P95 |        P99 |           Max |
| -------------------------- | --------- | ------------: | ---------: | ----------: | ------------: | ------------: | ------------: | ---------: | ---------: | ------------: |
| `Id`                     | `int64` |    284,227.50 | 164,098.68 |           1 |    142,114.25 |    284,227.50 |    426,340.75 | 540,031.35 | 562,769.47 |       568,454 |
| `HelpfulnessNumerator`   | `int64` |          1.74 |       7.64 |           0 |             0 |             0 |             2 |          7 |         19 |           866 |
| `HelpfulnessDenominator` | `int64` |          2.23 |       8.29 |           0 |             0 |             1 |             2 |          9 |         23 |           923 |
| `Score`                  | `int64` |          4.18 |       1.31 |           1 |             4 |             5 |             5 |          5 |          5 |             5 |
| `Time`                   | `int64` | 1,296,256,605 | 48,043,312 | 939,340,800 | 1,271,289,600 | 1,311,120,000 | 1,332,720,000 |         — |         — | 1,351,209,600 |

### 2. Missing Values & Blank String Audit

| Column                     | Missing Count (`NaN`) | Missing % | Non-Missing Count | Empty String (`""`) | Whitespace-Only | Non-String Entries |
| -------------------------- | ----------------------: | --------: | ----------------: | --------------------: | --------------: | -----------------: |
| `Id`                     |                       0 |   0.0000% |           568,454 |                   N/A |             N/A |                N/A |
| `ProductId`              |                       0 |   0.0000% |           568,454 |                     0 |               0 |                  0 |
| `UserId`                 |                       0 |   0.0000% |           568,454 |                     0 |               0 |                  0 |
| `ProfileName`            |                      26 |   0.0046% |           568,428 |                     0 |               0 |                  0 |
| `HelpfulnessNumerator`   |                       0 |   0.0000% |           568,454 |                   N/A |             N/A |                N/A |
| `HelpfulnessDenominator` |                       0 |   0.0000% |           568,454 |                   N/A |             N/A |                N/A |
| `Score`                  |                       0 |   0.0000% |           568,454 |                   N/A |             N/A |                N/A |
| `Time`                   |                       0 |   0.0000% |           568,454 |                   N/A |             N/A |                N/A |
| `Summary`                |                      27 |   0.0047% |           568,427 |                     0 |               0 |                  0 |
| `Text`                   |                       0 |   0.0000% |           568,454 |                     0 |               0 |                  0 |

- **Total missing cells:** `53` across the entire `5,684,540`-cell table (`0.0009%`).
- **Distinction verified:** No empty strings (`""`), no whitespace-only strings, and no zero-alphanumeric review texts exist in `Text` or `Summary`. No missing records were dropped or imputed.

### 3. Duplicate Analysis

| Duplicate Granularity                         | Extra Duplicate Rows | % of Dataset | Interpretation                                                                                                                                                                      |
| --------------------------------------------- | -------------------: | -----------: | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Exact duplicate rows (all 10 columns)         |                `0` |  `0.0000%` | Every row has a unique `Id` (`1..568,454`).                                                                                                                                     |
| Duplicate `Id`                              |                `0` |  `0.0000%` | Primary row identifier is strictly unique.                                                                                                                                          |
| Duplicate across all columns except `Id`    |              `281` |  `0.0494%` | Identical review records stored under distinct `Id`s.                                                                                                                             |
| Duplicate `(UserId, ProductId, Time, Text)` |            `1,205` |  `0.2120%` | Repeated records for the same user, product, timestamp, and text.                                                                                                                   |
| Duplicate `(UserId, Time, Text)`            |          `174,562` | `30.7082%` | **Cross-variant mirroring:** exact same user review at the exact same timestamp replicated across multiple product ASIN variants (`99.82%` of all duplicate `Text` rows). |
| Duplicate `(UserId, Text)`                  |          `174,848` | `30.7585%` | Same reviewer posting identical text.                                                                                                                                               |
| Duplicate `Text` (any user/product)         |          `174,875` | `30.7633%` | `232,915` total rows involved (`40.97%`); only `393,579` unique texts.                                                                                                        |
| Unique `Text` with conflicting `Score`    |  `95` unique texts |           — | Identical review text associated with >1 distinct star rating.                                                                                                                      |

- **Consequence for modeling:** Identical `Text` rows are largely structural Amazon product-variant mirrors rather than random corruption, **not** safe to split randomly across train/validation/test. Failing to deduplicate or group by `Text` / `(UserId, Time, Text)` prior to splitting will leak ~31% of reviews across splits and artificially inflate evaluation metrics. No rows were deleted in Phase 01.

### 4. Score Validation

- **Dtype:** `int64`
- **Unique valid values:** `[1, 2, 3, 4, 5]`
- **Missing values:** `0` | **Non-numeric/boolean values:** `0` | **Non-integer values:** `0` | **Out-of-range (`<1` or `>5`):** `0`
- **Distribution:** `1`: `52,268` (`9.1948%`), `2`: `29,769` (`5.2368%`), `3`: `42,640` (`7.5010%`), `4`: `80,655` (`14.1885%`), `5`: `363,122` (`63.8789%`).
- **Validation verdict:** **PASS** — satisfies all schema and range rules. Final sentiment label mapping is explicitly deferred to **Phase 03 (Ahmed)**.

### 5. Other Data Quality & Integrity Findings

- **`Id` uniqueness:** **PASS** — `568,454` unique integers ranging continuously from `1` to `568,454`, `0` missing.
- **`ProductId` & `UserId` completeness:** **PASS** — `0` missing, `0` empty/whitespace strings.
- **Timestamp (`Time`) validation:** **PASS** — `0` missing, `0` non-numeric, `0` non-positive; spans `1999-10-08T00:00:00+00:00` (`939340800`) to `2012-10-26T00:00:00+00:00` (`1351209600`).
- **Unexpected negative numerical values:** **PASS** — `0` negative values across all 5 numeric columns (`Id`, `HelpfulnessNumerator`, `HelpfulnessDenominator`, `Score`, `Time`).
- **Helpfulness validation — Confirmed Invalid vs Normal Observation:**
  - **Confirmed Invalid (Genuine Validation Failure — 2 rows, `0.0004%`):**
    - `Id = 44737` (`ProductId = B001EQ55RW`, `2008-06-08`, `Score = 4`): `HelpfulnessNumerator = 3` > `HelpfulnessDenominator = 2`.
    - `Id = 64422` (`ProductId = B000MIDROQ`, `2008-10-25`, `Score = 5`): `HelpfulnessNumerator = 3` > `HelpfulnessDenominator = 1`.
  - **Normal Observation (NOT an error):** `270,052` rows (`47.5064%`) have `HelpfulnessDenominator == 0` (no helpfulness votes cast yet), while `298,402` rows (`52.4936%`) have `HelpfulnessDenominator > 0`.

### 6. Reusable Data Validation Module (`src/data/validation.py`)

Implemented a clean, read-only, type-annotated validation suite configured from `configs/data_config.yaml` (with built-in fallback defaults when `config_path=None`):

| Component / Function                                                    | Responsibility                                                                                                                     | Error vs Warning Policy                                                                                                                                                                                            |
| ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ValidationResult` (dataclass)                                        | Holds `errors`, `warnings`, `stats`, `is_valid` property, `to_dict()`, and `summary()`.                                | `is_valid` is `True` iff `len(errors) == 0`.                                                                                                                                                                 |
| `check_dataframe_structure(df)`                                       | Verifies `pd.DataFrame` type, non-zero rows/cols, duplicate column names, dtypes, and memory usage.                              | Non-DataFrame, empty DF, or duplicate col names → **Error**.                                                                                                                                                |
| `check_required_columns(df, required_columns)`                        | Checks required 10-column schema and extra columns.                                                                                | Missing required columns → **Error**; extra columns → **Warning**.                                                                                                                                   |
| `analyze_missing_values(df, text_columns, critical_non_null_columns)` | Computes NaN counts/%, empty `""`, whitespace-only, and non-string entries without mutating `df`.                              | Missing in critical columns (`Id`, `ProductId`, `UserId`, `Score`, `Text`) → **Error**; missing in optional columns (`Summary`, `ProfileName`) or blank/non-string text → **Warning**. |
| `validate_id_column(df, id_col)`                                      | Checks `Id` uniqueness, missing count, min/max.                                                                                  | Duplicate `Id` → **Error**.                                                                                                                                                                               |
| `analyze_duplicates(df, id_col, text_col, composite_cols)`            | Detects exact duplicates, non-`Id` duplicates, duplicate `Text`, and composite `(UserId, ProductId, Time, Text)` duplicates. | Duplicate content/rows → **Warning** (requires downstream decision, not assumed corrupt).                                                                                                                   |
| `validate_score_column(df, score_col, min_score, max_score)`          | Rejects booleans, non-numeric, non-finite, non-integer, and out-of-range scores; records value counts/%.                           | Non-numeric, boolean, non-integer, or out-of-range `[1, 5]` → **Error**.                                                                                                                                  |
| `validate_helpfulness(df, numerator_col, denominator_col)`            | Checks missing, non-numeric, negative, `Numerator > Denominator`, and zero-denominator counts.                                   | Missing, non-numeric, negative, or `Numerator > Denominator` → **Error**; `Denominator == 0` → **Stats only**.                                                                                   |
| `validate_time_column(df, time_col)`                                  | Checks missing, non-numeric, non-positive timestamps and UTC date span.                                                            | Missing/non-numeric → **Error**; non-positive or out-of-bounds → **Warning**.                                                                                                                        |
| `validate_numeric_non_negative(df, columns)`                          | Guards numeric columns against unexpected negative values.                                                                         | Negative values → **Error**.                                                                                                                                                                                |
| `validate_dataset(df, config_path, required_columns)`                 | Orchestrates all checks read-only and returns `ValidationResult`.                                                                | Aggregates all three tiers cleanly.                                                                                                                                                                                |

**Reuse Example:**

```python
from src.data.loader import load_dataset
from src.data.validation import validate_dataset

df = load_dataset(verify_checksum=True)
result = validate_dataset(df)
print(result.summary())
```

- **Real-dataset result:** `1 error` (`2` rows with `HelpfulnessNumerator > HelpfulnessDenominator`), `5 warnings` (`ProfileName` missing 26, `Summary` missing 27, 281 non-Id duplicates, 174,875 duplicate `Text` rows, 1,205 composite duplicates).
- **Test coverage:** 13 unit tests in `tests/test_data.py` covering valid data, empty/non-DF inputs, missing/extra columns, critical vs optional missing values, invalid/float/boolean/non-numeric scores, duplicate IDs, duplicate rows & texts, invalid helpfulness relationships, empty/whitespace/malformed text, DataFrame immutability (`assert_frame_equal`), config loading, and SHA-256 helpers — **13/13 passed**.

---

## E. Phase 02 — EDA Findings & Insights

All Phase 02 analyses were executed in `notebooks/02_eda.ipynb`. Full numerical metrics are saved in `reports/metrics/phase02_eda_summary.json`, and 9 Phase 02 figures are saved in `reports/figures/`.

### 1. Rating Distribution (`Score`, Full Dataset `n = 568,454`)

| Star Rating (`Score`) |      Review Count |         Share (%) |
| ----------------------- | ----------------: | ----------------: |
| `1`                   |            52,268 |             9.19% |
| `2`                   |            29,769 |             5.24% |
| `3`                   |            42,640 |             7.50% |
| `4`                   |            80,655 |            14.19% |
| `5`                   |           363,122 |            63.88% |
| **Total**         | **568,454** | **100.00%** |

- **Summary:** Mean = `4.1832`, Median = `5.0`, Std = `1.3104`, Skewness = `-1.461`. Most frequent rating is `5` (`63.88%`); least frequent is `2` (`5.24%`); max-to-min rating ratio (`5:2`) is **`12.20x`**.
- **Implication:** The dataset is **heavily imbalanced** toward positive reviews (`Scores 4–5` = `78.07%`). Plain accuracy will be misleading (a trivial majority-class classifier would score ~78% in 3-class or ~84% in binary). Downstream evaluation must prioritize **Macro-F1**, **per-class Precision/Recall**, and **PR-AUC**.

### 2. Candidate Classification Analysis (Exploratory Only — Non-Final)

| Candidate Mapping                                 | Class               |   Count | Share of Retained (%) | Share of Full Dataset (%) | Imbalance Ratio       |
| ------------------------------------------------- | ------------------- | ------: | --------------------: | ------------------------: | --------------------- |
| **Binary Candidate** (`Score 3` excluded) | Negative (`1–2`) |  82,037 |                15.60% |                    14.43% | `5.41:1` (Pos:Neg)  |
| **Binary Candidate** (`Score 3` excluded) | Positive (`4–5`) | 443,777 |                84.40% |                    78.07% | `5.41:1` (Pos:Neg)  |
| **Binary Candidate** (`Score 3` excluded) | Excluded (`3`)    |  42,640 |                    — |                     7.50% | —                    |
| **3-Class Candidate** (All reviews)         | Negative (`1–2`) |  82,037 |                14.43% |                    14.43% | `5.41:1` (Pos:Neg)  |
| **3-Class Candidate** (All reviews)         | Neutral (`3`)     |  42,640 |                 7.50% |                     7.50% | `10.41:1` (Pos:Neu) |
| **3-Class Candidate** (All reviews)         | Positive (`4–5`) | 443,777 |                78.07% |                    78.07% | Majority class        |

- **Deduplication stability check:** On unique review texts (`n = 393,579`), the 3-class distribution remains nearly identical (`14.50%` Negative, `7.56%` Neutral, `77.94%` Positive), confirming that class imbalance is intrinsic to the corpus rather than an artifact of duplicate texts.
- **Effect of excluding `Score = 3`:** Removes `42,640` rows (`7.50%`), eliminates the weakest minority and most semantically mixed class, and simplifies polarity separation—at the cost of losing neutral sentiment detection.
- **Governance note:** Original `df["Score"]` was never modified. The final classification strategy belongs strictly to **Ahmed (Phase 03 — Label Engineering)**.

### 3. Review Length Analysis (`Text`, Full Dataset `n = 568,454`)

| Metric               |   Mean |    Std | Min | P1 |  P5 | P25 | Median (P50) | P75 | P90 |   P95 |   P99 | P99.9 |    Max | IQR Fence | Outliers (> Fence) |
| -------------------- | -----: | -----: | --: | -: | --: | --: | -----------: | --: | --: | ----: | ----: | ----: | -----: | --------: | -----------------: |
| **Characters** | 436.22 | 445.34 |  12 | 85 | 110 | 179 |          302 | 527 | 877 | 1,202 | 2,166 | 4,622 | 21,409 |   1,049.0 |     38,864 (6.84%) |
| **Words**      |  80.26 |  79.46 |   3 | 16 |  21 |  33 |           56 |  98 | 161 |   218 |   388 |   822 |  3,432 |     195.5 |     37,184 (6.54%) |

#### Sequence-Length Budget Exceedance (Full Dataset)

| Word Threshold    | Reviews Exceeding Threshold | Share of Dataset (%) |
| ----------------- | --------------------------: | -------------------: |
| `> 64` words    |                     245,994 |               43.27% |
| `> 128` words   |                      89,702 |               15.78% |
| `> 256` words   |                      18,788 |                3.31% |
| `> 384` words   |                       5,857 |                1.03% |
| `> 512` words   |                       2,261 |                0.40% |
| `> 1,000` words |                         185 |                0.03% |

- **Implications:** Review length is heavily right-skewed (`Median = 56` words vs `Mean = 80.26` words, `Max = 3,432` words). Given subword expansion (~1.25–1.35× word count), `max_length = 128` tokens would truncate roughly ~20–25% of reviews, whereas `max_length = 256` covers ~93–95% and `max_length = 512` covers >99% of the dataset.

### 4. Empty & Very Short Reviews (`Text`, Full Dataset `n = 568,454`)

| Category                            | Count | Share (%) |
| ----------------------------------- | ----: | --------: |
| Missing `Text` (`NaN`/`None`) |     0 |   0.0000% |
| Empty string (`""`)               |     0 |   0.0000% |
| Whitespace-only string              |     0 |   0.0000% |
| Zero alphanumeric words             |     0 |   0.0000% |
| Very short (`<= 1` word)          |     0 |   0.0000% |
| Very short (`<= 3` words)         |     2 |   0.0004% |
| Very short (`<= 5` words)         |     4 |   0.0007% |
| Very short (`<= 10` words)        |   149 |   0.0262% |
| Short (`<= 20` characters)        |     2 |   0.0004% |

- **Interpretation:** Unlike many noisy web scrapes, this corpus contains zero blank reviews and only `149` reviews (`0.0262%`) with `<= 10` words. Nonetheless, aggressive stopword/punctuation removal in Phase 04 could empty the shortest reviews; Yasmin should verify post-cleaning non-emptiness and test whether appending `Summary` stabilizes short reviews. No rows were removed.

### 5. Text Quality Patterns (`Text`, Full Dataset `n = 568,454`)

| Text Pattern (Vectorized Regex)                                                                              | Matching Reviews | Share (%) | Preprocessing Relevance (Phase 04)                                                                                                      |
| ------------------------------------------------------------------------------------------------------------ | ---------------: | --------: | --------------------------------------------------------------------------------------------------------------------------------------- |
| Excessive Whitespace (`2+` spaces/tabs/newlines)                                                           |          276,677 |  48.6718% | Normalize to single spaces across all tracks.                                                                                           |
| Numeric Digits (`\d`)                                                                                      |          198,704 |  34.9552% | Often denote quantities, prices, or ratings (e.g., `"5 stars"`, `"$10"`): avoid blind deletion without testing.                     |
| HTML Tags (`<br />`, `<a>`, etc.)                                                                        |          147,324 |  25.9166% | **High priority:** replace `<br />` with space before stripping tags to prevent word fusion (e.g., `bummed.<br /><br />Now`). |
| Repeated Punctuation (`!!`, `??`, `...`)                                                               |           98,650 |  17.3541% | Sentiment intensity cue — preserve for Transformers; test normalization for TF-IDF.                                                    |
| ALL-CAPS Words (`4+` uppercase letters)                                                                    |           73,285 |  12.8920% | Emphasis cue (`LOVED`, `NEVER`) — preserve casing in cased Transformers; lowercase for TF-IDF.                                     |
| Special Symbols (`@#$%*~^`) | 48,305 | 8.4976% | Clean selectively (e.g., `$` signals price complaints). |                  |           |                                                                                                                                         |
| Elongated Words (`3+` repeated letters)                                                                    |           21,091 |   3.7102% | Expressive spelling (`soooo`, `greatt`) — optionally cap repeats to 2 chars for Traditional ML.                                    |
| URLs (`http/https/www`)                                                                                    |           11,785 |   2.0732% | Replace with space or `<URL>` token (frequently wrapped in `<a href="...">`).                                                       |
| HTML Entities (`&amp;`, `&quot;`, `&#8243;`)                                                           |            1,857 |   0.3267% | Decode with `html.unescape()` before tokenization.                                                                                    |
| Non-ASCII / Unicode Characters                                                                               |            1,083 |   0.1905% | Normalize with `unicodedata.normalize("NFKC", ...)` where appropriate.                                                                |
| Control / Replacement Chars (`\x00-\x1f`, `\ufffd`)                                                      |                4 |   0.0007% | Strip malformed control characters cleanly.                                                                                             |

### 6. `Summary` vs `Text` Comparison

| Field       | Missing Count (%) | Empty/WS | Mean Chars | Median Chars | Mean Words | Median Words | P95 Words | Max Words |
| ----------- | ----------------: | -------: | ---------: | -----------: | ---------: | -----------: | --------: | --------: |
| `Summary` |      27 (0.0047%) |        0 |      23.45 |         20.0 |       4.11 |          4.0 |       9.0 |        42 |
| `Text`    |       0 (0.0000%) |        0 |     436.22 |        302.0 |      80.26 |         56.0 |     218.0 |     3,432 |

- **Exact case-insensitive match (`Summary == Text`, full dataset):** `30` rows (`0.0053%`).
- **Lexical overlap analysis (reproducible sample `n = 50,000`, `seed = 42`):**
  - `Summary` is an exact substring of `Text`: **`6.70%`**
  - Summaries containing at least 1 word absent from `Text`: **`83.03%`**
  - Mean percentage of `Summary` words absent from `Text`: **`50.34%`**
  - Mean word-level Jaccard similarity: **`0.0444`**
- **Exploratory feature input assessment:** `Text` only is a clean, 100%-complete baseline; `Summary` only is too terse (~4 words) and misses context; **`Summary + Text`** (filling the `27` missing summaries with `""` and separating with `". "` or `[SEP]`) adds concentrated sentiment-bearing vocabulary in `83%` of reviews and should be experimentally validated via ablation in Phases 04–08.

### 7. Additional EDA Analyses

1. **Temporal Volume & Rating Drift (`Time`, Full Dataset 1999–2012):**
   - *Question:* How do review volume and mean rating evolve across the 13-year span?
   - *Results:* Review volume grows exponentially from `6` reviews in 1999 and `1,335` in 2005 to `85,884` in 2010, `163,299` in 2011, and `198,659` in 2012 (`63.67%` of all rows fall in 2011–2012). Mean `Score` gradually declines from `4.446` (2005) and `4.391` (2007) to `4.199` (2010), `4.144` (2011), and `4.118` (2012), as negative share (`1–2`) rises from `9.70%` (2007) to `15.89%` (2012).
   - *Modeling impact:* Mild temporal drift (`Spearman(Time, Score) = -0.1244`); an optional temporal holdout sanity check alongside stratified group splitting would verify temporal robustness.
2. **Review Length vs Star Rating (Full Dataset):**
   - *Question:* Do dissatisfied or neutral customers write longer reviews than satisfied customers?
   - *Results:* `Score = 3` reviews are longest (`Mean = 95.65`, `Median = 70.0` words), followed by `Score = 4` (`91.39` / `65.0`), `Score = 2` (`90.04` / `67.0`), `Score = 1` (`87.32` / `62.0`), while `Score = 5` reviews are shortest (`Mean = 74.17`, `Median = 52.0` words).
   - *Modeling impact:* Negative and neutral reviews are systematically ~18–29% longer than 5-star reviews; aggressive early truncation disproportionately loses nuance from minority classes (`Scores 1–3`).
3. **Validated Helpfulness Ratio vs Star Rating:**
   - *Question:* How does perceived review helpfulness relate to `Score` after excluding unvoted (`Den == 0`) and invalid (`Num > Den`) rows?
   - *Results:* Across validated reviews with `Denominator >= 5`, mean helpfulness ratio increases monotonically with rating: `53.2%` (`Score 1`) → `56.9%` (`Score 2`) → `65.5%` (`Score 3`) → `84.4%` (`Score 4`) → `89.7%` (`Score 5`). Across all `298,400` validated voted reviews (`Den >= 1`), ratios rise from `53.9%` (`Score 1`) to `87.2%` (`Score 5`).
   - *Modeling impact:* Helpfulness metadata is post-publication feedback unavailable at inference time for new reviews and must **not** be used as a leakage feature in production sentiment classification.
4. **Spearman Rank Correlation Matrix (`n = 298,400` Validated Voted Reviews):**
   - *Key correlations:* `HelpNum` vs `HelpDen` = `+0.81`, `Score` vs `HelpRatio` = `+0.39`, `WordCount` vs `SummaryWords` = `+0.30`, `Time` vs `HelpDen` = `-0.29` (older reviews had more exposure time to collect votes), `WordCount` vs `HelpNum` = `+0.18`, `Score` vs `WordCount` = `-0.07`.

---

## F. Key Findings & Important Insights

Ranked by impact on downstream project validity and modeling performance:

1. **Critical Train/Test Leakage Risk from Cross-Variant Duplicate Reviews**

   - **Evidence:** `174,875` extra duplicate `Text` rows (`30.76%` of dataset; `232,915` rows involved), of which `174,562` (`99.82%`) share `(UserId, Time, Text)` across distinct `ProductId`s.
   - **Why it matters:** A naive random or stratified split will place exact copies of the same review in both training and test sets, invalidating model comparisons and overstating generalization.
   - **Relevant owner/phase:** **Ahmed (Phase 03 — Data Splitting)** & **Khaled (Evaluation)**.
   - **Status:** **Confirmed finding.**
2. **Severe Class Imbalance Dominated by 5-Star Reviews**

   - **Evidence:** `Score = 5` is `63.88%` (`363,122`); `Scores 4–5` are `78.07%` (`443,777`); Binary Pos:Neg = `5.41:1`; 3-Class Pos:Neu = `10.41:1` (`Score = 3` is `7.50%`). Persists on unique texts (`77.94%` Pos / `14.50%` Neg / `7.56%` Neu).
   - **Why it matters:** Unweighted models optimize for positive precision while under-recalling negative/neutral reviews; accuracy alone cannot measure model quality.
   - **Relevant owner/phase:** **Ahmed (Phase 03)**, **Fatma (Phase 05–06)**, **Mazhar (Phase 07–08)**, **Khaled (Evaluation)**.
   - **Status:** **Confirmed finding.**
3. **Widespread HTML Markup and Whitespace Artifacts in Raw Review Text**

   - **Evidence:** `147,324` reviews (`25.92%`) contain HTML tags (especially `<br />`), `276,677` (`48.67%`) have excessive whitespace, `11,785` (`2.07%`) contain URLs, and `1,857` (`0.33%`) contain HTML entities.
   - **Why it matters:** Stripping `<br />` without inserting spaces fuses adjacent words and corrupts TF-IDF vocabularies and subword tokenization.
   - **Relevant owner/phase:** **Yasmin (Phase 04 — Text Preprocessing)**.
   - **Status:** **Confirmed finding.**
4. **Strong Potential Benefit of Combining `Summary + Text`**

   - **Evidence:** `83.03%` of sampled summaries (`n = 50,000`, `seed = 42`) introduce at least one token not present in `Text` (`50.34%` average novel words per summary), while exact `Summary == Text` occurs in only `0.0053%` (`30` rows).
   - **Why it matters:** Review titles distill the reviewer's polarity concisely and may substantially boost recall on long or nuanced reviews.
   - **Relevant owner/phase:** **Yasmin (Phase 04)**, **Fatma (Phase 05–06)**, **Mazhar (Phase 07–08)**.
   - **Status:** **Hypothesis requiring experimental ablation (`Text` vs `Summary + Text`).**
5. **Right-Skewed Review Lengths with Disproportionately Longer Minority-Class Reviews**

   - **Evidence:** Overall median = `56` words, mean = `80.26`, P95 = `218`, P99 = `388`, max = `3,432`; `15.78%` exceed `128` words and `3.31%` exceed `256` words. Neutral (`Score 3`, mean `95.65`) and negative (`Score 1–2`, mean `87.3–90.0`) reviews are longer than 5-star reviews (`74.17`).
   - **Why it matters:** Choosing `max_length = 128` risks truncating the sentiment-bearing conclusions of minority-class reviews, whereas `max_length = 256`–`384` captures ~95–99% at manageable compute cost.
   - **Relevant owner/phase:** **Mazhar (Phase 07–08 — Deep Learning & Transformers)**.
   - **Status:** **Confirmed distribution; optimal `max_length` requires experimental verification.**
6. **Label Ambiguity: Conflicting Ratings on Identical Texts and Neutral Reviews (`Score = 3`)**

   - **Evidence:** `95` unique review texts carry more than one distinct `Score`; `42,640` reviews (`7.50%`) are `Score = 3` and have the longest median length (`70` words), characteristic of mixed pro/con feedback.
   - **Why it matters:** Directly affects label noise ceiling and binary vs 3-class separability.
   - **Relevant owner/phase:** **Ahmed (Phase 03 — Label Engineering)** & **Khaled (Error Analysis)**.
   - **Status:** **Confirmed finding (policy decision belongs to Ahmed).**
7. **Corpus Size & Compute Constraints (~568K Raw / ~394K Unique Rows, 313–446 MB in RAM)**

   - **Evidence:** Full DataFrame occupies `313.06 MB` (pandas 3.0) to `445.77 MB` deep (pandas 2.3). Fine-tuning Transformer models on ~394K–568K rows at `max_length = 256`–`512` is computationally heavy without GPU batching/mixed precision or stratified subsampling for rapid prototyping.
   - **Why it matters:** Requires vectorized preprocessing, sparse TF-IDF matrices, and disciplined compute budgeting for Deep Learning/Transformers.
   - **Relevant owner/phase:** **Yasmin (Phase 04)**, **Fatma (Phase 05–06)**, **Mazhar (Phase 07–08)**.
   - **Status:** **Confirmed finding.**
8. **Temporal Skew & Gradual Rating Drift (1999–2012)**

   - **Evidence:** `63.67%` of reviews occur in 2011–2012; negative share rises from `9.70%` (2007) to `15.89%` (2012) while mean score declines from `4.39` to `4.12` (`Spearman(Time, Score) = -0.1244`).
   - **Why it matters:** Evaluating solely on random splits may overlook mild temporal distribution shift.
   - **Relevant owner/phase:** **Ahmed (Phase 03 — Data Splitting)** & **Khaled (Evaluation)**.
   - **Status:** **Confirmed pattern; impact on model accuracy requires testing.**
9. **Isolated Helpfulness Integrity Violations & Non-Leakage Feature Boundary**

   - **Evidence:** `2` rows (`Id = 44737`, `64422`) violate `HelpfulnessNumerator <= HelpfulnessDenominator`; `47.51%` have `0` votes; `Score` correlates at `+0.39` with `HelpRatio`.
   - **Why it matters:** Confirms the value of automated validation while highlighting that helpfulness votes are post-hoc signals unavailable at inference time.
   - **Relevant owner/phase:** **All modeling phases & Khaled (ML Engineering)**.
   - **Status:** **Confirmed finding.**

---

## G. Recommendations for Other Team Members

> All items below are evidence-based **recommendations**, not finalized decisions or implemented modules.

### Ahmed — Phase 03 (Label Engineering & Data Splitting)

- **Label Mapping Decision:** Explicitly compare Binary (`1–2` vs `4–5`, dropping `42,640` / `7.50%` `Score = 3` rows; `5.41:1` imbalance) vs 3-Class (`1–2`, `3`, `4–5`; `10.41:1` Pos:Neu imbalance) and document the business/academic rationale.
- **Conflicting Labels:** Define a reproducible rule for the `95` unique `Text` values carrying multiple `Score`s (e.g., drop conflicting texts or resolve by deterministic tie-breaking) prior to splitting.
- **Leakage-Safe Splitting (Critical):** Either deduplicate on `(UserId, Time, Text)` / `Text` before splitting (~`393,579` unique texts) **or** use `StratifiedGroupKFold` / grouped stratified splitting keyed by `Text` hash so identical review texts never span Train, Validation, and Test.
- **Temporal Validation:** Retain `Time` metadata to optionally run a secondary temporal holdout evaluation (e.g., testing on late-2012 reviews) to check drift resilience.

### Yasmin — Phase 04 (Text Preprocessing & Feature Engineering)

- **Missing & Short Text Handling:** `Text` has `0` missing/empty values; `Summary` has `27` missing values (`0.0047%`) which should be filled with `""` if concatenated. Guard the `149` very short reviews (`<= 10` words) against becoming empty strings after stopword removal.
- **HTML & URL Cleaning:** Replace `<br\s*/?>` with a single space before stripping HTML tags (`25.92%` of reviews), decode HTML entities via `html.unescape` (`0.33%`), remove/normalize URLs (`2.07%`), collapse excessive whitespace (`48.67%`), and strip the `4` control/replacement characters.
- **Track-Specific Normalization & Negation Preservation:**
  - *Traditional ML track:* Lowercase, normalize elongated letters cautiously (`3.71%`), and **preserve negation words** (`not`, `no`, `never`, `n't`, `hardly`, `neither`) when removing stopwords so sentiment polarity is not inverted.
  - *Transformer track:* Apply **minimal cleaning** (HTML/entity/URL/whitespace cleanup only); keep casing (`12.89%` ALL-CAPS), punctuation (`17.35%` repeated `!!`/`??`), and contractions intact for pretrained tokenizers.
- **Input Feature Ablation:** Support configurable input modes (`text_only` vs `summary_plus_text`, e.g. `Summary + ". " + Text`) so Fatma and Mazhar can experimentally verify the impact of `Summary`'s `50.34%` novel vocabulary.

### Fatma — Phase 05–06 (Baseline & Traditional Machine Learning)

- **TF-IDF Configuration:** Start with word n-grams `(1, 2)` (capturing negation bigrams such as `"not good"`, `"never again"`), `sublinear_tf=True`, and `min_df` tuning (`min_df=5`–`10`) to control vocabulary size across ~394K–568K reviews.
- **Handling Imbalance:** Use `class_weight="balanced"` (Logistic Regression, LinearSVC) and evaluate primarily on **Macro-F1**, **Negative/Neutral Recall**, and **PR-AUC** rather than Accuracy.
- **Text Length & Efficiency:** Sparse CSR matrices with linear classifiers scale efficiently to the full dataset without truncating long reviews (`> 256` words, which are disproportionately negative/neutral).
- **Suggested Experiments:** Compare (a) `Text` only vs `Summary + Text`, (b) unigrams vs unigrams+bigrams, (c) default vs balanced class weights, and (d) probability threshold tuning on the validation split.

### Mazhar — Phase 07–08 (Deep Learning & Transformers)

- **Sequence Length & Truncation:**
  - For CNN/BiLSTM (Phase 07): `max_seq_len = 256` words covers **`96.69%`** of reviews (`P95 = 218` words), avoiding excessive padding from the `3,432`-word maximum while retaining almost all negative/neutral content.
  - For Transformers (Phase 08): Test `max_length = 256` tokens as a fast baseline and `max_length = 384` or `512` tokens for final fine-tuning (remembering ~1.3× subword expansion and that `Score = 1–3` reviews are longer than `Score = 5`). Consider head+tail truncation for the rare `0.4%`–`3.3%` very long reviews.
- **Vocabulary & Tokenization:** For scratch embeddings/LSTM, cap vocabulary via frequency threshold to filter typos/URLs/rare product SKUs; for Transformers, rely on native BPE/WordPiece tokenizers with light HTML-only cleaning.
- **Loss & Compute Efficiency:** Use **class-weighted Cross-Entropy** or **Focal Loss** for the `5.41:1` / `10.41:1` imbalance; leverage mixed precision (`fp16`/`bf16`), dynamic batch padding (`DataCollatorWithPadding`), and gradient accumulation on GPU; prototype on a fixed-seed stratified subset before full-corpus fine-tuning.

---

## H. Complete File Change Log

### 1. Notebooks

- **`notebooks/01_data_understanding.ipynb`** — **Modified** (was 0-byte placeholder)
  - *What changed:* Built and executed complete 25-cell Phase 01 notebook (15 code cells, 10 Arabic+English markdown cells).
  - *Why necessary:* Phase 01 Task 02 deliverable for data inspection, missing/duplicate/score/integrity verification, and validation module integration.
  - *Main contents:* Sections A–H covering HF metadata & SHA-256 verification, structure & memory audit, missing vs blank analysis, multi-granularity duplicate breakdown, `Score` validation, `Helpfulness`/`Time` checks, `validate_dataset(df)` integration, 3 saved figures, and JSON metrics export.
  - *Dependencies:* `src/data/loader.py`, `src/data/validation.py`, `configs/data_config.yaml`.
  - *Tested:* Yes — executed end-to-end (`15/15` cells, `0` errors).
- **`notebooks/02_eda.ipynb`** — **Modified** (was 0-byte placeholder)
  - *What changed:* Built and executed complete 31-cell Phase 02 EDA notebook (17 code cells, 14 Arabic+English markdown cells).
  - *Why necessary:* Phase 02 Tasks 01–08 deliverable for quantitative exploratory analysis and evidence-based recommendations.
  - *Main contents:* Rating distribution, exploratory Binary & 3-Class scenarios, review length & outlier analysis, empty/very short review audit, 11-pattern vectorized text quality scan, `Summary` vs `Text` analysis, temporal/length/helpfulness/Spearman analyses, 9 saved figures, JSON metrics export, and structured Phase 03–08 recommendations.
  - *Dependencies:* `src/data/loader.py`, `configs/data_config.yaml`.
  - *Tested:* Yes — executed end-to-end (`17/17` cells, `0` errors).

### 2. Source Code

- **`src/data/loader.py`** — **Modified**
  - *What changed:* Preserved `load_data_config()`, `get_dataset_path()`, and `load_dataset()` backward-compatible API; added `compute_file_sha256()`, `verify_file_checksum()`, `get_dataset_metadata()`, optional `verify_checksum: bool = False`, and cache-first resolution (`local_files_only=True`) for pinned 40-char commit SHAs.
  - *Why necessary:* Phase 01 Task 01 reproducibility, checksum integrity verification, and offline cache reliability.
  - *Dependencies:* `configs/data_config.yaml`, `huggingface_hub`, `pandas`, `pyyaml`.
  - *Tested:* Yes — verified via `tests/test_data.py` and real-dataset execution with `verify_checksum=True`.
- **`src/data/validation.py`** — **Modified** (was 0-byte placeholder)
  - *What changed:* Implemented complete reusable read-only validation module (`ValidationResult` + 10 modular validation functions).
  - *Why necessary:* Phase 01 Task 03 deliverable separating structural errors, data-quality warnings, and informational statistics without mutating input DataFrames.
  - *Dependencies:* `src/data/loader.py`, `configs/data_config.yaml`, `numpy`, `pandas`.
  - *Tested:* Yes — 10 dedicated unit tests in `tests/test_data.py` plus full `568,454`-row dataset execution.

### 3. Configuration

- **`configs/data_config.yaml`** — **Modified**
  - *What changed:* Replaced mutable `revision: "main"` with immutable SHA `21a29ac81a1accede2625f4fd773a51e5df9d2d1`; recorded `sha256`, `file_size_bytes`, `blob_id`, `created_at`, `last_modified`; added `schema`, `validation`, and `eda` configuration sections.
  - *Why necessary:* Centralizes dataset versioning, schema definitions, score bounds, random seed (`42`), and output paths to eliminate hardcoding across modules and notebooks.
  - *Dependencies:* Read by `src/data/loader.py`, `src/data/validation.py`, and both notebooks.
  - *Tested:* Yes — validated by `TestDataConfigLoader` unit tests and both notebooks.

### 4. Tests

- **`tests/test_data.py`** — **Modified** (was 0-byte placeholder)
  - *What changed:* Added 13 synthetic unit tests across `TestDataValidation` (10 tests) and `TestDataConfigLoader` (3 tests) using `unittest.TestCase` (compatible with both `unittest` and `pytest`).
  - *Why necessary:* Section 7 testing requirements covering all mandatory validation scenarios and DataFrame immutability without downloading the full dataset.
  - *Dependencies:* `src/data/loader.py`, `src/data/validation.py`, `configs/data_config.yaml`.
  - *Tested:* Yes — `13/13` passed on Python 3.14.6 (`0.192s`) and Python 3.10.11 (`0.145s`).

### 5. Documentation

- **`docs/dataset_documentation.md`** — **Modified** (was 0-byte placeholder)
  - *What changed:* Authored complete verified dataset documentation covering HF source, pinned SHA, SHA-256, dimensions, schema, missing/duplicate/score/helpfulness findings, EDA conclusions, and limitations.
  - *Why necessary:* Section 6 documentation requirement for team reference.
  - *Dependencies:* Grounded in `configs/data_config.yaml`, `reports/metrics/phase01_validation_summary.json`, `reports/metrics/phase02_eda_summary.json`.
  - *Tested:* Verified every figure directly against executed outputs.
- **`README.md`** — **Modified**
  - *What changed:* Expanded single-line stub into project overview, team phase ownership table, pinned dataset metadata, quickstart, test commands, and Phase 01–02 deliverable index.
  - *Why necessary:* Section 6 documentation & onboarding clarity.
  - *Dependencies:* References `requirements.txt`, `configs/data_config.yaml`, `src/data/`, `tests/test_data.py`, `docs/dataset_documentation.md`.
  - *Tested:* Commands verified directly in CLI.

### 6. Reports and Figures

All files below are **Created** (untracked under `reports/`):

- **`reports/figures/01_missing_values.png`** — Phase 01 actual NaN vs empty/whitespace chart (generated by `01_data_understanding.ipynb`; visually verified).
- **`reports/figures/01_duplicate_analysis.png`** — Phase 01 multi-granularity duplicate breakdown chart (generated by `01_data_understanding.ipynb`; visually verified).
- **`reports/figures/01_score_validation.png`** — Phase 01 validated `Score` frequency chart (generated by `01_data_understanding.ipynb`; visually verified).
- **`reports/figures/02_rating_distribution.png`** — Phase 02 rating count and percentage side-by-side plot (generated by `02_eda.ipynb`; visually verified).
- **`reports/figures/02_exploratory_class_distributions.png`** — Phase 02 Binary vs 3-Class exploratory comparison (generated by `02_eda.ipynb`; visually verified).
- **`reports/figures/02_review_length_distribution.png`** — Phase 02 character & word count distributions (linear `<= P99` + full-range `log10`; visually verified).
- **`reports/figures/02_review_length_outliers.png`** — Phase 02 log-scale box plots displaying full outlier tail (generated by `02_eda.ipynb`; visually verified).
- **`reports/figures/02_text_quality_patterns.png`** — Phase 02 prevalence bar chart of 11 text quality patterns across all 568,454 rows (visually verified).
- **`reports/figures/02_summary_vs_text.png`** — Phase 02 `Summary` word count and novel-word percentage distribution (visually verified).
- **`reports/figures/02_temporal_trends.png`** — Phase 02 annual review volume and mean rating trend 1999–2012 (visually verified).
- **`reports/figures/02_length_and_helpfulness_vs_score.png`** — Phase 02 mean/median word count and validated helpfulness ratio by `Score` (visually verified).
- **`reports/figures/02_correlation_heatmap.png`** — Phase 02 Spearman rank correlation heatmap on `n = 298,400` validated voted reviews (visually verified).
- **`reports/metrics/phase01_validation_summary.json`** — Machine-readable Phase 01 validation & duplicate summary JSON (generated by `01_data_understanding.ipynb`).
- **`reports/metrics/phase02_eda_summary.json`** — Machine-readable Phase 02 EDA statistics JSON (generated by `02_eda.ipynb`).
- **`reports/phase_01_02_completion_report.md`** — This mandatory final technical completion report.

### 7. Dependencies

- **`requirements.txt`** — **Modified**
  - *What changed:* Added `numpy`, `matplotlib`, and `seaborn` alongside existing `pandas`, `huggingface_hub`, and `pyyaml`.
  - *Why necessary:* Explicit declaration of standard numerical and visualization libraries used by `src/data/validation.py` and the Phase 01/02 notebooks.
  - *Tested:* Verified all 6 packages import cleanly in both Python 3.14.6 and Python 3.10.11.

### 8. Other Changes

- None. `.gitignore`, `main`, `develop`, and all other team members' placeholder files (`src/data/splitting.py`, `src/preprocessing/*`, `src/models/*`, `notebooks/03`–`10`, etc.) were **not modified**.

### Git Summary Outputs

**`git status --short`** (before adding this report file; `reports/` includes this report as well):

```text
 M README.md
 M configs/data_config.yaml
 M docs/dataset_documentation.md
 M notebooks/01_data_understanding.ipynb
 M notebooks/02_eda.ipynb
 M requirements.txt
 M src/data/loader.py
 M src/data/validation.py
 M tests/test_data.py
?? reports/
```

**`git diff --name-status`:**

```text
M	README.md
M	configs/data_config.yaml
M	docs/dataset_documentation.md
M	notebooks/01_data_understanding.ipynb
M	notebooks/02_eda.ipynb
M	requirements.txt
M	src/data/loader.py
M	src/data/validation.py
M	tests/test_data.py
```

**`git diff --stat`:**

```text
 README.md                             |   66 +-
 configs/data_config.yaml              |   53 +-
 docs/dataset_documentation.md         |  161 ++
 notebooks/01_data_understanding.ipynb | 1965 +++++++++++++++++++++++
 notebooks/02_eda.ipynb                | 2836 +++++++++++++++++++++++++++++++++
 requirements.txt                      |    3 +
 src/data/loader.py                    |   75 +-
 src/data/validation.py                |  755 +++++++++
 tests/test_data.py                    |  268 ++++
 9 files changed, 6170 insertions(+), 12 deletions(-)
```

*Untracked files under `reports/` (not shown in `git diff`):* 12 PNG figures in `reports/figures/`, 2 JSON summaries in `reports/metrics/`, and `reports/phase_01_02_completion_report.md` (15 untracked files total).

---

## I. Testing & Execution Report

### 1. Verification Commands & Outcomes

| Task                                                 | Exact Command                                                                                                                             | Result                | Actual Output / Notes                                                                                                                                                                                                                                     |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **HF Revision & Checksum Verification**        | `python -c "from huggingface_hub import HfApi, hf_hub_download; ..."` (run with network access)                                         | **PASSED**      | Resolved commit `21a29ac81a1accede2625f4fd773a51e5df9d2d1`, downloaded `301,472,546` bytes to HF cache, verified SHA-256 `414428bd...af8a` matches HF LFS digest. Warning: Windows symlink cache notice & unauthenticated HF Hub rate-limit notice. |
| **Offline Cached Loader + Full Validation**    | `python -c "from src.data.loader import load_dataset, get_dataset_path; from src.data.validation import validate_dataset; ..."`         | **PASSED**      | Loaded `(568454, 10)` from local HF cache with `verify_checksum=True` (`15s` total); returned `1` expected data-integrity error (`2` helpfulness rows) and `5` warnings.                                                                      |
| **Unit Tests (Python 3.14.6 / pandas 3.0.3)**  | `python -m unittest discover -s tests -p "test_data.py" -v`                                                                             | **PASSED**      | `Ran 13 tests in 0.192s — OK`. Zero warnings, zero network calls.                                                                                                                                                                                      |
| **Unit Tests (Python 3.10.11 / pandas 2.3.3)** | `& "C:\Users\IT\AppData\Local\Programs\Python\Python310\python.exe" -m unittest discover -s tests -p "test_data.py" -v`                 | **PASSED**      | `Ran 13 tests in 0.145s — OK`. Confirms cross-version compatibility across pandas 2.x and 3.x.                                                                                                                                                         |
| **Existing Project Tests**                     | Inspected `tests/test_models.py`, `test_pipeline.py`, `test_preprocessing.py`                                                       | **N/A (Empty)** | All 3 files are `0`-byte placeholders belonging to later phases; left untouched.                                                                                                                                                                        |
| **Phase 01 Notebook Execution**                | `python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/01_data_understanding.ipynb` | **PASSED**      | Exit code `0` (`44s`), wrote `284,816` bytes; `15/15` code cells executed, `0` errors. Generated 3 figures + `phase01_validation_summary.json`.                                                                                               |
| **Phase 02 Notebook Execution**                | `python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/02_eda.ipynb`                | **PASSED**      | Exit code `0` (`1m34s`), wrote `920,888` bytes; `17/17` code cells executed, `0` errors. Generated 9 figures + `phase02_eda_summary.json`.                                                                                                    |
| **Notebook Output Error Scan**                 | Python JSON audit across all code cells of both notebooks                                                                                 | **PASSED**      | `01_data_understanding.ipynb`: `15/15` executed, `0` errors; `02_eda.ipynb`: `17/17` executed, `0` errors.                                                                                                                                    |
| **Visualization QA**                           | Direct visual inspection of all 12 saved PNGs                                                                                             | **PASSED**      | All 12 charts render cleanly with readable titles, labels, and legends. (Minor note: rightmost bar text in `02_text_quality_patterns.png` approaches right plot border but remains fully legible.)                                                      |

### 2. Notebook Execution Status Table

| Notebook                                  | Execution Status                                | Errors | Notes                                                                                                                                                                                   |
| ----------------------------------------- | ----------------------------------------------- | ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `notebooks/01_data_understanding.ipynb` | **FULLY EXECUTED** (`15/15` code cells) | `0`  | Executed end-to-end via `jupyter nbconvert --execute --inplace` in `44s` on Python 3.10.11 / pandas 2.3.3; verified SHA-256, saved 3 figures & `phase01_validation_summary.json`. |
| `notebooks/02_eda.ipynb`                | **FULLY EXECUTED** (`17/17` code cells) | `0`  | Executed end-to-end via `jupyter nbconvert --execute --inplace` in `1m34s` on Python 3.10.11 / pandas 2.3.3; saved 9 figures & `phase02_eda_summary.json`.                        |

### 3. Untested Items

- Running tests specifically via the `pytest` CLI runner could not be performed because `pytest` is not installed in the local environment; `unittest` discovery was used instead on both Python installations.

---

## J. Dependencies & Environment

### Dependency Changes (`requirements.txt`)

- **Added:** `numpy`, `matplotlib`, `seaborn` — required for vectorized numerical analytics and Phase 01/02 visualizations; all three were already installed locally.
- **Updated:** None (unpinned version style matching original `requirements.txt` preserved).
- **Removed:** None.

### Environment & Library Versions Observed

| Component                                              | CLI Environment (Tests & Validation) | Jupyter Kernel Environment (Notebook Execution) |
| ------------------------------------------------------ | ------------------------------------ | ----------------------------------------------- |
| **OS**                                           | Windows 11 (`10.0.26300`)          | Windows 11 (`10.0.26300`)                     |
| **Python**                                       | `3.14.6`                           | `3.10.11`                                     |
| **`pandas`**                                   | `3.0.3`                            | `2.3.3`                                       |
| **`numpy`**                                    | `2.5.0`                            | `2.2.6`                                       |
| **`huggingface_hub`**                          | `1.33.0`                           | `1.33.0`                                      |
| **`pyyaml`**                                   | `6.0.3`                            | `6.0.3`                                       |
| **`matplotlib`**                               | `3.11.0`                           | `3.10.9`                                      |
| **`seaborn`**                                  | `0.13.2`                           | `0.13.2`                                      |
| **`nbconvert` / `nbclient` / `ipykernel`** | `7.17.1` / `0.11.0` / `7.3.0`  | `7.17.1` / `0.11.0` / `7.3.0`             |
| **`pytest`**                                   | Not installed                        | Not checked (`unittest` used)                 |

### Environment Limitations Encountered

- **Two Python versions on host:** CLI invoked Python 3.14.6 while Jupyter's `python3` kernelspec invoked Python 3.10.11. Both environments were verified so all modules and tests work cleanly across pandas 2.x (`object` strings) and pandas 3.x (`str` Arrow dtype).
- **Windows symlink warning:** `huggingface_hub` logs a non-fatal symlink warning on Windows without Developer Mode.
- **Jupyter ZMQ / Tornado warnings:** `jupyter nbconvert` logged standard Windows `ProactorEventLoop` / unencrypted local TCP kernel warnings; execution completed cleanly with exit code `0`.

---

## K. Limitations, Risks & Unresolved Issues

1. **Sampling for Token-Level `Summary` vs `Text` Overlap:** While missingness, length, and exact-match statistics ran on all `568,454` rows, token-level Jaccard, substring containment, and novel-word ratios were calculated on a reproducible `50,000`-row sample (`random_seed = 42`) to keep execution fast.
2. **Unresolved Raw Data Anomalies (Intentionally Untouched):**
   - `2` rows (`Id = 44737`, `64422`) violate `HelpfulnessNumerator <= HelpfulnessDenominator`.
   - `174,875` duplicate `Text` rows (`30.76%`) and `95` conflicting-score texts remain untouched per Phase 01–02 read-only policy and must be resolved in Phase 03.
   - `27` missing `Summary` and `26` missing `ProfileName` values remain untouched for Phase 04 handling.
3. **Decisions Deferred to Other Team Members:** Final Binary vs 3-Class label mapping and splitting strategy belong to **Ahmed (Phase 03)**; final cleaning rules and `Text` vs `Summary + Text` choice belong to **Yasmin (Phase 04)** and downstream modelers.
4. **Line-Ending Warnings on Windows:** `git diff` prints `LF will be replaced by CRLF` warnings for text files modified on Windows; standard Git line-ending normalization applies at commit time.
5. **`pytest` Not Installed Locally:** All 13 tests use `unittest.TestCase` so they run via `python -m unittest` locally and via `pytest` in any CI/teammate environment where `pytest` is installed.

---

## L. Final Acceptance Checklist

### Phase 01 — Data Access & Understanding

- [X] **COMPLETED** — Dataset source verified (`nadammdouh/amazon-reviews-dataset` / `Amazon Customer Reviews.csv`).
- [X] **COMPLETED** — Immutable HF dataset revision resolved and pinned (`21a29ac81a1accede2625f4fd773a51e5df9d2d1`).
- [X] **COMPLETED** — SHA-256 calculated and verified (`414428bdb3418c3d7d0acbf8aa9bccd808616938fa3e36e1fda218cc2d47af8a`).
- [X] **COMPLETED** — Existing centralized Data Loader reused and enhanced backward-compatibly (`src/data/loader.py`).
- [X] **COMPLETED** — `notebooks/01_data_understanding.ipynb` completed and executed (`15/15` cells, `0` errors).
- [X] **COMPLETED** — Dataset shape (`568,454 × 10`), schema, and memory usage inspected.
- [X] **COMPLETED** — Missing values analyzed and distinguished from empty/whitespace strings.
- [X] **COMPLETED** — Duplicates analyzed across 7 granularities without silent deletion.
- [X] **COMPLETED** — `Score` validated completely without deciding final sentiment labels.
- [X] **COMPLETED** — Additional integrity checks (`Id`, `ProductId`, `UserId`, `Time`, `Helpfulness`, negative values) completed.
- [X] **COMPLETED** — Reusable `src/data/validation.py` implemented (read-only, Errors/Warnings/Stats separation).
- [X] **COMPLETED** — Validation module integrated into `01_data_understanding.ipynb`.
- [X] **COMPLETED** — Unit tests implemented in `tests/test_data.py` and passed (`13/13` on Python 3.14 & 3.10).
- [X] **COMPLETED** — Configuration and documentation updated (`configs/data_config.yaml`, `docs/dataset_documentation.md`, `README.md`).

### Phase 02 — Exploratory Data Analysis (EDA)

- [X] **COMPLETED** — `notebooks/02_eda.ipynb` completed and executed (`17/17` cells, `0` errors).
- [X] **COMPLETED** — Rating distributions calculated and visualized (`02_rating_distribution.png`).
- [X] **COMPLETED** — Exploratory Binary & 3-Class scenarios analyzed without modifying `Score` or selecting final labels.
- [X] **COMPLETED** — Review lengths (characters & words), percentiles, sequence budgets, and outliers analyzed and visualized.
- [X] **COMPLETED** — Empty and very short reviews quantified with safe, PII-free examples.
- [X] **COMPLETED** — Text quality investigated across 11 vectorized regex patterns on full dataset.
- [X] **COMPLETED** — `Summary` vs `Text` compared quantitatively with exploratory input-feature recommendations.
- [X] **COMPLETED** — Additional EDA completed (temporal volume/drift, length vs score, validated helpfulness, Spearman correlations).
- [X] **COMPLETED** — All 12 figures saved in `reports/figures/` and JSON summaries saved in `reports/metrics/`.
- [X] **COMPLETED** — Structured EDA findings & Phase 03–08 recommendations written.
- [X] **COMPLETED** — Mandatory final technical completion report written to `reports/phase_01_02_completion_report.md`.

### Final Quality & Git Governance

- [X] **COMPLETED** — No duplicate loaders/modules; no raw dataset CSVs or secrets committed.
- [X] **COMPLETED** — No destructive Git operations; `main` and `develop` untouched; all work isolated on `feature/data-eda`.

---

## M. Final Git Status & Handover

- **Current branch:** `feature/data-eda`
- **Current HEAD commit:** `3067ecf` (`Integrate Hugging Face dataset loader`)
- **Working tree clean?:** No — contains all Phase 01 & Phase 02 changes ready for review and commit (`9` modified tracked files + `reports/` untracked directory with `15` files).
- **Commits created:** `0` (left uncommitted per handover review workflow unless explicitly requested to commit).
- **Pushed to remote?:** No.
- **Merged into `develop` or `main`?:** No.
- **Git conflicts:** None.

### Suggested Commit Message

```text
feat(data-eda): complete Phase 01 data understanding/validation and Phase 02 EDA

- Pin immutable Hugging Face revision (21a29ac8...) and verified SHA-256 in configs/data_config.yaml and src/data/loader.py
- Implement reusable read-only validation suite in src/data/validation.py with 13 synthetic unit tests in tests/test_data.py
- Complete and execute notebooks/01_data_understanding.ipynb and notebooks/02_eda.ipynb end-to-end
- Save 12 visual figures, 2 JSON metric summaries, and phase_01_02_completion_report.md under reports/
- Update docs/dataset_documentation.md, README.md, and requirements.txt
```

### Team Leader (Khaled) PR Review Checklist

1. **Reproducibility & Config:** Inspect `configs/data_config.yaml` and `src/data/loader.py` to confirm pinned commit SHA, SHA-256 verification, and backward compatibility with existing `load_dataset()` callers.
2. **Validation Design & Tests:** Review `src/data/validation.py` (Errors vs Warnings vs Stats separation, non-mutation) and run `python -m unittest discover -s tests -p "test_data.py" -v` (or `pytest tests/test_data.py`).
3. **Phase 01 & 02 Notebooks:** Inspect rendered outputs in `notebooks/01_data_understanding.ipynb` and `notebooks/02_eda.ipynb` and verify scope boundaries (no label transformation, no silent row drops, no model training).
4. **Key Risk Sign-off for Phase 03:** Confirm with **Ahmed** that the `30.76%` duplicate `Text` leakage finding and `95` conflicting-score texts are explicitly addressed in the Phase 03 splitting plan before merging into `develop`.
5. **Artifacts & Hygiene:** Confirm `git status` contains zero raw `.csv` datasets, zero credentials/tokens, and only clean deliverables on `feature/data-eda`.
