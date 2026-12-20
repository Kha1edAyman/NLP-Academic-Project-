# Dataset Documentation — Amazon Customer Reviews

- **Project:** Amazon Reviews Sentiment Analysis
- **Phases Covered:** Phase 01 (Data Access & Understanding) & Phase 02 (Exploratory Data Analysis)
- **Owner:** Nada (Data Access, Data Understanding & EDA)
- **Configuration Source:** [`configs/data_config.yaml`](../configs/data_config.yaml)
- **Centralized Loader:** [`src/data/loader.py`](../src/data/loader.py)
- **Validation Module:** [`src/data/validation.py`](../src/data/validation.py)

---

## 1. Dataset Source & Versioning

| Property                               | Verified Value                                                                           |
| -------------------------------------- | ---------------------------------------------------------------------------------------- |
| **Platform**                     | Hugging Face Hub (Public Dataset — no token required)                                   |
| **Repository ID**                | `nadammdouh/amazon-reviews-dataset`                                                    |
| **Repository Type**              | `dataset`                                                                              |
| **Source File**                  | `Amazon Customer Reviews.csv`                                                          |
| **Pinned Revision (Commit SHA)** | `21a29ac81a1accede2625f4fd773a51e5df9d2d1`                                             |
| **File Size**                    | `301,472,546` bytes (~287.51 MB)                                                       |
| **Git LFS Blob ID**              | `4ee429b0d4b1679769a83e089a2e34ba2678a451`                                             |
| **Verified SHA-256 Checksum**    | `414428bdb3418c3d7d0acbf8aa9bccd808616938fa3e36e1fda218cc2d47af8a`                     |
| **HF Created At (UTC)**          | `2026-12-11T19:07:25+00:00`                                                            |
| **HF Last Modified (UTC)**       | `2026-12-11T19:11:01+00:00`                                                            |
| **Local Storage Policy**         | Cached via Hugging Face Hub cache (`~/.cache/huggingface/hub`); never committed to Git |

### Reproducible Access & Validation Policy

```python
from src.data.loader import load_dataset
from src.data.validation import validate_dataset

df = load_dataset(verify_checksum=True)
validation = validate_dataset(df)  # default: strict_helpfulness=False
print(validation.summary())
```

- **Two-tier validation policy (`src/data/validation.py`):**
  - **Structural / Core-Field Errors (`errors` → `is_valid = False`, `status = "FAILED"`):** Missing required columns, empty/non-DataFrame input, duplicate column names, missing/duplicate `Id`, missing critical fields (`Id`, `ProductId`, `UserId`, `Score`, `Text`), invalid/non-integer/out-of-range `Score`, missing/non-numeric/negative `Helpfulness*`, missing/non-numeric `Time`, or negative values in non-negative numeric columns.
  - **Data-Quality Warnings (`warnings` → `is_valid = True`, `status = "PASSED_WITH_WARNINGS"`):** Missing optional metadata (`Summary`, `ProfileName`), blank/non-string text, duplicate reviews, conflicting-score texts, and isolated `HelpfulnessNumerator > HelpfulnessDenominator` rows under the default policy (`strict_helpfulness=False`). Callers whose pipelines depend on helpfulness features can pass `strict_helpfulness=True` to escalate `HelpfulnessNumerator > HelpfulnessDenominator` to a hard error.
  - **Informational Statistics (`stats`):** Normal observations such as `HelpfulnessDenominator == 0` (unvoted reviews).

---

## 2. Verified Dimensions & Schema

- **Rows:** `568,454`
- **Columns:** `10`
- **Memory Footprint:**
  - `pandas 2.3.3` (`object` strings): `43.37 MB` shallow (`deep=False`), `445.77 MB` deep (`deep=True`)
  - `pandas 3.0.3` (Arrow-backed `str` dtype): `313.06 MB` (`deep=False` and `deep=True`)
- **Time Span:** `1999-10-08` to `2012-10-26` (UTC)
- **Unique Entities:** `74,258` unique `ProductId` values; `256,059` unique `UserId` values; `218,399` unique `ProfileName` values; `393,579` unique `Text` values.

| Column                     | Type (`pandas 2.x` / `3.x`) | Role                      | Non-Null Count | Missing Count (%) | Description                                                |
| -------------------------- | ------------------------------- | ------------------------- | -------------- | ----------------- | ---------------------------------------------------------- |
| `Id`                     | `int64`                       | Primary Row Identifier    | 568,454        | 0 (0.0000%)       | Unique sequential ID (`1` to `568,454`)                |
| `ProductId`              | `object` / `str`            | Product Identifier        | 568,454        | 0 (0.0000%)       | Amazon product ASIN                                        |
| `UserId`                 | `object` / `str`            | Reviewer Identifier       | 568,454        | 0 (0.0000%)       | Unique reviewer identifier                                 |
| `ProfileName`            | `object` / `str`            | Metadata (Display Name)   | 568,428        | 26 (0.0046%)      | Reviewer display name (non-modeling metadata)              |
| `HelpfulnessNumerator`   | `int64`                       | Numerical Count           | 568,454        | 0 (0.0000%)       | Number of users who marked review helpful                  |
| `HelpfulnessDenominator` | `int64`                       | Numerical Count           | 568,454        | 0 (0.0000%)       | Total users who voted on review helpfulness                |
| `Score`                  | `int64`                       | Ordinal Rating (`1–5`) | 568,454        | 0 (0.0000%)       | Customer star rating (candidate label source for Phase 03) |
| `Time`                   | `int64`                       | UNIX Timestamp (s)        | 568,454        | 0 (0.0000%)       | Review publication timestamp                               |
| `Summary`                | `object` / `str`            | Short Text                | 568,427        | 27 (0.0047%)      | Short review headline/title                                |
| `Text`                   | `object` / `str`            | Primary Text Content      | 568,454        | 0 (0.0000%)       | Full customer review body                                  |

---

## 3. Data Quality & Validation Findings (Phase 01)

Full automated validation output is stored in [`reports/metrics/phase01_validation_summary.json`](../reports/metrics/phase01_validation_summary.json).

### 3.1 Validation Verdict

- Default policy (`strict_helpfulness=False`): **`PASSED_WITH_WARNINGS`** (`is_valid = True`, `0` structural errors, `7` data-quality warnings).
- Strict policy (`strict_helpfulness=True`): **`FAILED`** (`is_valid = False`, `1` error for the `2` helpfulness rows).

### 3.2 Missing vs. Blank Values

- **Total missing cells:** `53` across the entire dataset (`27` in `Summary` = `0.0047%`, `26` in `ProfileName` = `0.0046%`).
- **Critical columns (`Id`, `ProductId`, `UserId`, `Score`, `Time`, `Text`, `Helpfulness*`):** `0` missing values.
- **Empty strings (`""`), whitespace-only strings, and zero-alphanumeric-word `Text` rows:** `0`.

### 3.3 Duplicate Analysis

| Duplicate Granularity                                                                  |  Extra Duplicate Rows |           % of Dataset | Notes                                                                                             |
| -------------------------------------------------------------------------------------- | --------------------: | ---------------------: | ------------------------------------------------------------------------------------------------- |
| Exact duplicate rows (all 10 columns)                                                  |                 `0` |            `0.0000%` | `Id` is strictly unique (`1..568,454`)                                                        |
| Duplicate `Id`                                                                       |                 `0` |            `0.0000%` | Primary key integrity verified                                                                    |
| Duplicate across all columns except `Id`                                             |               `281` |            `0.0494%` | Identical review rows assigned different `Id`s                                                  |
| Same-product duplicates `(UserId, ProductId, Time, Text)`                            |             `1,205` |            `0.2120%` | Repeated records on the exact same product & timestamp                                            |
| **Cross-product duplicates** (distinct `ProductId` per `UserId, Time, Text`) | **`173,357`** | **`30.4962%`** | Across `57,862` multi-product review groups (computed after deduplicating same-product repeats) |
| All `(UserId, Time, Text)` duplicates (same + cross product)                         |           `174,562` |           `30.7082%` | Exact sum: `173,357 + 1,205 = 174,562`                                                          |
| Duplicate `(UserId, Text)`                                                           |           `174,848` |           `30.7585%` | Same reviewer posting identical text                                                              |
| Duplicate `Text` (any user/product)                                                  |           `174,875` |           `30.7633%` | `232,915` total rows involved (`40.97%`); `393,579` unique texts                            |
| Unique `Text` with conflicting `Score`                                             |   `95` unique texts |                     — | Identical review text associated with multiple star ratings                                       |

### 3.4 Score Validation & Integrity Checks

- **`Score`:** `int64`, `0` missing, `0` non-numeric/boolean, `0` non-integer, `0` out-of-range (`[1, 5]`).
- **Helpfulness anomaly (`2` rows, `0.0004%`):** `Id = 44737` (`3/2`) and `Id = 64422` (`3/1`) violate `HelpfulnessNumerator <= HelpfulnessDenominator`; left untouched in the raw dataset and surfaced as a warning by default (or error under `strict_helpfulness=True`).
- **Zero denominator (`HelpfulnessDenominator == 0`):** `270,052` rows (`47.5064%`) — normal unvoted reviews, not an error.
- **Negative numeric values / invalid timestamps:** `0`.

---

## 4. Exploratory Data Analysis Conclusions (Phase 02)

Full numerical metrics are stored in [`reports/metrics/phase02_eda_summary.json`](../reports/metrics/phase02_eda_summary.json), and figures are saved in `reports/figures/`.

### 4.1 Rating Distribution & Exploratory Class Scenarios

| Score |   Count | Share (%) |
| ----- | ------: | --------: |
| `1` |  52,268 |     9.19% |
| `2` |  29,769 |     5.24% |
| `3` |  42,640 |     7.50% |
| `4` |  80,655 |    14.19% |
| `5` | 363,122 |    63.88% |

- **Overall `Score` summary:** Mean = `4.1832`, Median = `5.0`, Std = `1.3104`, Skewness = `-1.461`, Max/Min (`5:2`) = `12.20x`.
- **Exploratory Binary Scenario (1–2 Negative, 4–5 Positive, 3 Excluded):** `443,777` Positive (`84.40%` of retained) vs. `82,037` Negative (`15.60%` of retained); `42,640` (`7.50%`) excluded; imbalance `5.41:1`.
- **Exploratory 3-Class Scenario (1–2 Negative, 3 Neutral, 4–5 Positive):** `78.07%` Positive, `14.43%` Negative, `7.50%` Neutral (`10.41:1` Pos:Neu). On unique `Text` (`n = 393,579`): `77.94%` Pos / `14.50%` Neg / `7.56%` Neu.
- *Note:* Final sentiment label mapping is deferred to **Phase 03 — Label Engineering (Ahmed)**.

### 4.2 Review Length & Sequence Budgets (`Text`, Full Dataset)

- **Character Count:** Mean = `436.22`, Std = `445.34`, Min = `12`, Median = `302`, P95 = `1,202`, P99 = `2,166`, Max = `21,409`; IQR outliers (`> 1,049`) = `38,864` (`6.84%`).
- **Word Count:** Mean = `80.26`, Std = `79.46`, Min = `3`, Median = `56`, P75 = `98`, P90 = `161`, P95 = `218`, P99 = `388`, Max = `3,432`; IQR outliers (`> 195.5`) = `37,184` (`6.54%`).
- **Very Short Reviews:** `<= 1` word: `0`; `<= 3` words: `2` (`0.0004%`); `<= 5` words: `4` (`0.0007%`); `<= 10` words: `149` (`0.0262%`).
- **Sequence Budget Exceedance:** `> 128` words: `15.78%` (`89,702`); `> 256` words: `3.31%` (`18,788`); `> 384` words: `1.03%` (`5,857`); `> 512` words: `0.40%` (`2,261`).

### 4.3 Text Quality & Formatting Patterns (`Text`, Full Dataset)

| Pattern                                                      | Matching Reviews |       Share (%) | Notes                                                                                                                          |
| ------------------------------------------------------------ | ---------------: | --------------: | ------------------------------------------------------------------------------------------------------------------------------ |
| Repeated Spaces (`2+` consecutive spaces)                  |          276,677 |          48.67% | `95.20%` are double spaces after sentence punctuation                                                                        |
| Double Spaces After Sentence Punctuation (`[.!?]  +`)      |          263,393 |          46.34% | Standard typographic habit, not necessarily a defect                                                                           |
| Numeric Digits                                               |          198,704 |          34.96% | Quantities, prices, ratings                                                                                                    |
| HTML Tags (`<br />`, `<a>`, etc.)                        |          147,324 |          25.92% | Replace `<br />` with space before stripping tags                                                                            |
| Repeated Punctuation (`!!`, `??`, `...`)               |           98,650 |          17.35% | Expressive punctuation                                                                                                         |
| ALL-CAPS Words (`4+` letters)                              |           73,285 |          12.89% | Emphasis / acronyms                                                                                                            |
| Special Symbols (`@#$%*~^`)                                |           48,305 |           8.50% | Currency/symbol characters                                                                                                     |
| URLs (`http/https/www`)                                    |           11,785 |           2.07% | Often inside `<a href="...">` tags                                                                                           |
| Elongated Words (`3+` repeated letters; URL/HTML-excluded) |  **9,731** | **1.71%** | Measured on non-destructive analytical view; removes `11,360` URL/HTML false positives vs. raw regex (`21,091`, `3.71%`) |
| HTML Entities (`&amp;`, `&quot;`, etc.)                  |            1,857 |           0.33% | Decode via `html.unescape()`                                                                                                 |
| Non-ASCII / Unicode Characters                               |            1,083 |           0.19% | Accented/Unicode symbols                                                                                                       |
| Control / Replacement Chars                                  |                4 |         0.0007% | Malformed control characters                                                                                                   |
| Excessive Spaces (`3+` consecutive spaces)                 |                0 |           0.00% | None observed                                                                                                                  |
| Tabs or Newlines (`\t`, `\r`, `\n`)                    |                0 |           0.00% | None observed                                                                                                                  |
| Leading or Trailing Whitespace                               |                0 |           0.00% | None observed                                                                                                                  |

### 4.4 `Summary` vs. `Text`

- `Summary` averages `4.11` words (`23.45` chars; Median `4` words; P95 `9` words; Max `42` words) with `27` missing values (`0.0047%`).
- Exact case-insensitive `Summary == Text` occurs in `30` rows (`0.0053%`) across the full dataset.
- On a reproducible sample (`n = 50,000`, `seed = 42`), `Summary` is an exact substring of `Text` in `6.70%` of reviews; **`83.03%`** of summaries contain at least one token absent from `Text` (mean novel-word share: **`50.34%`**, mean word Jaccard: `0.0444`). Whether combining `Summary + Text` improves sentiment classification is an **untested hypothesis** requiring ablation experiments in Phases 04–08.

### 4.5 Temporal, Length-vs-Score, and Helpfulness Associations (Correlational, Non-Causal)

- **Temporal distribution:** `63.67%` of reviews occur in 2011–2012; mean rating shifts from `4.39` (2007) to `4.12` (2012) (`Spearman(Time, Score) = -0.12`).
- **Length by rating:** `Score = 3` reviews have the highest word count (`Mean = 95.65`, `Median = 70`), and `Scores 1–3` (`Mean = 87.3–95.7`) are longer than `Score = 5` (`Mean = 74.17`, `Median = 52`).
- **Helpfulness by rating:** Among validated reviews with `Denominator >= 5`, mean helpfulness ratio increases from `53.2%` (`Score = 1`) to `89.7%` (`Score = 5`) (`Spearman(Score, HelpRatio) = +0.39` across `n = 298,400` validated voted reviews). Correlation does not imply causation, and helpfulness votes are post-publication metadata unavailable at inference time.

---

## 5. Known Limitations & Downstream Hand-off

1. **Cross-Product & Text Duplication (`30.76%`):** `173,357` cross-product + `1,205` same-product duplicates require deduplication or `Text`-grouped splitting to prevent data leakage (**Ahmed — Phase 03**).
2. **Severe Class Imbalance:** Positive ratings (`4–5`) dominate (`78.07%` overall / `84.40%` binary), requiring Macro-F1 / per-class metrics and imbalance strategies (**Phases 03–08**).
3. **Star Ratings Are Proxy Labels:** `Score` reflects customer star ratings rather than manually annotated sentiment polarity; `95` unique texts also have conflicting `Score` values.
4. **HTML Markup (`25.92%`) & URLs (`2.07%`):** Require careful cleaning in Phase 04 without merging adjacent words (**Yasmin — Phase 04**).
5. **Two Invalid Helpfulness Records:** Rows `Id = 44737` and `Id = 64422` remain untouched in the raw dataset and are surfaced transparently via validation warnings (or strict-mode errors).
6. **Historical Domain Scope:** Reviews span **1999–2012**, with heavy concentration in 2011–2012.
