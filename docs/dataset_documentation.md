# Dataset Documentation — Amazon Customer Reviews

**Project:** Amazon Reviews Sentiment Analysis
**Phases Covered:** Phase 01 (Data Access & Understanding) & Phase 02 (Exploratory Data Analysis)
**Owner:** Nada (Data Access, Data Understanding & EDA)
**Configuration Source:** [`configs/data_config.yaml`](../configs/data_config.yaml)
**Centralized Loader:** [`src/data/loader.py`](../src/data/loader.py)
**Validation Module:** [`src/data/validation.py`](../src/data/validation.py)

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

### Reproducible Access

```python
from src.data.loader import load_dataset
from src.data.validation import validate_dataset

df = load_dataset(verify_checksum=True)
validation = validate_dataset(df)
print(validation.summary())
```

The loader pins the immutable 40-character commit SHA in `configs/data_config.yaml` and checks the local HF cache first (`local_files_only=True`) before falling back to network download, ensuring reproducible and fast offline re-runs once cached.

---

## 2. Verified Dimensions & Schema

- **Rows:** `568,454`
- **Columns:** `10`
- **Memory Footprint:**
  - `pandas 2.x` (`object` strings): `43.37 MB` shallow (`deep=False`)
  - `pandas 3.x` (Arrow-backed `str` dtype) / `deep=True`: `~313.06 MB`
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

### 3.1 Missing vs Blank Values

- **Total missing cells:** `53` across the entire dataset (`27` in `Summary` = `0.0047%`, `26` in `ProfileName` = `0.0046%`).
- **Critical columns (`Id`, `ProductId`, `UserId`, `Score`, `Time`, `Text`, `Helpfulness*`):** `0` missing values.
- **Empty strings (`""`) and whitespace-only strings:** `0` across all text columns (`ProductId`, `UserId`, `ProfileName`, `Summary`, `Text`).
- **Zero-alphanumeric-word reviews in `Text`:** `0`.

### 3.2 Duplicate Analysis

| Duplicate Granularity                         | Extra Duplicate Rows | % of Dataset | Notes                                                                  |
| --------------------------------------------- | -------------------: | -----------: | ---------------------------------------------------------------------- |
| Exact duplicate rows (all 10 columns)         |                `0` |  `0.0000%` | `Id` is strictly unique (`1..568,454`)                             |
| Duplicate `Id`                              |                `0` |  `0.0000%` | Primary key integrity verified                                         |
| Duplicate across all columns except `Id`    |              `281` |  `0.0494%` | Identical review rows assigned different `Id`s                       |
| Duplicate `(UserId, ProductId, Time, Text)` |            `1,205` |  `0.2120%` | Repeated submissions on same product & time                            |
| Duplicate `(UserId, Time, Text)`            |          `174,562` | `30.7082%` | Amazon cross-variant review mirroring (99.82% of text duplicates)      |
| Duplicate `(UserId, Text)`                  |          `174,848` | `30.7585%` | Same reviewer posting identical text                                   |
| Duplicate `Text` (any user/product)         |          `174,875` | `30.7633%` | `232,915` total rows involved (`40.97%`); `393,579` unique texts |
| Unique `Text` with conflicting `Score`    |  `95` unique texts |           — | Identical review text associated with multiple star ratings            |

### 3.3 Score Validation

- **Dtype:** `int64`
- **Missing / Non-numeric / Non-integer / Out-of-range (`<1` or `>5`):** `0`
- **Valid unique values:** `[1, 2, 3, 4, 5]`

### 3.4 Helpfulness & Integrity Checks

- **Genuine validation failure (2 rows, `0.0004%`):** `Id = 44737` (`ProductId = B001EQ55RW`) and `Id = 64422` (`ProductId = B000MIDROQ`) have `HelpfulnessNumerator > HelpfulnessDenominator`.
- **Negative values across all numeric columns:** `0`.
- **Zero denominator (`HelpfulnessDenominator == 0`):** `270,052` rows (`47.5064%`). This is a **normal observation** (reviews with zero helpfulness votes), not a data error.
- **Invalid/non-positive timestamps:** `0`.

---

## 4. Exploratory Data Analysis Conclusions (Phase 02)

Full numerical metrics are stored in [`reports/metrics/phase02_eda_summary.json`](../reports/metrics/phase02_eda_summary.json), and publication-ready charts are saved in `reports/figures/`.

### 4.1 Rating Distribution & Exploratory Class Scenarios

| Score |   Count | Share (%) |
| ----- | ------: | --------: |
| `1` |  52,268 |     9.19% |
| `2` |  29,769 |     5.24% |
| `3` |  42,640 |     7.50% |
| `4` |  80,655 |    14.19% |
| `5` | 363,122 |    63.88% |

- **Overall Score Summary:** Mean = `4.1832`, Median = `5.0`, Std = `1.3104`, Skewness = `-1.461`, Max/Min (`5:2`) ratio = `12.20x`.
- **Exploratory Binary Scenario (1–2 Negative, 4–5 Positive, 3 Excluded):** `443,777` Positive (`84.40%` of retained) vs `82,037` Negative (`15.60%` of retained); `42,640` (`7.50%`) excluded; imbalance ratio = `5.41:1`.
- **Exploratory 3-Class Scenario (1–2 Negative, 3 Neutral, 4–5 Positive):** `78.07%` Positive, `14.43%` Negative, `7.50%` Neutral; Positive-to-Neutral ratio = `10.41:1`.
- *Note:* Final sentiment label mapping is deferred to **Phase 03 — Label Engineering (Ahmed)**.

### 4.2 Review Length & Sequence Budgets (`Text`, Full Dataset)

- **Character Count:** Mean = `436.22`, Std = `445.34`, Min = `12`, Median = `302`, P95 = `1,202`, P99 = `2,166`, Max = `21,409`; IQR outliers (`> 1,049`) = `38,864` (`6.84%`).
- **Word Count:** Mean = `80.26`, Std = `79.46`, Min = `3`, Median = `56`, P75 = `98`, P90 = `161`, P95 = `218`, P99 = `388`, Max = `3,432`; IQR outliers (`> 195.5`) = `37,184` (`6.54%`).
- **Very Short Reviews:** `<= 1` word: `0`; `<= 3` words: `2` (`0.0004%`); `<= 5` words: `4` (`0.0007%`); `<= 10` words: `149` (`0.0262%`).
- **Sequence Budget Exceedance:** `> 128` words: `15.78%` (`89,702`); `> 256` words: `3.31%` (`18,788`); `> 384` words: `1.03%` (`5,857`); `> 512` words: `0.40%` (`2,261`).

### 4.3 Text Quality Patterns (`Text`, Full Dataset)

| Pattern                                            | Matching Reviews | Share (%) |
| -------------------------------------------------- | ---------------: | --------: |
| Excessive Whitespace (2+ spaces / tabs / newlines) |          276,677 |    48.67% |
| Numeric Digits                                     |          198,704 |    34.96% |
| HTML Tags (`<br />`, `<a>`, etc.)              |          147,324 |    25.92% |
| Repeated Punctuation (`!!`, `??`, `...`)     |           98,650 |    17.35% |
| ALL-CAPS Words (4+ letters)                        |           73,285 |    12.89% |
| Special Symbols (`@#$%*~^`)                      |           48,305 |     8.50% |
| Elongated Words (3+ repeated letters)              |           21,091 |     3.71% |
| URLs (`http/https/www`)                          |           11,785 |     2.07% |
| HTML Entities (`&amp;`, `&quot;`, etc.)        |            1,857 |     0.33% |
| Non-ASCII / Unicode Characters                     |            1,083 |     0.19% |
| Control / Replacement Chars                        |                4 |   0.0007% |

### 4.4 `Summary` vs `Text`

- `Summary` averages `4.11` words (`23.45` chars; Median `4` words; P95 `9` words; Max `42` words) with `27` missing values (`0.0047%`).
- Exact case-insensitive `Summary == Text` occurs in only `30` rows (`0.0053%`) across the full dataset.
- On a reproducible sample (`n = 50,000`, `seed = 42`), `Summary` is an exact substring of `Text` in only `6.70%` of reviews; **83.03%** of summaries contain at least one word absent from `Text` (mean novel-word ratio: **50.34%**, mean word Jaccard: `0.0444`). This supports running an ablation comparing `Text` only vs `Summary + Text` in Phases 04–08.

### 4.5 Temporal, Length-vs-Score, and Helpfulness Patterns

- **Temporal Concentration:** Review volume grows steeply after 2007, peaking in 2011–2012, with a gradual decline in mean rating from ~4.4 (2005–2007) toward ~4.12 (2012) (Spearman `Time` vs `Score` = `-0.12`).
- **Length vs Rating:** Neutral (`Score = 3`, mean `95.65` words, median `70`) and low-star (`Score = 1–2`, mean `87.3–90.0` words) reviews are noticeably longer than 5-star reviews (mean `74.17` words, median `52`).
- **Helpfulness vs Rating:** Among validated reviews with `Denominator >= 5`, mean helpfulness ratio increases monotonically from `53.2%` (`Score = 1`) to `89.7%` (`Score = 5`) (Spearman `Score` vs `HelpRatio` = `+0.39` across `298,400` validated voted reviews).

---

## 5. Known Limitations & Downstream Hand-off

1. **High Cross-Variant Text Duplication (`30.76%`):** Splitting randomly without deduplicating or grouping on `Text` / `(UserId, Time, Text)` will leak reviews across train/validation/test splits (**critical for Ahmed — Phase 03**).
2. **Severe Class Imbalance:** Positive reviews (`4–5`) dominate (`78.07%` overall / `84.40%` binary). Downstream modeling must avoid relying solely on accuracy and should use class weighting and **Macro-F1 / per-class metrics**.
3. **Star Ratings Are Proxy Sentiment Labels:** `Score` reflects customer ratings, not human-annotated sentiment polarity; mixed reviews (especially `Score = 3`) and the `95` conflicting-score texts introduce label noise.
4. **HTML Markup Noise (`25.92%`):** `<br />` tags and HTML entities must be cleaned carefully without merging adjacent words (**Yasmin — Phase 04**).
5. **Two Invalid Helpfulness Records:** Rows `Id = 44737` and `Id = 64422` violate `HelpfulnessNumerator <= HelpfulnessDenominator`; they remain untouched in the raw dataset and should be filtered or ignored if helpfulness features are ever used.
6. **Historical Domain Scope:** Reviews span **1999–2012** (primarily Amazon Fine Food Reviews), so language patterns and product terminology reflect that era and domain.
