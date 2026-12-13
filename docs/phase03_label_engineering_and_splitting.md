# Phase 03 Documentation — Label Engineering & Leakage-Safe Data Splitting

- **Project:** Amazon Reviews Sentiment Analysis
- **Phase:** Phase 03 — Label Engineering & Data Splitting
- **Configuration Source:** [`configs/data_config.yaml`](../configs/data_config.yaml)
- **Source Modules:**
  - [`src/data/labeling.py`](../src/data/labeling.py)
  - [`src/data/splitting.py`](../src/data/splitting.py)
  - [`src/data/phase03_pipeline.py`](../src/data/phase03_pipeline.py)
- **CLI Entrypoint:** [`scripts/run_phase03.py`](../scripts/run_phase03.py)
- **Notebook:** [`notebooks/03_label_analysis.ipynb`](../notebooks/03_label_analysis.ipynb)
- **Automated Tests:** [`tests/test_phase03.py`](../tests/test_phase03.py)

---

## 1. Labeling Strategy & Justification

### Three-Class Sentiment Formulation
Phase 03 maps the raw ordinal `Score` (`1` to `5`) to a three-class sentiment target defined centrally in [`configs/data_config.yaml`](../configs/data_config.yaml):

| Original `Score` | Target `sentiment` | Encoded `label` | Observed Count | Share (%) |
|---:|---|---:|---:|---:|
| `1`, `2` | `Negative` | `0` | `82,037` | `14.4316%` |
| `3` | `Neutral` | `1` | `42,640` | `7.5010%` |
| `4`, `5` | `Positive` | `2` | `443,777` | `78.0674%` |
| **Total** | — | — | **`568,454`** | **`100.0000%`** |

### Why Three-Class Rather Than Binary?
1. **Preserves Full Dataset Coverage:** Dropping `Score = 3` would discard `42,640` legitimate reviews (`7.5010%` of the dataset), which Phase 02 EDA also identified as the longest reviews on average (`Mean = 95.65` words).
2. **Avoids Arbitrary Boundary Distortion:** Assigning 3-star reviews to `Negative` or `Positive` introduces systematic label noise, whereas modeling `Neutral` explicitly preserves semantic fidelity for mixed-sentiment reviews.
3. **Traceability:** The original `Score` column (`int64`, `1–5`) is strictly preserved in all Phase 03 outputs so downstream error analysis can inspect per-rating behavior (e.g., `Score = 2` vs `Score = 1`, or `Score = 4` vs `Score = 5`).

---

## 2. Target-Column Naming & Encoding

To prevent inconsistent target definitions across Phases 04–08, Phase 03 standardizes on:
- **`Score` (`int64`):** Original unmodified Amazon star rating (`1–5`).
- **`sentiment` (`object`/`str`):** Canonical human-readable class label (`"Negative"`, `"Neutral"`, `"Positive"`).
- **`label` (`int64`):** Canonical deterministic integer encoding (`Negative -> 0`, `Neutral -> 1`, `Positive -> 2`) ready for scikit-learn, PyTorch, and Hugging Face Transformers.
- **`text_group_id` (`int64`):** Deterministic duplicate-group identifier generated solely for leakage-safe splitting and auditing (not a modeling feature).

---

## 3. Invalid, Missing Rating & Empty Text Policy

All data-quality edge cases are governed by explicit, configurable policies in `configs/data_config.yaml`:
- **`invalid_score_policy` (`"raise"` default, `"exclude"` optional) & `allow_string_scores` (`false` default):**
  - Rejects boolean dtypes (`TypeError`), boolean entries, non-finite floats, non-integer values, and integers outside `sentiment_mapping` keys.
  - Stringified numeric ratings (e.g., `"5"`, `" 4 "`, `"3.0"`) are **explicitly rejected by default** (`allow_string_scores: false`). Setting `allow_string_scores: true` accepts only well-formed stripped integer strings (`^[+-]?\d+(?:\.0+)?$`) while still rejecting malformed strings (`"five"`, `"2.5"`, `"nan"`, `"1e2"`, `"5 stars"`).
  - Under `"raise"`, any invalid or missing rating raises a descriptive `ValueError`.
  - Under `"exclude"`, invalid/missing rows are explicitly excluded and recorded in `ExclusionRecord` entries (`reason`, `policy_setting`, `policy_value`, `affected_rows`, `configurable=True`, `original_record_preserved=True`) without mutating the input DataFrame.
- **`empty_text_policy` (`"raise"` default, `"exclude"` or `"keep"` optional):**
  - Detects `NaN`/`None`, non-string values, and empty/whitespace-only strings in `Text`.
  - Under `"keep"`, empty/missing texts are fingerprinted by their exact non-ID metadata/content columns during splitting: unrelated empty-text rows remain distinct singleton groups, while identical non-ID metadata records with empty text are grouped atomically in the same split so exact-record overlap validation remains fully active without crashing.
- **Index safety:** All labeling, grouping, splitting, and validation operations execute positionally so DataFrames with non-unique index labels never trigger index-alignment bugs or false row-overlap errors.

**Actual Dataset Result:** `0` missing ratings, `0` invalid ratings, `0` missing/blank `Text` values, and `0` excluded rows across all `568,454` records.

---

## 4. Data Splitting Methodology & Leakage Prevention

### 4.1 Why Group-Aware Splitting Is Mandatory
Phases 01–02 discovered `174,875` duplicate raw `Text` rows (`30.7633%`), primarily from cross-product mirroring where identical reviews appear across multiple `ProductId`s. Under a standard random `train_test_split`, roughly 30%+ of validation/test reviews would overlap verbatim with training texts, causing severe **Data Leakage** and inflated evaluation scores.

### 4.2 Deterministic Text Normalization for Grouping
Before splitting, `src/data/splitting.py` computes a temporary grouping key for each review without modifying `df["Text"]`:
1. Unicode normalization (`NFKC`).
2. Lowercasing.
3. Leading/trailing whitespace trimming (`strip`).
4. Collapsing repeated whitespace (`\s+` to single space).
5. **Punctuation preservation** (no stemming, lemmatization, or punctuation stripping before splitting).
6. **Empty/missing text fingerprinting:** Unusable/empty texts (`None`/`NaN`, blank, whitespace-only, non-string) are fingerprinted by their exact non-ID content columns (`__EMPTY_TEXT_RECORD_{hash}__`) so unrelated empty reviews remain distinct singleton groups while exact duplicate non-ID metadata records stay in the same split.

On the `568,454` reviews, this produces:
- **`393,173` unique normalized text groups** (merging `406` additional case/whitespace/Unicode variants beyond the `393,579` raw unique texts).
- **`58,225` multi-row duplicate groups** covering `233,506` rows (`41.0774%`; largest group size `199` rows).
- **`46` conflicting-sentiment groups** (`167` rows) and **`117` conflicting-score groups** (`418` rows), kept completely intact in their assigned split without relabeling or removal and surfaced transparently as a `PASSED_WITH_WARNINGS` validation warning.

### 4.3 Splitting Algorithm Selection & Justification
- **Target Ratios & Seed:** `70%` Train / `15%` Validation / `15%` Test with `random_seed = 42`.
- **Evaluated Benchmark vs. Selected Method:**
  - `sklearn.model_selection.StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` (14/3/3 fold allocation) was benchmarked on the full dataset and required **`~361s`** due to Python-level per-group/per-fold loops over `393,173` groups, and fails on small test datasets or rare classes with `< 20` groups.
  - The default **`stratified_group_proportional`** strategy applies the same group-atomic stratified greedy objective (minimizing normalized squared class-count deviation across `(split, class)` cells after deterministic seed-shuffled, variance/size-ordered group sorting) directly for arbitrary `(train, val, test)` ratios. It runs in **`~1.3s`** for the split step (`~43s` total end-to-end including CSV load, Phase 01 validation, and Parquet I/O), supports small datasets/rare classes cleanly, and achieved **`70.0000%` / `15.0000%` / `15.0000%`** with a maximum class drift of **`0.0006` percentage points**.
- Both `stratified_group_proportional` and `stratified_group_kfold` are supported via `configs/data_config.yaml`, and neither ever falls back to ungrouped random splitting.

### 4.4 Automated Post-Split Leakage Verification
- **`require_all_classes_in_splits` (`true` default):** Enforces that every class actually present in the source dataset appears in `train`, `val`, and `test` (without requiring classes absent from the source data, and supporting single-class datasets). Infeasible distributions (e.g., `< 3` distinct groups for a class under proportional splitting, or `< n_splits_kfold` groups per class under `StratifiedGroupKFold`) raise explicit contextualized errors without ever falling back to unsafe random splitting. Setting `require_all_classes_in_splits: false` allows missing-class splits with explicit validation warnings.
- Every execution of `split_dataset()` runs `validate_splits()` and verifies:
- Exact row accounting (`397,918 + 85,268 + 85,268 = 568,454`).
- `0` row index overlaps and `0` primary `Id` overlaps across splits.
- `0` `text_group_id` overlaps across splits.
- `0` independent normalized-text overlaps across splits.
- `0` exact non-ID record overlaps across splits.
- Splitting strictly precedes all learned text preprocessing, tokenization, TF-IDF vectorization, scaling, or resampling.

---

## 5. Actual Split Results

| Split | Rows | Share (%) | Target (%) | Deviation (pp) | Unique Groups | Negative (%) | Neutral (%) | Positive (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full** | `568,454` | `100.0000%` | — | — | `393,173` | `14.4316%` | `7.5010%` | `78.0674%` |
| **Train** | `397,918` | `70.0000%` | `70.0000%` | `0.0000` | `275,221` | `14.4316%` | `7.5010%` | `78.0673%` |
| **Validation** | `85,268` | `15.0000%` | `15.0000%` | `0.0000` | `58,976` | `14.4321%` | `7.5011%` | `78.0668%` |
| **Test** | `85,268` | `15.0000%` | `15.0000%` | `0.0000` | `58,976` | `14.4310%` | `7.5011%` | `78.0680%` |

---

## 6. Known Limitations

1. **Class Imbalance (`10.41:1` Positive vs. Neutral):** Downstream phases must evaluate with **Macro-F1**, per-class F1, and PR-AUC rather than Accuracy alone, and apply class weighting or resampling **only on the training split**.
2. **Conflicting-Label Duplicate Groups (`46` groups / `167` rows):** Identical normalized texts with conflicting star ratings are preserved intact within a single split rather than relabeled or dropped; this reflects inherent star-rating label noise.
3. **Near-Duplicate Paraphrases:** Grouping merges exact normalized text matches (Unicode NFKC, case, whitespace), not fuzzy/edit-distance paraphrases or HTML-only formatting differences.
4. **Non-Temporal Split:** Splits are stratified across time rather than chronological; temporal robustness can be evaluated optionally as a secondary slice analysis in Phase 09.

---

## 7. Reproducibility & Handover Instructions

### Reproduce Phase 03 from CLI
```bash
python scripts/run_phase03.py
```

### Run Unit & Integration Tests
```bash
# Install development dependencies (includes pytest)
pip install -r requirements-dev.txt

pytest -v
# Or without pytest:
python -m unittest discover -s tests -v
```

### Consume Phase 03 Splits in Phase 04+
```python
from src.data.phase03_pipeline import load_phase03_splits

train_df, val_df, test_df = load_phase03_splits()
```
- **Model Input Candidates (Phase 04):** `Text` (and optionally `Summary`, noting `27` missing `Summary` values).
- **Target Columns:** `label` (`int64`: `0, 1, 2`) and `sentiment` (`"Negative"`, `"Neutral"`, `"Positive"`).
- **Audit-Only Columns (Do NOT feed as features):** `Id`, `Score`, `text_group_id`, `HelpfulnessNumerator`, `HelpfulnessDenominator` (post-publication metadata).
