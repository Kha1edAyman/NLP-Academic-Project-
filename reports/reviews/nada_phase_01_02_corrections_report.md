# Phase 01 & 02 Code Review Corrections Report

- **Project:** Amazon Reviews Sentiment Analysis
- **Branch:** `feature/data-eda` (HEAD `efeca99`, uncommitted corrections ready for second independent review)
- **Scope:** Resolution and verification of all eight Medium findings (**M-01** through **M-08**) from the first independent technical review
- **Date:** 2026-12-12

---

## A. Executive Summary

All eight medium findings (**M-01** through **M-08**) raised during the independent code review of Nadia's Phase 01 (Data Access & Understanding) and Phase 02 (Exploratory Data Analysis) deliverables have been resolved, re-executed end-to-end, tested, and verified on `feature/data-eda`:

- **Corrected metrics & methodology:** Distinguished typographic double spaces after punctuation (`46.34%`) from genuine whitespace defects (`3+` spaces, tabs/newlines, leading/trailing whitespace: all `0.00%`) (**M-01**); isolated elongated-word detection from URL/HTML false positives (`21,091` raw → **`9,731` / `1.71%`** cleaned analytical view, removing `11,360` false positives) (**M-02**); accurately separated **`173,357` cross-product duplicate rows (`30.50%`)** from `1,205` same-product duplicates (`0.21%`) (`173,357 + 1,205 = 174,562`) (**M-04**).
- **Eliminated hardcoded results & unsupported claims:** Replaced hardcoded validation check summaries with dynamic generation via `build_validation_checks_table(validation_result)` and dynamic notebook titles/tables (**M-03**); separated verified observations from untested hypotheses and non-causal correlations across notebooks and documentation (**M-05**).
- **Principled validation policy & expanded test coverage:** Implemented an explicit three-state policy (`PASSED`, `PASSED_WITH_WARNINGS`, `FAILED`) with configurable `strict_helpfulness: bool = False` (default warning for the `2` raw helpfulness rows, strict opt-in error for helpfulness-dependent pipelines) (**M-06**); expanded `tests/test_data.py` to **16 deterministic unit tests** covering missing `Score`, duplicate column names, cross-product duplicate decomposition, warning vs. strict error policy, and dynamic checks-table behavior (**M-07**).
- **Freshly executed & consistent artifacts:** Re-executed both notebooks top-to-bottom (`15/15` and `17/17` code cells, `0` errors), regenerated affected figures (`01_duplicate_analysis.png`, `02_text_quality_patterns.png`) and JSON summaries (`phase01_validation_summary.json`, `phase02_eda_summary.json`), updated `docs/dataset_documentation.md` and `reports/phase_01_02_completion_report.md` (**M-08**), and verified `git diff --check` exits cleanly with code `0`.

---

## B. Finding-by-Finding Resolution

| Finding | Original Issue | Changes Made | Verification | Status |
|---|---|---|---|---|
| **M-01** | Double spaces (`276,677`, `48.67%`) were grouped and labeled as `"Excessive Whitespace"`, implying a text-quality defect. | Replaced the single metric in `02_eda.ipynb` Cell 18 with five distinct metrics: `Repeated Spaces (2+ consecutive spaces)`, `Double Spaces After Punctuation ([.!?]  +)`, `Excessive Spaces (3+ consecutive spaces)`, `Tabs or Newlines (\t, \r, \n)`, and `Leading or Trailing Whitespace`. Updated plot `02_text_quality_patterns.png`, `phase02_eda_summary.json`, `docs/dataset_documentation.md`, and completion report. | Verified full-dataset counts: `276,677` (`48.67%`) repeated spaces, `263,393` (`46.34%`, `95.20%` of repeated-space rows) double spaces after sentence punctuation, and `0` (`0.00%`) for `3+` spaces, tabs/newlines, and leading/trailing whitespace. Visually inspected regenerated `02_text_quality_patterns.png`. | **RESOLVED** |
| **M-02** | Elongated-word regex `([A-Za-z])\1{2,}` ran on raw text, matching `www.` in URLs and HTML markup (`21,091`, `3.71%`). | Updated `02_eda.ipynb` Cell 17–18 to evaluate elongated words on a temporary, non-destructive analytical view stripping HTML tags, URLs, HTML entities, and standalone `www` tokens before matching pure alphabetic words `\b[a-z]*([a-z])\1{2,}[a-z]*\b` (case-insensitive via compiled Python `re`, compatible with both `pandas 2.x` and `3.x`). Logged raw vs. cleaned comparison in notebook output and `phase02_eda_summary.json`. | Verified exact counts: `21,091` (`3.7102%`) naive raw match vs. **`9,731` (`1.7118%`)** URL/HTML-excluded analytical view (`11,360` false positives removed). Verified `df["Text"]` unmodified and regenerated `02_text_quality_patterns.png`. | **RESOLVED** |
| **M-03** | `01_data_understanding.ipynb` Cell 22 contained hardcoded counts and `"Pass"`/`"Warning"` classifications (`blanks=0`, `0 missing...`, `Summary: 27...`, `95 texts...`); minor hardcoded counts also existed in `02_eda.ipynb` plot titles and `compare_df`. | Implemented `build_validation_checks_table(result)` in `src/data/validation.py` so every count, percentage, and classification in `01_data_understanding.ipynb` Cell 22 and `phase01_validation_summary.json` is generated dynamically from `ValidationResult`. Replaced hardcoded percentages/row counts in `02_eda.ipynb` Cells 8, 12, 19, and 22 with dynamic expressions. | Added unit test `test_dynamic_checks_table_reflects_input_changes` proving modified inputs dynamically alter table metrics and classifications. Re-executed both notebooks and verified JSON matches notebook output identically. | **RESOLVED** |
| **M-04** | Cross-product duplicate count was reported as `174,562` (all `(UserId, Time, Text)` duplicates), conflating `1,205` same-product repeats with true cross-product duplicates. | Updated `analyze_duplicates()` in `src/data/validation.py` and `01_data_understanding.ipynb` Cells 12–15 & 24 to compute `cross_product_duplicate_rows` by deduplicating `(UserId, ProductId, Time, Text)` first and then counting extra `(UserId, Time, Text)` occurrences across distinct `ProductId`s, asserting `user_time_text_dup == same_prod_dup + cross_prod_dup`. Updated `01_duplicate_analysis.png`, JSON summaries, docs, and reports. | Independently verified exact identity on full dataset: **`173,357` (`30.4962%`)** cross-product duplicates across `57,862` multi-product groups + **`1,205` (`0.2120%`)** same-product duplicates = `174,562` (`30.7082%`). Also verified via synthetic unit test `test_duplicate_rows_cross_product_and_conflicting_scores`. | **RESOLVED** |
| **M-05** | Several EDA statements overstated conclusions without experiments (e.g., unquantified sarcasm/short-review reliance on `Summary`, framing `Summary + Text` gains or `Score = 3` mixed-polarity causes as established facts rather than hypotheses). | Audited and revised all markdown conclusions in `02_eda.ipynb`, `docs/dataset_documentation.md`, and `reports/phase_01_02_completion_report.md` to explicitly separate verified observations from hypotheses, avoid causal language from Spearman correlations, and frame `Summary + Text` and preprocessing tracks strictly as experimental candidates for Phases 04–08. | Audited every numerical claim across `02_eda.ipynb` and reports against regenerated `phase01_validation_summary.json` and `phase02_eda_summary.json`. | **RESOLVED** |
| **M-06** | `validate_dataset(df)` returned `is_valid=False` solely because 2 raw rows (`0.0004%`) have `HelpfulnessNumerator > HelpfulnessDenominator`, blocking structural pass on otherwise valid NLP inputs. | Designed a clear two-tier policy in `src/data/validation.py` and `configs/data_config.yaml` (`strict_helpfulness: false`): structural/core-field failures remain hard `errors` (`is_valid=False`, `status="FAILED"`), while `HelpfulnessNumerator > HelpfulnessDenominator` emits a transparent data-quality `warning` by default (`is_valid=True`, `has_warnings=True`, `status="PASSED_WITH_WARNINGS"`) and escalates to an `error` when `strict_helpfulness=True`. Original 2 rows remain untouched. | Verified on real dataset: default returns `status="PASSED_WITH_WARNINGS"`, `is_valid=True`, `errors=0`, `warnings=7` (including the 2 helpfulness rows); `strict_helpfulness=True` returns `status="FAILED"`, `is_valid=False`, `errors=1`. Verified in `test_helpfulness_policy_warning_vs_strict_error_and_hard_errors`. | **RESOLVED** |
| **M-07** | `tests/test_data.py` lacked explicit coverage for missing `Score` values, duplicate column names, cross-product vs. same-product duplicate decomposition, default vs. strict helpfulness policy, `Time`/negative-numeric edge cases, and dynamic checks-table updates. | Expanded `tests/test_data.py` from 13 to **16 deterministic synthetic unit tests** (without weakening any existing test), also uncovering and fixing a duplicate-column early-return bug in `validate_dataset()`. | Executed `python -m unittest discover -s tests -v` on both Python 3.14.6 (`16/16` passed in `0.451s`) and Python 3.10.11 (`16/16` passed in `0.298s`). | **RESOLVED** |
| **M-08** | `reports/phase_01_02_completion_report.md` had outdated Git info (`HEAD 3067ecf`, `0` commits) and pre-correction metrics/policy descriptions. | Updated `reports/phase_01_02_completion_report.md` with accurate Git HEAD (`efeca99`), updated validation policy, corrected M-01/M-02/M-04/M-05 metrics and interpretations, updated 16-test counts, and documented all eight corrections. Created this corrections report. | Verified all numbers against regenerated JSON summaries and verified `git diff --check` exits with code `0`. | **RESOLVED** |

---

## C. Updated Data Insights (Verified Only)

All values below were freshly computed on the unchanged `568,454 × 10` dataset (verified SHA-256 `414428bdb3418c3d7d0acbf8aa9bccd808616938fa3e36e1fda218cc2d47af8a`):

- **Validation Policy Outcome (`validate_dataset(df)`):**
  - Default (`strict_helpfulness=False`): `status = "PASSED_WITH_WARNINGS"`, `is_valid = True`, `error_count = 0`, `warning_count = 7` (`26` missing `ProfileName`, `27` missing `Summary`, `281` non-`Id` duplicates, `174,875` duplicate `Text`, `95` conflicting-score texts, `1,205` same-product duplicates, `2` rows with `HelpfulnessNumerator > HelpfulnessDenominator`).
  - Strict (`strict_helpfulness=True`): `status = "FAILED"`, `is_valid = False`, `error_count = 1`.
- **Corrected Duplicate Decomposition (M-04):**
  - Exact 10-column duplicates: `0` (`0.0000%`)
  - Same-product duplicates `(UserId, ProductId, Time, Text)`: **`1,205` (`0.2120%`)**
  - Cross-product duplicates (distinct `ProductId` per `(UserId, Time, Text)`): **`173,357` (`30.4962%`)** across **`57,862`** multi-product review groups
  - All `(UserId, Time, Text)` duplicates: `174,562` (`30.7082%`) = `173,357 + 1,205`
  - Duplicate `Text` (any user/product): `174,875` (`30.7633%`; `393,579` unique texts; `95` texts with conflicting `Score`)
- **Corrected Whitespace Breakdown (M-01):**
  - Repeated spaces (`2+` consecutive spaces): `276,677` (`48.6718%`)
  - Double spaces after sentence-ending punctuation (`[.!?]  +`): `263,393` (`46.3350%`, representing `95.20%` of repeated-space rows)
  - Excessive spaces (`3+` consecutive spaces): **`0` (`0.0000%`)**
  - Tabs or newlines (`\t`, `\r`, `\n`): **`0` (`0.0000%`)**
  - Leading or trailing whitespace: **`0` (`0.0000%`)**
- **Corrected Elongated-Word Prevalence (M-02):**
  - Naive raw regex on uncleaned text: `21,091` (`3.7102%`)
  - Non-destructive analytical view (HTML tags, URLs, HTML entities, and standalone `www` removed): **`9,731` (`1.7118%`)** (`11,360` URL/HTML false positives eliminated)
- **Ratings, Lengths & `Summary` vs. `Text` (Unchanged Core Distributions):**
  - `Score` shares: `1`: `9.19%`, `2`: `5.24%`, `3`: `7.50%`, `4`: `14.19%`, `5`: `63.88%` (`5.41:1` exploratory binary imbalance; `10.41:1` exploratory 3-class Pos:Neu imbalance).
  - `Text` words: Mean `80.26`, Median `56`, P95 `218`, P99 `388`, Max `3,432`; `15.78%` `> 128` words, `3.31%` `> 256` words, `0.40%` `> 512` words; `149` reviews (`0.0262%`) `<= 10` words.
  - `Summary` vs. `Text` (`n = 50,000`, `seed = 42` sample): `83.03%` of summaries contain at least one word absent from `Text` (`50.34%` mean novel-word share) — treated strictly as an **untested ablation hypothesis** for Phases 04–08.

---

## D. Testing Results

| Environment | Exact Command | Total | Passed | Failed | Skipped | Runtime |
|---|---|---:|---:|---:|---:|---:|
| **Python 3.14.6 / `pandas 3.0.3`** | `python -m unittest discover -s tests -v` | 16 | 16 | 0 | 0 | `0.451s` |
| **Python 3.10.11 / `pandas 2.3.3`** | `& "C:\Users\IT\AppData\Local\Programs\Python\Python310\python.exe" -m unittest discover -s tests -v` | 16 | 16 | 0 | 0 | `0.298s` |

- **Execution limitations:** `pytest` is not installed in the local Python environment, so discovery ran via Python's built-in `unittest` module (`tests/test_data.py` uses `unittest.TestCase` and remains directly runnable under `pytest` as well). `tests/test_models.py`, `tests/test_pipeline.py`, and `tests/test_preprocessing.py` remain empty placeholders owned by later phases and were not modified.
- **Additional regression checks:**
  - Dataset integrity check (`get_dataset_path(verify_checksum=True)`): **PASSED** — `Amazon Customer Reviews.csv` (`301,472,546` bytes) SHA-256 verified unchanged.
  - `git diff --check`: **PASSED** (exit code `0`, zero whitespace/conflict issues).

---

## E. Notebook Execution Results

Both notebooks were freshly executed end-to-end from the project root in sequential cell order via `jupyter nbconvert --to notebook --execute --inplace`:

| Notebook | Execution Status | Executed Cells | Errors | Arabic Chars | Absolute Paths in Code | Runtime |
|---|---|---|---:|---:|---:|---:|
| `notebooks/01_data_understanding.ipynb` | **FULLY EXECUTED** | `1..15` (`15/15`) | `0` | `0` | `0` | `1m04s` |
| `notebooks/02_eda.ipynb` | **FULLY EXECUTED** | `1..17` (`17/17`) | `0` | `0` | `0` | `1m31s` |

- Kernel used: Python `3.10.11` (`pandas 2.3.3`, `numpy 2.2.6`, `matplotlib 3.10.9`, `seaborn 0.13.2`, `nbconvert 7.17.1`, `nbclient 0.11.0`).
- Zero hidden state dependencies, zero undefined variables, and all regenerated figures/JSON metrics match embedded notebook outputs.

---

## F. Changed Files

### Modified Files (11 tracked files)
1. **`configs/data_config.yaml`** — Added `validation.strict_helpfulness: false` to centralize the two-tier helpfulness validation policy (M-06).
2. **`src/data/validation.py`** — Implemented `status` / `has_warnings` / configurable `strict_helpfulness` policy (M-06), exact `cross_product_duplicate_rows` & `conflicting_score_text_count` in `analyze_duplicates()` (M-04), dynamic `build_validation_checks_table()` helper (M-03), and early-return guard for duplicate column names (caught during M-07).
3. **`tests/test_data.py`** — Expanded unit tests from 13 to 16 covering missing `Score`, duplicate column names, cross-product vs. same-product duplicates, default vs. strict helpfulness policy, `Time`/negative-numeric edge cases, and dynamic checks-table verification (M-07).
4. **`notebooks/01_data_understanding.ipynb`** — Replaced hardcoded quality checks table with `build_validation_checks_table(validation_result)` (M-03), added exact cross-product vs. same-product duplicate decomposition and updated chart (M-04), demonstrated default vs. strict helpfulness policy (M-06), and re-executed end-to-end.
5. **`notebooks/02_eda.ipynb`** — Separated whitespace metrics accurately (M-01), implemented URL/HTML-excluded analytical elongated-word detection via cross-version compiled regexes (M-02), removed hardcoded title/table counts (M-03), tightened observations vs. hypotheses & non-causal language (M-05), and re-executed end-to-end.
6. **`reports/figures/01_duplicate_analysis.png`** — Regenerated with explicit Same-Product (`1,205`) vs. Cross-Product (`173,357`) vs. Combined `(UserId, Time, Text)` (`174,562`) bars (M-04).
7. **`reports/figures/02_text_quality_patterns.png`** — Regenerated with separated whitespace metrics (M-01), corrected URL/HTML-excluded elongated-word count (`9,731`, `1.71%`) (M-02), and wider x-axis padding so all labels render cleanly.
8. **`reports/metrics/phase01_validation_summary.json`** — Regenerated from `01_data_understanding.ipynb` with `status: "PASSED_WITH_WARNINGS"`, `is_valid: true`, `cross_product_duplicate_rows: 173357`, and dynamic `validation_checks_table` (M-03, M-04, M-06).
9. **`reports/metrics/phase02_eda_summary.json`** — Regenerated from `02_eda.ipynb` with separated whitespace metrics, `elongated_words_methodology_comparison` (`21,091` raw vs. `9,731` cleaned), and full yearly temporal stats (M-01, M-02, M-03).
10. **`docs/dataset_documentation.md`** — Synchronized with corrected M-01, M-02, M-04, M-05, and M-06 metrics and policy documentation.
11. **`reports/phase_01_02_completion_report.md`** — Updated Git HEAD (`efeca99`), metrics, validation policy, 16-test counts, and correction summary (M-08).

### Newly Created File (1 untracked file)
12. **`reports/reviews/nadia_phase_01_02_corrections_report.md`** — This review corrections report documenting all resolutions and verification results.

*(Unchanged deliverables such as `src/data/loader.py`, `README.md`, `requirements.txt`, `.gitignore`, the other 10 unchanged figures in `reports/figures/`, and all other team members' modules were not modified.)*

---

## G. Remaining Issues

1. **`pytest` CLI not installed locally:** Unit tests ran cleanly under `unittest` (`16/16` passing on both Python 3.14.6 and Python 3.10.11) and are written with `unittest.TestCase` so they also run under `pytest` once installed in CI or teammate environments.
2. **Sampled lexical overlap in `Summary` vs. `Text`:** Token-level Jaccard/novel-word metrics remain computed on a fixed-seed reproducible sample (`n = 50,000`, `seed = 42`), transparently labeled in both the notebook and JSON summary; all other metrics run on all `568,454` rows.
3. **Downstream ownership boundaries preserved:** Final Binary vs. 3-Class label mapping, deduplication/group-splitting policy, `95` conflicting-score resolution, and `Text` vs. `Summary + Text` experimental ablations remain intentionally deferred to **Ahmed (Phase 03)**, **Yasmin (Phase 04)**, **Fatma (Phases 05–06)**, and **Mazhar (Phases 07–08)**.
4. **Git working tree intentionally uncommitted:** Per instructions, no Git commit, push, or merge was executed so the Team Leader can inspect the exact diff before committing.

---

## H. Final Readiness Assessment

**READY FOR SECOND REVIEW**
