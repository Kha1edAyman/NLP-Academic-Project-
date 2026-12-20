# Phase 03 — Comprehensive Post-Merge Code Review, Testing & Integration Audit

| Field | Value |
|---|---|
| **Project** | Amazon Reviews Sentiment Analysis (`NLP-Academic-Project-`) |
| **Audited Branch / Commit** | `develop` at `761bf08` (`Merge pull request #4 from Kha1edAyman/feature/label-engineering`, merging `e7f736d`) |
| **Baseline Commit** | `fcd4e18` (Phase 01 & Phase 02 merged into `develop`) |
| **Phase Reviewed** | Phase 03 — Label Engineering & Data Splitting |
| **Audit Date** | 2026-12-12 |
| **Review Report Path** | `reports/reviews/ahmed_phase03_post_merge_review.md` |

---

## A. Executive Summary

- **Overall Assessment:** On the actual `568,454 × 10` Amazon Customer Reviews dataset, the Phase 03 implementation (`src/data/labeling.py`, `src/data/splitting.py`, `src/data/phase03_pipeline.py`, `scripts/run_phase03.py`) is **scientifically accurate, deterministic, fast (~26.9s end-to-end), and leakage-free**. Independent execution in an isolated temporary directory reproduced `phase03_label_summary.json` and `phase03_split_summary.json` bit-for-bit (`397,918` train / `85,268` val / `85,268` test, `0` raw or normalized text overlap, max class drift `0.0006 pp`).
- **Technical Reliability:** Core logic is modular, well-typed, and non-mutating on clean sequential-index DataFrames. However, adversarial edge-case testing uncovered **4 Medium defects**:
  1. Non-unique DataFrame index labels crash `apply_label_engineering()` and produce false overlap in `validate_splits()` (**F-01**).
  2. `empty_text_policy="keep"` crashes `validate_splits()` when two empty/missing-text rows share identical non-ID metadata (**F-02**).
  3. Impossible / single-member rare-class stratification silently passes `validate_splits()` with `is_valid=True` (`PASSED_WITH_WARNINGS`) even when a split lacks a class, and `stratified_group_kfold` leaks raw scikit-learn `ValueError` on small `n_groups` (**F-03**).
  4. The project `.venv` is out of sync with `requirements.txt` (missing `scikit-learn`, `pyarrow`, `matplotlib`, `seaborn`, and `pytest`), causing `tests/test_phase03.py` to fail import inside `.venv` (**F-04**).
- **Phase 01 & Phase 02 Integration:** Clean and backward-compatible. Phase 03 reuses `src.data.loader.load_dataset()`, `src.data.validation.validate_dataset()`, and `configs/data_config.yaml` without altering Phase 01/02 artifacts or violating read-only boundaries. All 16 Phase 01/02 tests continue to pass.
- **Phase 04 Readiness:** The output contract (`load_phase03_splits()` returning `train.parquet`, `val.parquet`, `test.parquet` with preserved `Text`, `Summary`, `Score`, `sentiment`, `label`, `text_group_id`) is clean and ready for Phase 04 once `python scripts/run_phase03.py` is run locally to populate `DataSet/processed/` (currently empty in Git, as expected). Fixing **F-01–F-04** on a corrective branch is recommended before Phase 04 builds on these APIs.

---

## B. Test Results

### 1. Project Test Suites

| Command | Environment | Result | Passed | Failed / Errors | Skipped | Notes |
|---|---|---|---|---|---|---|
| `.venv/bin/python -m pytest tests/test_phase03.py -v` | `.venv` (Python 3.14.7) | **NOT RUN** | 0 | 0 | 0 | `No module named pytest` |
| `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m pytest -v` | System Python 3.11 | **NOT RUN** | 0 | 0 | 0 | `No module named pytest` |
| `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -p "test_phase03.py" -v` | `.venv` (Python 3.14.7) | **ERROR** | 0 | 1 error | 0 | `ModuleNotFoundError: No module named 'sklearn'` in `src/data/splitting.py:32` |
| `PYTHONDONTWRITEBYTECODE=1 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m unittest discover -s tests -p "test_phase03.py" -v` | Python 3.11 (`pandas 2.3.3`, `sklearn 1.9.0`, `pyarrow 25.0.1`) | **PASSED** | 18 | 0 | 0 | Ran in `0.517s` |
| `PYTHONDONTWRITEBYTECODE=1 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m unittest discover -s tests -v` | Python 3.11 | **PASSED** | 34 | 0 | 0 | Full suite (`16` Phase 01/02 + `18` Phase 03) in `0.401s` |

### 2. Full-Dataset Pipeline & CLI Verification (Isolated / Dry-Run)

| Command | Environment | Result | Notes |
|---|---|---|---|
| `HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 .../audit_phase03.py` | Python 3.11 (temp output dir) | **PASSED** (`26.88s`) | Verified full `568,454 × 10` dataset end-to-end: `source_validation=PASSED_WITH_WARNINGS`, `label_validation=PASSED`, `split_validation=PASSED`; generated JSONs matched committed `phase03_label_summary.json` and `phase03_split_summary.json` identically; `0` raw text overlap across splits. |
| `HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 scripts/run_phase03.py --no-save --no-verify-checksum` | Python 3.11 | **PASSED** (`26s`) | CLI entrypoint exited `0` with identical split counts and class proportions. |
| `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -c "... apply_label_engineering ..."` | `.venv` (`pandas 3.1.2`, Arrow `str` dtype) | **PASSED** | Verified `labeling.py` works cleanly on `pandas 3.1.2` `str` dtype (including `empty_text_policy="exclude"`). |

### 3. Isolated Adversarial Edge-Case Verification (`audit_phase03.py`, Python 3.11)

| Case | Scenario | Observed Behavior |
|---|---|---|
| **EC1** | Single-class dataset (`n=15`, all `Score=5`, `proportional`) | `PASSED`, sizes `[11, 2, 2]`. |
| **EC2a** | 1-member rare class (`Neutral=1`, `n=30`, `proportional`) | `PASSED_WITH_WARNINGS` (`is_valid=True`); `val` and `test` missing `Neutral`. |
| **EC2b** | 1-member rare class (`Neutral=1`, `Negative=4`, `n=30`, `kfold=20`) | `PASSED_WITH_WARNINGS` (`is_valid=True`) + sklearn `UserWarning`; `val` missed **both** `Negative` and `Neutral`. |
| **EC3** | Small dataset (`n=20`) with `stratified_group_kfold` (`n_splits=20`) | Raised raw sklearn `ValueError: n_splits=20 cannot be greater than the number of members in each class.` |
| **EC4** | Stringified ratings (`["1","2","3","4","5"]`) | Silently accepted as valid ratings; `Score` remained `object` dtype while `label` became `int64`. |
| **EC5** | Duplicate empty `Text=""` rows with identical metadata (`empty_text_policy="keep"`) | Raised `RuntimeError: Split integrity validation failed: ['Exact non-ID record overlap across splits: train∩val=1...']`. |
| **EC6** | Non-unique DataFrame index (`df.index = [0]*15`) | Crashed in `apply_label_engineering()` with `ValueError: cannot reindex on an axis with duplicate labels`. |
| **EC7** | Conflicting labels in duplicate group (`Score` `1` and `5` on identical text) | Kept intact in one split (`conflicting_label_groups=1`), `validation.warnings` had no conflict warning. |
| **EC8** | Float `Score` with `np.nan` and `invalid_score_policy="exclude"` | Excluded `NaN`; retained `Score` as `float64` and `label` as `int64`. |
| **EC9** | Input DataFrame immutability through `run_phase03_pipeline()` | `assert_frame_equal` passed (`OK`). |

---

## C. Findings Table

| ID | Severity | File | Issue | Evidence | Recommended Fix |
|---|---|---|---|---|---|
| **F-01** | **Medium** | `src/data/labeling.py` (`_analyze_score_series` L345, L358, L366, L373, L377; `_analyze_text_usability` L440, L443, L446) & `src/data/splitting.py` (`validate_splits` L549–559) | **Non-unique DataFrame index crashes labeling and corrupts split index-overlap checks.** Index-aligned `.loc[...]` assignments raise `ValueError` when `df.index` has duplicate labels, and `set(sdf.index.tolist())` treats distinct rows sharing an index label as cross-split overlap. | **EC6:** `df.index = [0]*15` crashed at `labeling.py:440` (`ValueError: cannot reindex on an axis with duplicate labels`). | Use positional NumPy/boolean indexing or normalize/reject non-unique indices in `apply_label_engineering()` and `split_dataset()` (or reset index safely while optionally tracking original position). |
| **F-02** | **Medium** | `src/data/splitting.py` (`build_group_keys` L295–302 & `validate_splits` L611–628) | **`empty_text_policy="keep"` fails with `RuntimeError` when two empty/missing-text rows share identical non-ID metadata.** Isolating empty rows into per-row sentinel groups allows identical-metadata empty rows to land in different splits, triggering `exact_non_id_record_overlap_count > 0`. | **EC5:** Raised `RuntimeError: Split integrity validation failed: ['Exact non-ID record overlap across splits: train∩val=1, train∩test=0, val∩test=0.']`. | Exclude isolated empty-text rows from the cross-split exact-record hash check when `empty_text_policy="keep"`, or group identical `(non-ID record)` empty rows intentionally and document the choice. |
| **F-03** | **Medium** | `src/data/splitting.py` (`_assign_groups_kfold` L446–474 & `validate_splits` L630–639) | **Impossible stratification / missing-class splits pass `is_valid=True`, and `kfold` leaks raw sklearn errors.** Missing a class in a split only records a warning (`PASSED_WITH_WARNINGS`), and `stratified_group_kfold` with small per-class counts raises an uncontextualized sklearn `ValueError`. | **EC2a/EC2b:** 1-member `Neutral` class produced `PASSED_WITH_WARNINGS` with `val` missing `Neutral` (and `Negative` in kfold). **EC3:** `n=20`, `n_splits=20` leaked sklearn `ValueError`. | Add an explicit pre-check in `_assign_groups_kfold` when any class has `< n_splits_kfold` groups, and add a configurable flag (e.g. `require_all_classes_in_splits: true` by default) so missing-class splits fail clearly unless explicitly allowed. |
| **F-04** | **Medium** | `requirements.txt` & `.venv` | **Project `.venv` is out of sync with `requirements.txt`, and `pytest` is missing.** Running `tests/test_phase03.py` in `.venv` fails on `ModuleNotFoundError: No module named 'sklearn'`, and `pytest` is unavailable in both `.venv` and Python 3.11 despite documented/expected `pytest` execution. | `.venv` check showed `sklearn`, `pyarrow`, `matplotlib`, `seaborn`, and `pytest` missing; `unittest` in `.venv` failed import at `splitting.py:32`. | Sync `.venv` with `requirements.txt`, and add `pytest` (or a `requirements-dev.txt`) if `pytest` is the standard runner. |
| **F-05** | **Low** | `src/data/labeling.py` (`_analyze_score_series` L350) | **Stringified numeric ratings (e.g. `"5"`) are silently accepted.** `pd.to_numeric(..., errors="coerce")` parses `"5"` as valid rating `5`, leaving `Score` as `object`/`str` dtype. | **EC4:** `Score = ["1","2","3","4","5"]*2` succeeded with `Score` dtype `object` and `label` dtype `int64`. | Reject string/non-numeric `Score` values unless an explicit `coerce_numeric_scores=True` option is enabled. |
| **F-06** | **Low** | `src/data/splitting.py` (`validate_splits` L523–651) | **Conflicting-label duplicate groups (`46` groups / `167` rows) do not emit a validation warning.** They are stored in `summary["group_statistics"]`, while `validation.status` remains `"PASSED"`. | `phase03_split_summary.json` L58–61 reports `conflicting_label_groups: 46` (`167` rows) while `leakage_validation.status` is `"PASSED"` with `warnings: []`. | Emit an informational warning in `validate_splits()` (passed `group_stats`) when `conflicting_label_groups > 0` so downstream callers inspecting `validation.summary()` see it immediately. |
| **F-07** | **Low** | `notebooks/03_label_analysis.ipynb` (Cells 3, 11, 17) | **Positional `itertuples()` attributes (`row._4`, `row._3`) and machine-specific Windows paths in saved outputs.** Positional tuple indices silently break if column order changes; `C:\Users\HP\...` paths and `TqdmWarning` appear in saved cell outputs. | `nb03.txt` L90, L252, L286, L431–432, L487. | Replace `row._4`/`row._3` with named column access (`getattr(row, ...)` or `iterrows()`), and print relative paths when re-running the notebook. |
| **F-08** | **Low** | `tests/test_phase03.py` | **Minor test coverage gaps.** Missing tests for `scripts/run_phase03.py` CLI (`--no-save`), single-class datasets, non-unique index handling, and `load_phase03_splits()` `FileNotFoundError` when artifacts do not yet exist. | Inspected `tests/test_phase03.py` (18 tests, 513 lines). | Add unit tests for CLI dry-run, missing-artifact `FileNotFoundError`, single-class splitting, and post-fix F-01/F-02/F-03 behaviors. |
| **F-09** | **Low** | `src/data/labeling.py` (L741–742) & `src/data/splitting.py` (L790–795) | **Multiple full-dataset DataFrame copies in RAM.** `retained_df`, `work_df`, and `(train_df, val_df, test_df)` copy all columns on `568,454` rows. | Measured `26.88s` runtime in temp dry-run; acceptable on 16GB+ hosts but high peak RAM on constrained machines. | Optionally free intermediate `df` references or document minimum RAM (~2–3 GB) in `docs/phase03_label_engineering_and_splitting.md`. |

---

## D. Integration Results (Phase 01 → Phase 02 → Phase 03)

1. **Phase 01 → Phase 03:**
   - `src/data/phase03_pipeline.py` calls `load_dataset(config_path=..., verify_checksum=verify_checksum)` from `src/data/loader.py` (pinned revision `21a29ac81a1accede2625f4fd773a51e5df9d2d1`, SHA-256 verified) and `validate_dataset(input_df, config_path=...)` from `src/data/validation.py`.
   - Correctly leverages Phase 01's `PASSED_WITH_WARNINGS` (`is_valid=True`) policy so the 2 isolated raw helpfulness rows (`Id=44737`, `Id=64422`) do not block Phase 03.
   - `configs/data_config.yaml` preserves all `huggingface`, `schema`, `validation`, and `eda` keys intact while adding `label_engineering` and `splitting`.
2. **Phase 02 → Phase 03:**
   - Directly operationalizes Phase 02's primary findings: keeps `Score=3` (`42,640` rows, `7.5010%`) as `Neutral` (`1`), preserves raw `Text` (including HTML tags/casing) without premature cleaning, and prevents the `30.76%` duplicate-text leakage via normalized text grouping (`393,173` groups, `58,225` multi-row groups).
   - Preserves all 10 original columns (`Id`, `ProductId`, `UserId`, `ProfileName`, `HelpfulnessNumerator`, `HelpfulnessDenominator`, `Score`, `Time`, `Summary`, `Text`).
3. **Notebook & Documentation Audit:**
   - `notebooks/03_label_analysis.ipynb` imports and invokes `src.data.loader`, `src.data.validation`, `src.data.labeling`, `src.data.splitting`, and `src.data.phase03_pipeline` cleanly without duplicating core logic.
   - **Notebook Execution Limitation:** `03_label_analysis.ipynb` was **not re-executed in-place** during this audit because Cells 11, 17, and 19 write directly to `reports/figures/`, `reports/metrics/`, and `DataSet/processed/` under `PROJECT_ROOT`. Instead, saved outputs (`1..10`, `0` errors) were verified against our isolated temp-dir execution of `run_phase03_pipeline()`, matching every count, percentage, group count, and split drift (`0.0006 pp`) identically.
   - `docs/phase03_label_engineering_and_splitting.md` accurately documents the code, config, CLI command (`python scripts/run_phase03.py`), and downstream loader (`load_phase03_splits()`). All metrics in `phase03_label_summary.json` and `phase03_split_summary.json` and both PNG figures (`03_sentiment_class_distribution.png`, `03_split_comparison.png`) are consistent.

---

## E. Phase 04 Readiness & Proposed Output Schema

### Readiness Assessment
- **Safe to consume for Amazon Reviews:** Yes, once `python scripts/run_phase03.py` is executed locally to generate `DataSet/processed/{train,val,test}.parquet` (currently `DataSet/processed/` is empty in Git, and `load_phase03_splits()` raises an instructive `FileNotFoundError` until generated).
- **Recommended fixes before Phase 04:** Fix **F-01** (non-unique index safety), **F-02** (`empty_text_policy="keep"` overlap check), **F-03** (missing-class split gate / kfold error message), and **F-04** (sync `.venv` with `requirements.txt`) so downstream modules and tests run reliably in `.venv` and on edge-case inputs.

### Phase 03 → Phase 04 Output Schema (Verified from Generated Parquet Splits)

| Column | Dtype | Role / Meaning | Phase 04 Handling |
|---|---|---|---|
| `Id` | `int64` | Original unique row ID (`1..568454`) | Audit/traceability only (exclude from model features) |
| `ProductId` | `object`/`str` | Amazon product ASIN | Metadata only |
| `UserId` | `object`/`str` | Reviewer ID | Metadata only |
| `ProfileName` | `object`/`str` | Reviewer display name (`26` nulls) | Exclude from model features |
| `HelpfulnessNumerator` | `int64` | Helpful votes count | Post-publication metadata — do NOT use as inference feature |
| `HelpfulnessDenominator` | `int64` | Total helpfulness votes | Post-publication metadata — do NOT use as inference feature |
| `Score` | `int64` | Original star rating (`1–5`), unmodified | Traceability / Phase 09 error analysis only (do NOT feed as feature) |
| `Time` | `int64` | UNIX timestamp (seconds, day-granularity) | Optional temporal slice evaluation |
| `Summary` | `object`/`str` | Short review title (`27` nulls across dataset) | Optional secondary text input (`fillna("")` for `Summary + Text` ablation) |
| `Text` | `object`/`str` | Raw unmodified customer review body (`0` nulls) | **Primary NLP preprocessing input** |
| `sentiment` | `object`/`str` | Canonical label (`"Negative"`, `"Neutral"`, `"Positive"`) | Human-readable target / reporting |
| `label` | `int64` | Canonical numeric target (`0`, `1`, `2`) | **Primary model training/evaluation target** |
| `text_group_id` | `int64` | Deterministic normalized-text group ID | Audit/grouping only (exclude from model features) |

---

## F. Final Verdict

**CHANGES REQUIRED**

While Phase 03's core 3-class mapping, group-aware proportional splitting, and outputs on the `568,454`-row Amazon Reviews dataset are **verified accurate, deterministic, and leakage-free**, the **4 Medium findings (`F-01`, `F-02`, `F-03`, `F-04`)** represent concrete edge-case defects (crashing on non-unique indices, crashing under `empty_text_policy="keep"` with duplicate metadata, passing `is_valid=True` when a split is missing a class, and `.venv` missing `scikit-learn`/`pyarrow`/`pytest`) that should be resolved via a corrective PR to `develop` before Phase 04 builds on these modules.
