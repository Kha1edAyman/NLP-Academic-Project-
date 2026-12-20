# Independent Code Review — Phase 03 Corrective Pull Request

| Field | Value |
|---|---|
| **Project** | Amazon Reviews Sentiment Analysis (`NLP-Academic-Project-`) |
| **Base Branch** | `origin/develop` (`761bf08`) |
| **PR Source Branch** | `origin/fix/phase03-post-merge-review` |
| **Exact Commit Reviewed** | `c971ed2` (`fix(phase03): resolve post-merge review findings F-01 through F-06`) |
| **Working Branch During Review** | `develop` (untouched) |
| **Review Date** | 2026-12-13 |
| **Final Verdict** | **APPROVE WITH DOCUMENTED LIMITATIONS** |

---

## 1. Executive Summary

Independent code inspection, full-suite testing (`40/40` passing under Python `3.11.9` `unittest`), adversarial edge-case verification, and an isolated full-dataset (`568,454 × 10`) end-to-end execution confirm that **all six primary findings (`F-01` through `F-06`) are genuinely FIXED** in commit `c971ed2`.

- **Core correctness & safety:** Labeling, grouping, splitting, and validation now operate positionally on non-unique indices (`F-01`), fingerprint empty/missing text rows by exact non-ID metadata under `empty_text_policy="keep"` (`F-02`), enforce `require_all_classes_in_splits=True` with upfront `StratifiedGroupKFold` feasibility checks (`F-03`), separate dev dependencies in `requirements-dev.txt` (`F-04`), reject stringified ratings by default via `allow_string_scores=False` (`F-05`), and surface the `46` conflicting-label duplicate groups (`167` rows) in `SplitValidationResult.warnings` (`F-06`).
- **Low-priority items (`F-07`–`F-09`):** `F-07` (notebook portability) and `F-09` (peak memory `1,551.8 MB` / `26.70s` on 568K rows) remain unchanged, and `F-08` (test coverage) is partially fixed (`40/40` tests pass; CLI dry-run and missing-artifact `FileNotFoundError` tests are absent from `tests/test_phase03.py` but were verified directly). None of these block Phase 04.
- **Limitation:** `pytest` is not installed in the existing local Python environments (all 40 tests were executed via `unittest`), and `notebooks/03_label_analysis.ipynb` was not re-executed in `c971ed2` (its saved outputs still show `PASSED` instead of `PASSED_WITH_WARNINGS`).

---

## 2. Git Verification & Diff Scope

- `git branch --show-current`: `develop` (unchanged throughout review).
- `git log --oneline origin/develop..origin/fix/phase03-post-merge-review`: `c971ed2 fix(phase03): resolve post-merge review findings F-01 through F-06`.
- `git diff --check origin/develop...origin/fix/phase03-post-merge-review`: exited `0` (no whitespace/conflict errors).
- **Changed files (10 files, `+1,092 / -209`):** `.gitignore`, `README.md`, `configs/data_config.yaml`, `docs/phase03_label_engineering_and_splitting.md`, `reports/metrics/phase03_label_summary.json`, `reports/metrics/phase03_split_summary.json`, `requirements-dev.txt` (new), `src/data/labeling.py`, `src/data/splitting.py`, `tests/test_phase03.py`. No unrelated Phase 01/02 files or raw datasets were modified.
- **Isolation note:** Because `.git/worktrees` creation was blocked by sandbox permissions on `.git/`, `c971ed2` was extracted cleanly via `git archive` into `/tmp/phase03-independent-review` for execution and removed after testing (`TEMP_CLEANED_OK`).

---

## 3. Verification of Findings F-01 Through F-09

### F-01 — Non-Unique DataFrame Index (Medium)
- **Original issue:** Duplicate DataFrame index labels crashed `apply_label_engineering()` (`ValueError: cannot reindex on an axis with duplicate labels`) and caused false cross-split row-index overlap in `validate_splits()`.
- **Current implementation:** `src/data/labeling.py` (`_analyze_score_series`, `_analyze_text_usability`, `validate_labels`, `apply_label_engineering`) resets index views internally (`reset_index(drop=True)`), uses `np.flatnonzero` + `.iloc[...]`, and preserves the original index on output rows. `src/data/splitting.py` (`_hash_content_rows`, `_compute_group_statistics`, `validate_splits`, `split_dataset`) uses positional Series/NumPy indexing, multiset `Counter` conservation, and `row_positions` disjointness when `not full_df.index.is_unique`.
- **Verification method:** Code inspection + `unittest` (`test_f01_*`) + adversarial script (`verify_c971ed2.py`).
- **Actual test evidence:** Shuffled, non-sequential, duplicate index (`[100, 5, 5, 200, 100, 7] * 5`) passed `run_phase03_pipeline()` (`30` rows preserved, `PASSED_WITH_WARNINGS`); empty and 1-row DataFrames raised clear `ValueError`s.
- **Status:** **FIXED**
- **Remaining risk:** Minimal (only if `validate_splits` is called directly without `row_positions` on duplicate-index frames lacking unique `Id`, in which case `Counter` + content-hash checks still guard integrity).
- **Does it block Phase 04?** **NO** — duplicate indices no longer crash or corrupt splits.

### F-02 — Empty Text Policy (Medium)
- **Original issue:** `empty_text_policy="keep"` isolated each empty/missing-text row into a unique sentinel key, causing `validate_splits()` to raise `RuntimeError` when two empty-text rows shared identical non-ID metadata.
- **Current implementation:** `src/data/splitting.py` (`build_group_keys`, `_hash_content_rows`) fingerprints empty/missing text rows by exact non-ID content columns (`__EMPTY_TEXT_RECORD_{hash}__`) when `fallback_df` is provided, keeping identical-metadata empty rows in the same split while isolating unrelated empty rows and keeping `exact_non_id_record_overlap_count` active.
- **Verification method:** Code inspection + `test_f02_empty_text_keep_policy_with_duplicate_metadata_and_leakage_protection` + adversarial script (`empty=""`, `None`, `"   "`, `np.nan`, identical/distinct metadata, repeated indices).
- **Actual test evidence:** `empty_rows: 6, grouped: 4, isolated: 2`, `PASSED_WITH_WARNINGS`, `0` exact-record overlap; manual cross-split move of an identical empty row is caught by `validate_splits()`.
- **Status:** **FIXED**
- **Remaining risk:** None.
- **Does it block Phase 04?** **NO**.

### F-03 — Missing Classes in Splits (Medium)
- **Original issue:** `validate_splits()` returned `is_valid=True` even when a split lacked a source class, and `StratifiedGroupKFold` leaked raw sklearn `ValueError`s on small `n_groups`.
- **Current implementation:** Added `require_all_classes_in_splits: true` in `configs/data_config.yaml` and `SplittingConfig`. `split_dataset()` enforces `>= 3` groups per present class (supporting single-class and two-class datasets), `_assign_groups_proportional()` includes a class-coverage feasibility guard, `_assign_groups_kfold()` validates per-class group counts upfront and contextualizes sklearn `ValueError`s without random fallback, and `validate_splits()` emits an error when `require_all_classes_in_splits=True` and a source class is missing from any split.
- **Verification method:** Code inspection + `test_f03_stratification_feasibility_single_class_absent_class_and_kfold_checks` + `verify_c971ed2.py`.
- **Actual test evidence:** 2-group `Neutral` class rejected with contextual `ValueError`; single-class and two-class datasets passed cleanly; missing class in `val` caused `validate_splits()` to return `FAILED` (`is_valid=False`).
- **Status:** **FIXED**
- **Remaining risk:** None.
- **Does it block Phase 04?** **NO**.

### F-04 — Environment Dependencies (Medium)
- **Original issue:** `.venv` lacked `scikit-learn`, `pyarrow`, `matplotlib`, `seaborn`, and `pytest`, and dev dependencies were not separated.
- **Current implementation:** Added `requirements-dev.txt` (`-r requirements.txt`, `pytest`, `nbconvert`, `nbclient`, `ipykernel`), added `.venv/`, `venv/`, `.pytest_cache/` to `.gitignore`, and updated `README.md` with venv setup and both `pytest -v` and `python -m unittest discover -s tests -v`. Production `requirements.txt` is unchanged.
- **Verification method:** Inspected `requirements-dev.txt`, `.gitignore`, `README.md`, `requirements.txt`.
- **Actual test evidence:** Local `.venv` and Python `3.11.9` were not modified during review (per rules); `pytest` was not installed locally, while `unittest` ran all `40/40` tests under Python `3.11.9`.
- **Status:** **FIXED**
- **Remaining risk:** Developers must run `pip install -r requirements-dev.txt` in a clean venv to use `pytest` and notebook runners.
- **Does it block Phase 04?** **NO**.

### F-05 — Stringified Ratings (Low)
- **Original issue:** Stringified numeric ratings like `"5"` were silently accepted via `pd.to_numeric`.
- **Current implementation:** Added `allow_string_scores: false` in `configs/data_config.yaml` and `LabelEngineeringConfig`. `_analyze_score_series()` explicitly rejects string scores by default and, when `allow_string_scores=True`, accepts only strict integer strings (`^[+-]?\d+(?:\.0+)?$`) while rejecting malformed strings (`"five"`, `"2.5"`, `"1e0"`, `"nan"`).
- **Verification method:** Code inspection + `test_f05_stringified_numeric_ratings_explicit_policy` + `verify_c971ed2.py`.
- **Actual test evidence:** `["1","5","3","4","2"]` rejected when `allow_string_scores=False`, accepted when `True`; `["5","0","6","five","1"]` rejected; `NaN` rejected.
- **Status:** **FIXED**
- **Remaining risk:** None.
- **Does it block Phase 04?** **NO**.

### F-06 — Conflicting Duplicate Labels (Low)
- **Original issue:** `46` conflicting-label duplicate groups (`167` rows) were not surfaced in `SplitValidationResult.warnings`.
- **Current implementation:** `validate_splits()` computes `conflicting_label_groups` and `conflicting_label_rows`, appends a clear warning to `SplitValidationResult.warnings`, sets `status = "PASSED_WITH_WARNINGS"`, and documents the intact-group policy in `docs/phase03_label_engineering_and_splitting.md`.
- **Verification method:** Real dataset execution (`verify_c971ed2.py`) + `phase03_split_summary.json` comparison.
- **Actual test evidence:** Independently reproduced `46` conflicting-label groups (`167` rows) on the `568,454`-row dataset; `SplitValidationResult.status == "PASSED_WITH_WARNINGS"` and JSON matched committed `phase03_split_summary.json` identically (`True`).
- **Status:** **FIXED**
- **Remaining risk:** None.
- **Does it block Phase 04?** **NO**.

### F-07 — Notebook Portability (Low)
- **Original issue:** `notebooks/03_label_analysis.ipynb` used positional `itertuples()` (`row._4`, `row._3`) and had Windows-specific saved output paths.
- **Current implementation:** `03_label_analysis.ipynb` was not modified in `c971ed2`.
- **Verification method:** Inspected `git diff --name-status origin/develop...origin/fix/phase03-post-merge-review`.
- **Status:** **NOT FIXED**
- **Remaining risk:** Positional tuple access can break if table columns change, and saved notebook outputs still show `Leakage Validation Status: PASSED` from before `F-06`.
- **Does it block Phase 04?** **NO** — Phase 04 consumes `src/data/phase03_pipeline.py` and Parquet splits, not the notebook.

### F-08 — Test Coverage (Low)
- **Original issue:** Missing tests for CLI dry-run, single-class datasets, duplicate indices, and missing artifacts (`FileNotFoundError`).
- **Current implementation:** `tests/test_phase03.py` added 6 new tests covering `F-01` (duplicate indices), `F-02`, `F-03` (including single-class datasets), `F-05`, and `F-06`. CLI `--no-save` and `load_phase03_splits()` `FileNotFoundError` tests were not added to `tests/test_phase03.py`.
- **Verification method:** Inspected `tests/test_phase03.py` and executed CLI dry-run + `load_phase03_splits()` `FileNotFoundError` check directly.
- **Status:** **PARTIALLY FIXED**
- **Remaining risk:** Low; both missing scenarios were verified directly and pass.
- **Does it block Phase 04?** **NO**.

### F-09 — Memory Usage (Low)
- **Original issue:** Multiple full-dataset DataFrame copies during `run_phase03_pipeline()`.
- **Current implementation:** Copy structure is unchanged; measured `max_rss = 1,551.8 MB` and `26.70s` runtime on the full `568,454 × 10` dataset.
- **Status:** **NOT FIXED**
- **Remaining risk:** ~1.55 GB peak RSS is well within modern workstation limits.
- **Does it block Phase 04?** **NO**.

---

## 4. Newly Discovered Findings

1. **Low — Stale saved outputs in `notebooks/03_label_analysis.ipynb`:**
   - **File:** `notebooks/03_label_analysis.ipynb` (Cells 15 and 21 saved outputs).
   - **Exact problem:** Because the notebook was not re-executed in `c971ed2`, saved outputs still display `Leakage Validation Status: PASSED` instead of `PASSED_WITH_WARNINGS` (`46` conflicting-label groups).
   - **Recommended correction:** Re-execute `03_label_analysis.ipynb` in a follow-up docs/notebook refresh (non-blocking).

---

## 5. Summary of All Test & Real-Dataset Verification Results

- **Environment:** `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3` (`Python 3.11.9`, `pandas 2.3.3`, `numpy 2.3.5`, `pyyaml 6.0.3`, `huggingface_hub 1.29.0`, `scikit-learn 1.9.0`, `pyarrow 25.0.1`, `matplotlib 3.10.0`, `seaborn 0.13.2`). `pytest` is not installed locally.
- **Full `unittest` suite (`PYTHONDONTWRITEBYTECODE=1 ... -m unittest discover -s tests -v`):** **40 passed, 0 failed, 0 skipped** (`0.680s`; 16 Phase 01/02 tests + 24 Phase 03 tests).
- **Full-dataset pipeline (`verify_c971ed2.py` in temp dir):** `26.70s`, `max_rss = 1,551.8 MB`, `phase03_label_summary.json` exact match = `True`, `phase03_split_summary.json` exact match = `True`, `46` conflicting-label groups (`167` rows).
- **CLI dry-run (`scripts/run_phase03.py --no-save --no-verify-checksum`):** Exited `0`, `568,454` rows → `397,918 / 85,268 / 85,268`, `Leakage Validation: PASSED_WITH_WARNINGS`.

---

## 6. Phase 04 Integration Readiness

Phase 04 can safely consume `load_phase03_splits()` (`train.parquet`, `val.parquet`, `test.parquet`) after running `python scripts/run_phase03.py` locally. Schema (`13` columns: original 10 + `sentiment`, `label`, `text_group_id`), `int64` `label` (`0, 1, 2`), unmodified raw `Text`, zero cross-split leakage, and `configs/data_config.yaml` compatibility are all intact.

---

## 7. Final Verdict

**APPROVE WITH DOCUMENTED LIMITATIONS**

- **F-01 through F-06:** All **FIXED** and verified.
- **F-07 through F-09:** `F-07` and `F-09` remain (Low, non-blocking); `F-08` is partially fixed (`40/40` tests pass).
- **Safe to integrate with Phase 04?** **Yes.**
- **Merge recommendation:** **Ready to merge into `develop`**, noting the two non-blocking limitations (`pytest` not installed in the local test environment; `03_label_analysis.ipynb` saved outputs predate `F-06` warning status).
