# Project Status Report — Amazon Reviews Sentiment Analysis

**Repository:** `NLP-Academic-Project-` | **Branch:** `develop` (`a8569ad`) | **Date:** 2026-12-13

---

## 1. Project Overview

- **Goal:** Build and compare 3-class sentiment analysis models (`Negative=0`, `Neutral=1`, `Positive=2`) on the Amazon Customer Reviews dataset (`568,454` rows × `10` columns) across Traditional ML, Deep Learning, and Transformer architectures.
- **Architecture:** Modular Python package (`src/`), YAML-driven configuration (`configs/`), CLI scripts (`scripts/`), analytical notebooks (`notebooks/`), automated tests (`tests/`), and persisted reports/figures/metrics (`reports/`). Raw and processed datasets live in Hugging Face cache / `DataSet/` (ignored by Git).
- **Technologies (verified in `requirements.txt` & `requirements-dev.txt`):** Python, `pandas`, `numpy`, `huggingface_hub`, `pyyaml`, `scikit-learn`, `pyarrow`, `matplotlib`, `seaborn`; dev tools: `pytest`, `nbconvert`, `nbclient`, `ipykernel`.

---

## 2. Current Progress

- **Completed & Merged into `develop`:**
  - **Phase 00 (Setup & Loader):** Repo scaffolding, `.gitignore`, Hugging Face pinned loader (`3067ecf`).
  - **Phase 01 (Data Access & Understanding):** Validation suite, notebook, docs, tests, PR #3 (`fcd4e18`).
  - **Phase 02 (EDA):** Full EDA notebook, 9 figures, metrics JSON, PR #3 (`fcd4e18`).
  - **Phase 03 (Label Engineering & Data Splitting):** Labeling, leakage-safe group-aware splitting, pipeline/CLI, tests, PR #4 (`761bf08`) + corrective PR #5 (`a8569ad`).
- **In Progress:** None currently committed on feature branches (`feature/preprocessing`, `feature/traditional-ml`, `feature/deep-learning`, `feature/transformers`, `feature/evaluation`, `feature/integration` are still at `ba61cab` Initial commit).
- **Pending:** Phases 04–10 (Text Preprocessing & Features, Baseline & Traditional ML, Deep Learning, Transformers, Error Analysis, Final Comparison, App/Delivery).

---

## 3. Phase-by-Phase Status

| Phase | Owner | Implementation Files | Tests | Outputs | Status |
|---|---|---|---|---|---|
| **00 — Setup** | Khaled | `src/data/loader.py`, `configs/data_config.yaml`, `.gitignore`, `README.md`, `requirements*.txt` | `tests/test_data.py` | HF cache (`21a29ac8...`) | **MERGED** |
| **01 — Data Understanding** | Nada | `src/data/validation.py`, `notebooks/01_data_understanding.ipynb`, `docs/dataset_documentation.md` | `tests/test_data.py` (16 tests) | 3 figures, `phase01_validation_summary.json`, `phase_01_02_completion_report.md` | **MERGED** |
| **02 — EDA** | Nada | `notebooks/02_eda.ipynb`, `docs/dataset_documentation.md` | N/A | 9 figures, `phase02_eda_summary.json` | **MERGED** |
| **03 — Label Eng. & Splitting** | Ahmed | `src/data/labeling.py`, `src/data/splitting.py`, `src/data/phase03_pipeline.py`, `scripts/run_phase03.py`, `notebooks/03_label_analysis.ipynb`, `docs/phase03_label_engineering_and_splitting.md` | `tests/test_phase03.py` (24 tests) | 2 figures, `phase03_{label,split}_summary.json` (Parquet splits generated locally via CLI) | **MERGED** |
| **04 — Preprocessing & Features** | Yasmin | `src/preprocessing/*.py`, `src/features/vectorizer.py`, `notebooks/04_data_preprocessing.ipynb` | `tests/test_preprocessing.py` (0 B) | None | **NOT STARTED** |
| **05–06 — Baseline & Trad. ML** | Fatma | `src/models/traditional.py`, `notebooks/05_baseline_models.ipynb`, `notebooks/06_traditional_ml.ipynb` | `tests/test_models.py` (0 B) | None | **NOT STARTED** |
| **07–08 — DL & Transformers** | Mazhar | `src/models/deep_learning.py`, `src/models/transformers.py`, `notebooks/07_deep_learning.ipynb`, `notebooks/08_transformers.ipynb` | `tests/test_models.py` (0 B) | None | **NOT STARTED** |
| **09–10 — Eval, Pipeline & App** | Khaled | `src/evaluation/*.py`, `src/pipeline/*.py`, `scripts/{train,evaluate}_model.py`, `app/main.py`, `notebooks/09_*.ipynb`, `notebooks/10_*.ipynb` | `tests/test_pipeline.py` (0 B) | None | **NOT STARTED** |

---

## 4. File Inventory (Grouped by Folder)

- **Root:** `.gitignore` (excludes datasets, caches, `.venv/`), `LICENSE` (0 B), `README.md` (setup & phase overview), `requirements.txt` (runtime deps), `requirements-dev.txt` (test/notebook deps).
- **`DataSet/`:** `raw/Amazon Customer Reviews.csv` (301 MB, untracked/ignored); `interim/` & `processed/` (empty).
- **`app/`:** `main.py` (0 B placeholder).
- **`configs/`:** `data_config.yaml` (HF source, schema, validation, EDA, labeling, splitting config); `experiment_config.yaml` & `model_config.yaml` (0 B placeholders).
- **`docs/`:** `dataset_documentation.md` (Phase 01–02 docs), `phase03_label_engineering_and_splitting.md` (Phase 03 docs); `architecture.md` & `team_workflow.md` (0 B placeholders).
- **`models/`:** `.gitkeep` (empty directory marker).
- **`notebooks/`:** `01_data_understanding.ipynb` (Phase 01), `02_eda.ipynb` (Phase 02), `03_label_analysis.ipynb` (Phase 03), `info.ipynb` (initial loader check); `00_project_setup.ipynb`, `04_data_preprocessing.ipynb`–`10_final_model_comparison.ipynb` (0 B placeholders).
- **`reports/`:** `phase_01_02_completion_report.md` (Phase 01–02 report); `figures/` (14 PNGs across Phases 01–03); `metrics/` (`phase01_validation_summary.json`, `phase02_eda_summary.json`, `phase03_label_summary.json`, `phase03_split_summary.json`); `reviews/` (`nada_phase_01_02_corrections_report.md` tracked; 4 independent review reports untracked).
- **`scripts/`:** `run_phase03.py` (Phase 03 CLI); `run_eda.py`, `train_model.py`, `evaluate_model.py` (0 B placeholders).
- **`src/data/`:** `loader.py` (HF pinned loader + SHA-256), `validation.py` (read-only schema/quality validator), `labeling.py` (3-class mapping & validation), `splitting.py` (leakage-safe group-aware splitter), `phase03_pipeline.py` (Phase 03 orchestration & Parquet I/O).
- **`src/{preprocessing,features,models,evaluation,pipeline}/`:** All 16 `.py` files are 0 B placeholders.
- **`tests/`:** `test_data.py` (16 Phase 01/02 tests), `test_phase03.py` (24 Phase 03 tests); `test_models.py`, `test_pipeline.py`, `test_preprocessing.py` (0 B placeholders).

---

## 5. Git Status

- **Current branch:** `develop` at `a8569ad` (synced with `origin/develop`).
- **Latest commits on `develop`:**
  - `a8569ad` — Merge PR #5 (`fix/phase03-post-merge-review`, commit `c971ed2`)
  - `761bf08` — Merge PR #4 (`feature/label-engineering`, commit `e7f736d`)
  - `fcd4e18` — Merge PR #3 (`feature/data-eda`, commits `efeca99`, `5ca946a`, `d959d9b`)
- **Remote branches:** `origin/main`, `origin/develop`, `origin/feature/{data-eda,label-engineering,preprocessing,traditional-ml,deep-learning,transformers,evaluation,integration}`, `origin/fix/phase03-post-merge-review`.
- **Uncommitted / untracked changes:** No modified tracked files. 4 untracked review reports in `reports/reviews/` (`nadia_phase_01_02_code_review.md`, `nadia_phase_01_02_second_review.md`, `ahmed_phase03_post_merge_review.md`, `phase03_corrective_pr_independent_review.md`).

---

## 6. Quality Status

- **Test Results (verified on `c971ed2` under Python 3.11.9 `unittest`):** **40/40 passed** (`16` in `test_data.py`, `24` in `test_phase03.py`), `0` failed, `0` skipped. `pytest` could not be verified locally (not installed in `.venv` or Python 3.11).
- **Known Bugs / Unresolved Review Findings (Low, non-blocking):**
  - `F-07`: `notebooks/03_label_analysis.ipynb` still has positional `itertuples()` (`row._4`/`row._3`), Windows output paths, and stale saved output (`PASSED` instead of `PASSED_WITH_WARNINGS` for `46` conflicting-label groups).
  - `F-08`: `tests/test_phase03.py` lacks automated tests for `scripts/run_phase03.py --no-save` and `load_phase03_splits()` `FileNotFoundError`.
  - `F-09`: Full-dataset Phase 03 pipeline peaks at ~1.55 GB RSS (`26.70s` runtime).
- **Environment Debt:** Local `.venv` is missing `scikit-learn`, `pyarrow`, `matplotlib`, `seaborn`, and `pytest` (needs `pip install -r requirements-dev.txt`).
- **Missing Tests:** `test_preprocessing.py`, `test_models.py`, `test_pipeline.py` (all 0 B, pending Phases 04–10).

---

## 7. Integration Status

- **Phase 01 → 02 → 03 Chain (Verified):** `loader.py` (pinned HF SHA `21a29ac8...`) → `validation.py` (`PASSED_WITH_WARNINGS`) → `labeling.py` (3-class `sentiment`/`label`, `Score` preserved) → `splitting.py` (`397,918` train / `85,268` val / `85,268` test, `0` cross-split text/group leakage, `0.0006 pp` max class drift).
- **Ready for Phase 04:** `src/data/phase03_pipeline.py` (`load_phase03_splits()`) and `configs/data_config.yaml` are stable. Phase 04 must run `python scripts/run_phase03.py` once locally to materialize `DataSet/processed/{train,val,test}.parquet` (excluded from Git).

---

## 8. Next Steps

1. **Sync local `.venv`:** Run `pip install -r requirements-dev.txt` so `pytest` and all Phase 03/04 dependencies work in `.venv`.
2. **Generate local Phase 03 splits:** Run `python scripts/run_phase03.py` to populate `DataSet/processed/*.parquet`.
3. **Start Phase 04 (`feature/preprocessing`, Yasmin):** Branch/rebase from `develop` (`a8569ad`), consume `load_phase03_splits()`, implement `src/preprocessing/{cleaning,tokenizer,text_processor}.py`, `src/features/vectorizer.py`, `notebooks/04_data_preprocessing.ipynb`, and `tests/test_preprocessing.py`.
4. **Optional cleanup:** Re-execute `03_label_analysis.ipynb` to refresh its saved output status (`PASSED_WITH_WARNINGS`) and decide whether to commit or archive untracked review reports in `reports/reviews/`.
