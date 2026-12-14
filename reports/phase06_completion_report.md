# Phase 06 Completion Report — Deep Learning

**Project:** Amazon Reviews Sentiment Analysis (`NLP-Academic-Project-`)  
**Branch:** `feature/deep-learning` (based on `origin/develop` commit `c73eefd`, which includes merged Phase 05 PR #7)  
**Framework:** PyTorch (`2.13.0`, CPU execution in sandbox; `auto` supports `cuda -> mps -> cpu`)

---

## 1. Implemented Components & Files

| Category | File | Status |
|---|---|---|
| Configuration | `configs/deep_learning_config.yaml` | Added |
| Data Pipeline | `src/models/dl_data.py` | Added |
| Architectures | `src/models/dl_architectures.py` | Added |
| Training / Eval / Inference | `src/models/deep_learning.py` | Added |
| CLI | `scripts/run_phase06.py` | Added |
| Notebook | `notebooks/06_deep_learning.ipynb` | Added & Executed (`7/7` code cells) |
| Tests | `tests/test_deep_learning.py` | Added (`10/10` passed) |
| Documentation | `docs/phase06_deep_learning.md` | Added |
| Dependencies | `requirements.txt` | Updated (`+torch`) |
| Metrics | `reports/metrics/phase06_model_comparison.csv`, `phase06_deep_learning_summary.json`, `phase06_vs_phase05_comparison.json` | Generated from real controlled experiment |
| Figures | `reports/figures/06_*.png` (5 figures) | Generated from real controlled experiment |

Zero Phase 01–05 source modules or previous-phase reports were modified.

---

## 2. Actual Experiment Results (`limited_controlled_experiment`)

- **Dataset:** Deterministic `12,000`-review sample from `DataSet/raw/Amazon Customer Reviews.csv` processed through Phase 03 labeling + leakage-safe group splitting + Phase 04 text cleaning (`8,399` train / `1,801` val / `1,800` test; `0` ID overlaps, `0` group overlaps; `vocab_size = 10,045` fitted on train only; `max_seq_len = 128`; `5` epochs on CPU; total runtime `145.46s`; estimated tensor+embedding footprint `32.43 MB`).
- **Selected Model (Validation `f1_macro`):** `Multi-Scale TextCNN (1D-CNN)` (`text_cnn`)
  - Validation: `f1_macro = 0.5575`, `f1_weighted = 0.7564`, `accuracy = 0.7351` (`train_time = 54.48s`)
  - Test (evaluated once after selection): `f1_macro = 0.5653`, `f1_weighted = 0.7626`, `accuracy = 0.7428` (`Negative = 0.5168`, `Neutral = 0.3198`, `Positive = 0.8593`)
- **Other Models (Validation):**
  - `Bidirectional GRU (bigru)`: `f1_macro = 0.5502`, `f1_weighted = 0.7576`, `accuracy = 0.7413` (`train_time = 86.21s`)
  - `Embedding + Masked Mean/Max Pooling MLP (embedding_avg_mlp)`: `f1_macro = 0.4562`, `f1_weighted = 0.6660`, `accuracy = 0.6313` (`train_time = 2.60s`)

---

## 3. Phase 05 Integration & Limitations

- **Phase 05 Handover Verification:** Confirmed `origin/develop` (`c73eefd`) includes merged Phase 05 PR #7 (`dad81a8` + `e683bac`).
- **Phase 05 Artifact Comparison:** **`BLOCKED_MISSING_PHASE05_ARTIFACTS`** — `DataSet/processed/phase04/` and `reports/models/` / `reports/metrics/phase05_*` are not generated in this local workspace. No Phase 05 metrics were fabricated or substituted.
- **Known Limitations:**
  1. Full-dataset (`568,454`-row) training and full Phase 05 vs. Phase 06 comparison remain pending generation of `DataSet/processed/phase04/` and `reports/models/` via `scripts/run_phase03.py`, `scripts/run_phase04.py`, `scripts/run_phase05.py`, and `scripts/run_phase06.py`.
  2. Notebook execution ran in-process inside the sandbox (ZMQ TCP sockets are blocked in sandbox) and saved genuine execution counts, tables, and embedded PNG figures for all 7 code cells.
