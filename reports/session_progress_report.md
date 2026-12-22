# Session Progress Report — Amazon Reviews Sentiment Analysis

> **Living Document:** Updated at every step taken during the project execution workflow.  
> **Branch:** `main` | **Last Updated:** 2026-12-22 (UTC)  
> **Runtime Environment:** Google Colab Linux, **Tesla T4 (15,360 MiB VRAM)**, `2` vCPUs, `12 GiB` RAM, `113 GiB` free disk  
> **Software Stack:** Python `3.13.18`, PyTorch `2.14.1+cu130` (`cuda=True`), `transformers 5.24.1`, `safetensors 0.8.0`, `scikit-learn 1.6.1`, `pandas 2.2.3`, `numpy 2.4.6`, `pyarrow 23.0.1`

---

## 1. Current Overall Status

- **Phases 01–10:** **ALL COMPLETED**, executed, verified, documented, and archived on this runtime.
- **Master Showcase Notebook:** [`notebooks/master_project_showcase.ipynb`](../notebooks/master_project_showcase.ipynb) executed end-to-end (`11/11` code cells, `0` errors, **`33` embedded PNG figures**, live final model inference).
- **Automated Test Suite:** **`95 passed, 0 failed, 0 skipped`** (`pytest -q`, `85.78s`, `1` minor sklearn synthetic-split warning).
- **Final Selected Model (`full_dataset`):** **`LinearSVC` (`linear_svc__tuned`)** — `Val Macro-F1 = 0.7117`, `Val Accuracy = 0.8818`, **`Final Test Macro-F1 = 0.7105`**, **`Final Test Accuracy = 0.8784`** (`n = 85,268`, evaluated once after selection froze).
  - Best Deep Learning (`full_dataset`): **`BiGRU`** — `Val Macro-F1 = 0.7046`, `Test Macro-F1 = 0.7013` (**Neutral F1: `0.4321` val / `0.4317` test**; `ECE = 0.0272`).
  - Best Transformer (`controlled_sample` `50K/10K/10K`): **`p07_distilbert_baseline`** — `Val Macro-F1 = 0.6995`, `Test Macro-F1 = 0.7148` (`Acc = 0.8944`).
  - Best Fine-Tuned Transformer (`50K/10K/10K`): **`p08_exp3_full_cosine_weighted`** — `Val Macro-F1 = 0.6892`, **Neutral F1 `0.4079`**, `Test Macro-F1 = 0.6971`.

---

## 2. Chronological Session Log

| Step | Action / Deliverable | Commit | Outcome / Key Notes |
| ---: | --- | --- | --- |
| 1 | **Git & Workspace Setup** | — | Configured global git identity (`AhmedAminz`, `ahmedamin2017005@gmail.com`, `init.defaultBranch = main`) and cloned `Kha1edAyman/NLP-Academic-Project-` into `/content/NLP-Academic-Project-`. |
| 2 | **Initial Repo Inspection & Baseline Audit** | — | Audited repo structure, branches (`origin/main` vs `origin/develop` divergence), notebooks, configs, GPU (`Tesla T4`), packages, and missing gitignored datasets/checkpoints. |
| 3 | **Provisional Best-Model Documentation Update** | `c4f57e2` | Created `reports/current_model_comparison.md` and `reports/metrics/current_best_model_summary.json`; updated `README.md`, `docs/phase05_traditional_ml.md`, `docs/phase06_deep_learning.md`, `reports/phase05_completion_report.md`, and `reports/phase06_completion_report.md`. Flagged discrepancy between unverified L4 TextCNN numbers (`0.6655`) and committed MPS artifact (`0.6485`). |
| 4 | **Master Prompt Read-Only Audit & Problem List** | — | Audited Phase 07–10 code/configs/notebooks against the master prompt. Ran baseline test suite (`94` passed, `0` failed, `1` skipped due to missing Phase 04 disk artifacts). Listed all blockers/discrepancies prior to execution. |
| 5 | **Phase 03 Regeneration (`run_phase03.py`)** | *(zero diff)* | Downloaded pinned HF dataset (`nadammdouh/amazon-reviews-dataset`, rev `21a29ac8...`, SHA-256 verified) and regenerated `DataSet/processed/{train,val,test,labeled_reviews}.parquet` (`397,918 / 85,268 / 85,268`; `0` leakage; `PASSED_WITH_WARNINGS` for 46 conflicting-label groups kept intact). |
| 6 | **Phase 04 Regeneration (`run_phase04.py`)** | `899edd4` | Regenerated cleaned Parquets, `100K` sparse CSR `float32` TF-IDF matrices, labels, and vectorizer (`0` leaked terms). Tiny `~0.0001%` `nnz` tie-break diff (`45,482,614 -> 45,482,562` train) committed. |
| 7 | **Archive Original Phase 06 MPS Baseline** | `5327b8d` | Preserved original 3-epoch Apple Silicon MPS metrics and 5 figures under `reports/experiments/phase06_mps_baseline/`. |
| 8 | **Tune Phase 06 Config for Tesla T4 CUDA** | `aed7574` | Updated `configs/deep_learning_config.yaml`: `epochs: 8`, `eval_batch_size: 1024`, **`bigru: enabled: true`** (with `early_stopping_patience: 2`). |
| 9 | **Archive Original Phase 05 Reference** | `14c8ed5` | Preserved original full-grid Phase 05 metrics and 4 figures under `reports/experiments/phase05_original_reference/`. |
| 10 | **Tune Phase 05 Config for 2-vCPU Colab** | `eab1e55` | First Phase 05 run stalled >6 min on `logistic_regression` `class_weight="balanced"` (`saga`). Dropped `"balanced"` from `logistic_regression.param_grid` in `configs/model_config.yaml` (previously non-converging and lost to unweighted `C=2.0`); `linear_svc` grid left untouched. |
| 11 | **Phase 05 Execution (`run_phase05.py`)** | `a198fe5` | Regenerated all Phase 05 metrics, figures, and local artifacts (`best_traditional_ml_model.joblib`, metadata, config, val predictions) in `1492.57s` (peak RSS `865.3 MB`, `test_set_touched = False`). Winner: `linear_svc__tuned` (`Val Macro-F1 = 0.7117`, `Val Acc = 0.8818`). |
| 12 | **Phase 06 T4 CUDA Execution (`run_phase06.py`)** | `cea15b0` | Trained all 3 full-dataset architectures (`embedding_avg_mlp`, `text_cnn`, **`bigru`**) on Tesla T4 CUDA in `1232.82s`. **`BiGRU` won decisively** (`Val Macro-F1 = 0.7046`, `Val Acc = 0.8616`, best epoch `7/8`, `Test Macro-F1 = 0.7013`, `Test Acc = 0.8564`, `Neutral F1 = 0.4317`). Saved `reports/models/phase06/best_dl_model.pt` (`12 MB`) and companion artifacts. |
| 13 | **Phase 06 Reloaded Inference Smoke Test** | — | Verified `run_phase06.py --predict-text` on CPU against saved `BiGRU`: Positive → `Positive` (`0.9911`), Negative → `Negative` (`0.9997`), Neutral → `Neutral` (`0.9899`). |
| 14 | **Update Cross-Phase Comparison & Status Docs** | `62a46f6` | Updated `reports/current_model_comparison.md`, `reports/metrics/current_best_model_summary.json`, `README.md`, `docs/phase06_deep_learning.md`, and `reports/phase06_completion_report.md` with verified Phase 05 + T4 Phase 06 results; verified programmatically (`ALL CONSISTENCY CHECKS PASSED`). |
| 15 | **Full Regression Test Suite** | — | `python3 -m unittest discover -s tests -v` → **`Ran 95 tests in 82.491s — OK`** (`0` failed, `0` skipped — Phase 04 disk compatibility test now executes and passes). |
| 16 | **Create Living Session Report & Commit** | `b6677ed` | Created `reports/session_progress_report.md` to track every session step continuously going forward. |
| 17 | **GitHub CLI Auth & Push to `origin/main`** | `768559e` | Authenticated GitHub CLI as `AhmedAminz` via device flow, configured `gh auth setup-git`, and pushed all session commits to `origin/main`. |
| 18 | **Tune Phase 07–08 Config for Tesla T4 CUDA** | `d8c3896` | Benchmarked `distilbert-base-uncased` on T4 (`fp16` AMP, `bs=64`, `L=128`: `147.6 ms/step`, `2.59 GB` VRAM, worst-case full 398K epoch `15.3 min`). Tuned `configs/transformer_config.yaml` to `use_amp: true`, `batch_size: 64`, `eval_batch_size: 256`, and matched `50K / 10K / 10K` stratified splits across Phases 07 & 08 for high-signal apple-to-apple T4 training. |
| 19 | **Phase 07 DistilBERT Baseline (`run_phase07.py`)** | `4cb9d45` | Trained unweighted `distilbert-base-uncased` (`50K/10K/10K`, `fp16` AMP, 2 epochs, `374.79s` train / `421.74s` total). Best epoch 2/2: `Val Macro-F1 = 0.6995`, `Val Acc = 0.8877`, `Neg 0.7579 / Neu 0.3895 / Pos 0.9510`. Held-out test (`10K`): `Test Macro-F1 = 0.7148`, `Test Acc = 0.8944`. Added `phase07_epoch_history.csv`, `docs/phase07_distilbert_baseline.md`, and saved local checkpoint (`257 MB`). CLI smoke test passed (`Pos 0.9983 / Neg 0.9847 / Neu 0.7125`). |
| 20 | **Phase 08 Transformer Fine-Tuning (`run_phase08.py`)** | *(committed)* | Trained 3 class-weighted cosine strategies on matched `50K/10K/10K` T4 `fp16` AMP split: `exp1_frozen_encoder` (`0.6169`), `exp2_partial_top2_weighted` (`0.6779`), `exp3_full_cosine_weighted` (`0.6892`, **Neu `0.4079`**, `Test 0.6971 / Acc 0.8381`). Smoke test passed (`Pos 0.9911 / Neu 0.9165`). |
| 21 | **Phase 09 Comprehensive Error Analysis (`run_phase09.py`)** | *(committed)* | Analyzed all 4 families (`LinearSVC`, `BiGRU`, `P07`, `P08`) on aligned IDs (`10,000` shared). Confirmed `Neutral` hardest everywhere; class-weighting flips `Neu->Pos` to `Pos->Neu`; ECE `< 0.05` across all softmax models (`BiGRU 0.0272` best); `78.03%` unanimous, `75.14%` all-correct, `4.30%` all-wrong. Generated 5 figures + PII-free CSV. |
| 22 | **Phase 10 Final Selection, Test Eval & Final Report (`evaluate_model.py`)** | `000d228` | Selected **`linear_svc__tuned`** strictly on `val_f1_macro` (`full_dataset` scope). Single final held-out test (`85,268`): **`Test Macro-F1 = 0.7105`, `Weighted-F1 = 0.8786`, `Acc = 0.8784`**. Reloaded `UnifiedSentimentPredictor` smoke test passed. Mirrored `final_model_manifest.json` to `reports/metrics/`. Wrote `docs/phase08–10_*.md`, `reports/final_project_report.md`, and updated `README.md`. |
| 23 | **Master Showcase Notebook & Final QA** | `fc1f506` | Built & executed `notebooks/master_project_showcase.ipynb` (`23` cells, `11/11` code cells executed, `0` errors, `0` missing figures, `33` embedded PNGs, `5.1 MB`, live `UnifiedSentimentPredictor` demo). Updated `current_best_model_summary.json` to `FINALIZED`. Final `pytest -q`: **`95 passed, 1 warning in 85.78s`**. Pushed to `origin/main`. |
| 24 | **Backup Checkpoints to GitHub Release** | *(this commit)* | Packaged all gitignored trained checkpoints (`Phase 05 LinearSVC`, `Phase 06 BiGRU`, `Phase 07 DistilBERT`, `Phase 08 DistilBERT`, `Phase 10 final_selected`) into `nlp_checkpoints_v1.0.tar.gz` (`487 MB`, SHA-256 `450126e9a6d95e367b3898c8f44dad1c8b94cd993bef01502696245ec416c677`) and uploaded to GitHub Release `v1.0-checkpoints`. Documented restore instructions in `README.md`. |

---

## 3. Verified Full-Dataset Model Summary (`397,918` Train / `85,268` Val)

| Rank | Phase | Model / Run ID | Device | Best Epoch | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Neg / Neu / Pos Val F1 | Test *(reporting only)* | Train Time |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| **1** | Phase 05 | **`linear_svc__tuned`** *(Current Best / Best Trad. ML)* | CPU | — | **0.7117** | **0.8809** | **0.8818** | **0.7633** / 0.4254 / **0.9465** | Not evaluated (`test_set_touched = False`) | `81.00s` |
| **2** | Phase 06 | **`bigru`** *(Best Deep Learning)* | T4 CUDA | 7 / 8 | **0.7046** | 0.8707 | 0.8616 | 0.7457 / **0.4321** / 0.9360 | `0.7013` Macro-F1 / `0.8564` Acc (`Neu 0.4317`) | `840.20s` |
| 3 | Phase 05 | `logistic_regression__tuned` | CPU | — | 0.6892 | 0.8759 | **0.8871** | 0.7625 / 0.3586 / 0.9465 | — | `38.66s` |
| 4 | Phase 05 | `logistic_regression__default` | CPU | — | 0.6826 | 0.8738 | 0.8869 | 0.7598 / 0.3422 / 0.9459 | — | `39.02s` |
| 5 | Phase 05 | `linear_svc__default` | CPU | — | 0.6753 | 0.8708 | 0.8818 | 0.7498 / 0.3311 / 0.9450 | — | `136.64s` |
| 6 | Phase 05 | `complement_nb__tuned` | CPU | — | 0.6653 | 0.8523 | 0.8459 | 0.7177 / 0.3532 / 0.9251 | — | `0.41s` |
| 7 | Phase 06 | `text_cnn` *(early stopped)* | T4 CUDA | 5 / 7 | 0.6630 | 0.8402 | 0.8218 | 0.7012 / 0.3775 / 0.9103 | — | `215.29s` |
| 8 | Phase 05 | `multinomial_nb__tuned` | CPU | — | 0.6585 | 0.8417 | 0.8283 | 0.7015 / 0.3600 / 0.9140 | — | `0.41s` |
| 9 | Phase 06 | `embedding_avg_mlp` | T4 CUDA | 7 / 8 | 0.6462 | 0.8310 | 0.8149 | 0.6820 / 0.3521 / 0.9046 | — | `109.42s` |
| 10 | Phase 05 | `complement_nb__default` | CPU | — | 0.6297 | 0.8436 | 0.8463 | 0.6901 / 0.2720 / 0.9269 | — | `0.76s` |
| 11 | Phase 05 | `multinomial_nb__default` | CPU | — | 0.5495 | 0.8179 | 0.8526 | 0.6498 / 0.0787 / 0.9200 | — | `0.59s` |
| 12 | Phase 05 | `dummy_most_frequent__baseline` | CPU | — | 0.2923 | 0.6845 | 0.7807 | 0.0000 / 0.0000 / 0.8768 | — | `0.02s` |

- **Verified Cross-Phase Agreement (`linear_svc__tuned` vs. `bigru`):** `76,487 / 85,268` (**`89.70%`** agreement, `8,781` disagreements).
- **Notable Highlight:** `BiGRU` achieved the highest minority **Neutral** F1 so far (`0.4321` val / `0.4317` test vs. `LinearSVC` `0.4254` val).

---

## 4. Local-Only (Gitignored) Artifacts Generated This Session

Google Drive is **not mounted** (`/content/drive` is empty), so these regenerated artifacts reside only on the ephemeral Colab runtime disk:

- `DataSet/raw/` & `DataSet/processed/` (Phase 03 splits) & `DataSet/processed/phase04/` (Phase 04 cleaned Parquets, CSR TF-IDF matrices, labels, vectorizer) — `~989 MB` total.
- `reports/models/best_traditional_ml_model.joblib`, `best_model_metadata.json`, `best_model_config.json`, `best_model_val_predictions.npy` (`~2.9 MB`).
- `reports/models/phase06/best_dl_model.pt` (`bigru`, `12 MB`), `dl_vocabulary.json`, `best_dl_metadata.json`, `best_dl_config.json`, `best_dl_{val,test}_{predictions,probabilities}.npy`, `{val,test}_ids.npy` (`~17 MB`).

---

## 5. Remaining Optional Improvements

All core project phases (01–10), reports, docs, manifest, and the executed master showcase notebook are **complete**:
- **Optional future work:** Full `398K`-row Transformer fine-tuning (on an L4/A100 GPU) with moderated class weights or threshold tuning rather than raw inverse-frequency weights.
- **Note on local artifacts:** Phases 07 & 08 checkpoints (`reports/models/phase07/checkpoint/` `257 MB`, `reports/models/phase08/checkpoint/` `257 MB`) are also gitignored and reside locally on this Colab runtime disk.
