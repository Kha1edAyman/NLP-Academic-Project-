# Current Cross-Phase Model Comparison Report

**Status:** **PROVISIONAL** (pending Phases 07–08 Transformer experiments)  
**Primary Selection Metric:** Validation Macro-F1 (`val_f1_macro`) on the full `85,268`-row validation split  
**Test-Set Policy:** Held-out test metrics are strictly **never** used for model selection (`test_used_for_selection = False`)  
**Machine-Readable Summary:** [`reports/metrics/current_best_model_summary.json`](metrics/current_best_model_summary.json)

---

## 1. Formal Current Model Designations

| Category | Model | Phase | Data Scope | Val Macro-F1 | Val Accuracy |
| --- | --- | --- | --- | ---: | ---: |
| **Best Traditional ML Model** | **Linear SVM (`linear_svc__tuned`)** | Phase 05 | Full (`397,918` train / `85,268` val) | **0.7119** (`0.711856`) | **0.8818** (`0.881820`) |
| **Best Deep Learning Model** | **Multi-Scale TextCNN (`text_cnn`)** | Phase 06 | Full (`397,918` train / `85,268` val) | **0.6485** (`0.648459`) | **0.7960** (`0.795961`) |
| **Current Overall Best Model** | **Linear SVM (`linear_svc__tuned`)** | Phase 05 | Full (`397,918` train / `85,268` val) | **0.7119** (`0.711856`) | **0.8818** (`0.881820`) |

> **Provisional Selection Notice:** `linear_svc__tuned` (`C=0.1, class_weight="balanced"`, LIBLINEAR squared-hinge solver on `100,000` unigram+bigram TF-IDF features) is formally recognized as the **Current Overall Best Model** based strictly on Validation Macro-F1. This designation remains **provisional** until Phases 07–08 (Pretrained Transformer experiments) are executed and evaluated on the same full split.
>
> `LinearSVC` was **not** modified, retrained, or trained for additional epochs (it is a convex linear margin solver fitted once per hyperparameter configuration in Phase 05, not an epoch-based neural network), and its Phase 05 execution left the held-out test set untouched (`test_set_touched = False`).

---

## 2. Head-to-Head Comparison: Current Best (`LinearSVC`) vs. Best Deep Learning (`Multi-Scale TextCNN`)

Verified directly against [`phase05_model_comparison.csv`](metrics/phase05_model_comparison.csv), [`phase06_deep_learning_summary.json`](metrics/phase06_deep_learning_summary.json), [`phase06_model_comparison.csv`](metrics/phase06_model_comparison.csv), and [`phase06_vs_phase05_comparison.json`](metrics/phase06_vs_phase05_comparison.json) (`status = "VERIFIED"`, `fair_comparison_verified = True`, `alignment_issues = []`, identical `85,268`-row validation split):

| Metric | LinearSVC (`linear_svc__tuned`, Phase 05) | Multi-Scale TextCNN (`text_cnn`, Phase 06) | Delta (`TextCNN − LinearSVC`) |
| --- | ---: | ---: | ---: |
| **Validation Macro-F1 (Selection Metric)** | **0.7119** (`0.711856`) | 0.6485 (`0.648459`) | **−0.0634** (`−0.063397`) |
| Validation Weighted-F1 | **0.8810** (`0.881011`) | 0.8237 (`0.823732`) | −0.0573 (`−0.057279`) |
| **Validation Accuracy** | **0.8818** (`0.881820`) | 0.7960 (`0.795961`) | **−0.0859** (`−0.085859`) |
| Validation Negative F1 | **0.7634** (`0.763373`) | 0.6858 (`0.685833`) | −0.0775 (`−0.077540`) |
| Validation Neutral F1 | **0.4257** (`0.425687`) | 0.3664 (`0.366374`) | −0.0593 (`−0.059313`) |
| Validation Positive F1 | **0.9465** (`0.946509`) | 0.8932 (`0.893171`) | −0.0533 (`−0.053338`) |
| Held-Out Test Macro-F1 *(reporting only)* | *Not evaluated (`test_set_touched = False`)* | 0.6452 (`0.645241`) | — |
| Held-Out Test Weighted-F1 *(reporting only)* | *Not evaluated* | 0.8206 (`0.820560`) | — |
| Held-Out Test Accuracy *(reporting only)* | *Not evaluated* | 0.7922 (`0.792196`) | — |
| Training Time (s) | **23.67s** (CPU) | 312.19s (Apple Silicon MPS, 3 epochs) | +288.52s |
| Validation Prediction Agreement | `71,212 / 85,268` (**83.52%**; `14,056` disagreements) | — | — |

### Key Evidence Supporting `LinearSVC` Selection
1. **Superior primary metric:** `LinearSVC` leads `Multi-Scale TextCNN` by **`+0.0634` Validation Macro-F1** (`+0.063397`) and **`+0.0859` Validation Accuracy** (`+0.085859`) on the exact same `85,268` validation rows.
2. **Stronger across every sentiment class:** `LinearSVC` outperforms `TextCNN` on Negative (`+0.0775` F1), Neutral (`+0.0593` F1), and Positive (`+0.0533` F1). Neutral remains the hardest class for all models.
3. **Substantially higher compute efficiency:** `LinearSVC` trains in `23.67s` on CPU vs. `312.19s` on MPS for `TextCNN` (~13.2× faster).
4. **No test-set leakage:** Selection relies exclusively on Validation Macro-F1; `TextCNN`'s held-out test metrics (`0.6452` Macro-F1, `0.7922` Accuracy) are preserved strictly for reporting.

---

## 3. Full-Dataset Validation Ranking (`397,918` Train / `85,268` Validation)

Ranked strictly by **Validation Macro-F1** across all comparable full-dataset runs in Phases 05 and 06:

| Rank | Phase | Model / Run ID | Device | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Neg F1 | Neu F1 | Pos F1 | Train Time (s) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | Phase 05 | **`linear_svc__tuned`** *(C=0.1, balanced)* | CPU | **0.7119** | **0.8810** | 0.8818 | **0.7634** | **0.4257** | 0.9465 | 23.67 |
| 2 | Phase 05 | `logistic_regression__tuned` *(C=2.0, saga)* | CPU | 0.6892 | 0.8759 | **0.8870** | 0.7625 | 0.3586 | **0.9465** | 8.68 |
| 3 | Phase 05 | `logistic_regression__default` *(C=1.0, saga)* | CPU | 0.6826 | 0.8737 | 0.8868 | 0.7598 | 0.3421 | 0.9458 | 8.25 |
| 4 | Phase 05 | `linear_svc__default` *(C=1.0)* | CPU | 0.6755 | 0.8709 | 0.8820 | 0.7500 | 0.3315 | 0.9450 | 39.64 |
| 5 | Phase 05 | `complement_nb__tuned` *(alpha=0.5, norm=True)* | CPU | 0.6650 | 0.8522 | 0.8459 | 0.7173 | 0.3525 | 0.9251 | 0.12 |
| 6 | Phase 05 | `multinomial_nb__tuned` *(alpha=1.0, fit_prior=False)* | CPU | 0.6584 | 0.8417 | 0.8283 | 0.7014 | 0.3600 | 0.9139 | 0.12 |
| **7** | Phase 06 | **`text_cnn`** *(3 epochs, Best DL Model)* | MPS | **0.6485** | 0.8237 | 0.7960 | 0.6858 | 0.3664 | 0.8932 | 312.19 |
| 8 | Phase 05 | `complement_nb__default` *(alpha=1.0, norm=False)* | CPU | 0.6296 | 0.8436 | 0.8462 | 0.6901 | 0.2719 | 0.9269 | 0.12 |
| 9 | Phase 06 | `embedding_avg_mlp` *(3 epochs)* | MPS | 0.6045 | 0.7772 | 0.7318 | 0.6596 | 0.3102 | 0.8438 | 180.66 |
| 10 | Phase 05 | `multinomial_nb__default` *(alpha=1.0, fit_prior=True)* | CPU | 0.5495 | 0.8179 | 0.8526 | 0.6498 | 0.0787 | 0.9200 | 0.23 |
| 11 | Phase 05 | `dummy_most_frequent__baseline` | CPU | 0.2923 | 0.6845 | 0.7807 | 0.0000 | 0.0000 | 0.8768 | 0.04 |

---

## 4. Non-Equivalent Controlled Experiments (Excluded from Full-Dataset Ranking)

These runs used subsampled training sets and are preserved separately for scientific transparency (direct ranking against `397,918`-row runs is invalid):

| Experiment | Model | Train / Val / Test Scope | Device | Best Epoch | Val Macro-F1 | Val Accuracy | Test Macro-F1 *(reporting only)* | Test Accuracy *(reporting only)* |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Phase 06 Extended 30K CPU | `bigru` | `30,000` / `85,268` / `85,268` | CPU | 7 / 8 | 0.6183 (`0.618316`) | 0.7896 (`0.789640`) | 0.6077 (`0.607742`) | 0.7806 (`0.780562`) |
| Phase 06 Initial 30K CPU | `bigru` | `30,000` / `85,268` / `85,268` | CPU | 5 / 5 | 0.5921 (`0.592068`) | 0.7564 (`0.756427`) | 0.5863 (`0.586317`) | 0.7506 (`0.750563`) |
| Historical 12K CPU Run | `text_cnn` | `8,399` / `1,801` / `1,800` | CPU | — | 0.5575 | 0.7351 | 0.5653 | 0.7428 |
| Historical 12K CPU Run | `bigru` | `8,399` / `1,801` / `1,800` | CPU | — | 0.5502 | 0.7413 | — | — |
| Historical 12K CPU Run | `embedding_avg_mlp` | `8,399` / `1,801` / `1,800` | CPU | — | 0.4562 | 0.6313 | — | — |

---

## 5. Metric Discrepancies & Missing Artifacts Audit

1. **TextCNN Metric Discrepancy Noted (No Fabrication):**  
   The task request cited Multi-Scale TextCNN values of `Val Macro-F1 = 0.6655`, `Val Accuracy = 0.8174`, `Test Macro-F1 = 0.6600`, and `Test Accuracy = 0.8130`. Those numbers **do not appear anywhere in the repository or Git history**. All committed Phase 06 artifacts (`phase06_deep_learning_summary.json`, `phase06_model_comparison.csv`, `phase06_vs_phase05_comparison.json`, `notebooks/06_deep_learning.ipynb`, `docs/phase06_deep_learning.md`, and `reports/phase06_completion_report.md`) record `Val Macro-F1 = 0.6485`, `Val Accuracy = 0.7960`, `Test Macro-F1 = 0.6452`, and `Test Accuracy = 0.7922` (3-epoch MPS run on `2026-12-20`). To maintain strict consistency with actual experiment artifacts, all reports in this repository use the verified artifact values. Under either set of values, `LinearSVC` (`0.7119` Val Macro-F1) remains the clear leader.
2. **Missing Local Binary Artifacts (Gitignored):**
   - `reports/models/best_traditional_ml_model.joblib`, `best_model_metadata.json`, `best_model_config.json`, `best_model_val_predictions.npy` (Phase 05) are not committed / not present locally.
   - `reports/models/phase06/best_dl_model.pt` and accompanying Phase 06 full-dataset checkpoint files are not committed / not present locally.
   - `DataSet/raw/` and `DataSet/processed/` (Phases 03–04 splits and TF-IDF matrices) are gitignored and not present locally.
3. **Unexecuted Future Phases:**
   - **Phases 07–08 (Transformers)** have source code, configs, scripts, and tests, but no executed benchmark metrics (`reports/metrics/phase07_*`, `reports/metrics/phase08_*`) exist yet.
   - **Phases 09–10 (Error Analysis & Final Model Selection)** depend on executing Phases 07–08 and materializing reloadable model checkpoints.
4. **Full-Dataset BiGRU Gap:** `bigru` was disabled (`enabled: false`) in the full-dataset MPS run (`configs/deep_learning_config.yaml`) and has only been evaluated on the 30K CPU and 12K CPU controlled samples.
