# Current Cross-Phase Model Comparison Report

**Status:** **PROVISIONAL** (pending Phases 07–08 Transformer experiments)  
**Primary Selection Metric:** Validation Macro-F1 (`val_f1_macro`) on the full `85,268`-row validation split  
**Test-Set Policy:** Held-out test metrics are strictly **never** used for model selection (`test_used_for_selection = False`)  
**Machine-Readable Summary:** [`reports/metrics/current_best_model_summary.json`](metrics/current_best_model_summary.json)

---

## 1. Formal Current Model Designations

| Category | Model | Phase | Runtime / Scope | Val Macro-F1 | Val Accuracy |
| --- | --- | --- | --- | ---: | ---: |
| **Best Traditional ML Model** | **Linear SVM (`linear_svc__tuned`)** | Phase 05 | Full (`397,918` train / `85,268` val, CPU) | **0.7117** (`0.711730`) | **0.8818** (`0.881761`) |
| **Best Deep Learning Model** | **Bidirectional GRU (`bigru`)** | Phase 06 | Full (`397,918` train / `85,268` val, Tesla T4 CUDA) | **0.7046** (`0.704602`) | **0.8616** (`0.861589`) |
| **Current Overall Best Model** | **Linear SVM (`linear_svc__tuned`)** | Phase 05 | Full (`397,918` train / `85,268` val, CPU) | **0.7117** (`0.711730`) | **0.8818** (`0.881761`) |

> **Provisional Selection Notice:** `linear_svc__tuned` (`C=0.1, class_weight="balanced"`, LIBLINEAR solver on `100,000` unigram+bigram TF-IDF features) remains the **Current Overall Best Model** based strictly on Validation Macro-F1, leading the new full-dataset Tesla T4 CUDA `BiGRU` by **`+0.0071` Val Macro-F1** and **`+0.0202` Val Accuracy**. Selection remains **provisional** until Phases 07–08 (Transformer experiments) are executed on the full split.
>
> *Archived reference runs:* Original Phase 05 full-grid run (`linear_svc__tuned` `Val Macro-F1 = 0.711856`, `Val Accuracy = 0.881820`) is preserved in [`reports/experiments/phase05_original_reference/`](experiments/phase05_original_reference/). Original Phase 06 3-epoch Apple Silicon MPS run (`text_cnn` `Val Macro-F1 = 0.648459`, `Test Macro-F1 = 0.645241`) is preserved in [`reports/experiments/phase06_mps_baseline/`](experiments/phase06_mps_baseline/).

---

## 2. Head-to-Head Comparison: Current Best (`LinearSVC`) vs. Best Deep Learning (`BiGRU`, T4 CUDA)

Verified directly against [`phase05_model_comparison.csv`](metrics/phase05_model_comparison.csv), [`phase06_deep_learning_summary.json`](metrics/phase06_deep_learning_summary.json), [`phase06_model_comparison.csv`](metrics/phase06_model_comparison.csv), and [`phase06_vs_phase05_comparison.json`](metrics/phase06_vs_phase05_comparison.json) (`status = "VERIFIED"`, `fair_comparison_verified = True`, `alignment_issues = []`, identical `85,268`-row validation split):

| Metric | LinearSVC (`linear_svc__tuned`, Phase 05) | Bidirectional GRU (`bigru`, Phase 06 T4) | Delta (`BiGRU − LinearSVC`) |
| --- | ---: | ---: | ---: |
| **Validation Macro-F1 (Selection Metric)** | **0.7117** (`0.711730`) | 0.7046 (`0.704602`) | **−0.0071** (`−0.007128`) |
| Validation Weighted-F1 | **0.8809** (`0.880946`) | 0.8707 (`0.870721`) | −0.0102 (`−0.010225`) |
| **Validation Accuracy** | **0.8818** (`0.881761`) | 0.8616 (`0.861589`) | **−0.0202** (`−0.020172`) |
| Validation Negative F1 | **0.7633** (`0.763294`) | 0.7457 (`0.745711`) | −0.0176 (`−0.017583`) |
| **Validation Neutral F1** | 0.4254 (`0.425432`) | **0.4321** (`0.432121`) | **+0.0067** (`+0.006689`) |
| Validation Positive F1 | **0.9465** (`0.946465`) | 0.9360 (`0.935974`) | −0.0105 (`−0.010491`) |
| Held-Out Test Macro-F1 *(reporting only)* | *Not evaluated (`test_set_touched = False`)* | 0.7013 (`0.701299`) | — |
| Held-Out Test Weighted-F1 *(reporting only)* | *Not evaluated* | 0.8673 (`0.867336`) | — |
| Held-Out Test Accuracy *(reporting only)* | *Not evaluated* | 0.8564 (`0.856429`) | — |
| Held-Out Test Per-Class F1 *(reporting only)* | *Not evaluated* | Neg `0.7393` / Neu `0.4317` / Pos `0.9329` | — |
| Training Time (s) | **81.00s** (CPU) | 840.20s (Tesla T4 CUDA, 8 epochs, best=7) | +759.20s |
| Validation Prediction Agreement | `76,487 / 85,268` (**89.70%**; `8,781` disagreements) | — | — |

### Key Evidence Supporting `LinearSVC` Selection
1. **Superior primary metric:** `LinearSVC` leads `BiGRU` by `+0.0071` Validation Macro-F1, `+0.0102` Weighted-F1, and `+0.0202` Validation Accuracy on the exact same `85,268` validation rows.
2. **Stronger overall & majority/negative balance:** `LinearSVC` wins on Negative (`+0.0176`) and Positive (`+0.0105`), while `BiGRU` edges ahead on the minority **Neutral** class (`+0.0067`, `0.4321` vs. `0.4254`).
3. **10.4× faster training:** `81.00s` CPU vs. `840.20s` Tesla T4 CUDA.
4. **No test-set leakage:** Selection relies strictly on Validation Macro-F1; `BiGRU`'s held-out test metrics (`0.7013` Macro-F1, `0.8564` Accuracy) are preserved for reporting only.

---

## 3. Full-Dataset Validation Ranking (`397,918` Train / `85,268` Validation — Latest Verified Runs)

| Rank | Phase | Model / Run ID | Device | Best Epoch | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Neg F1 | Neu F1 | Pos F1 | Train Time (s) |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | Phase 05 | **`linear_svc__tuned`** *(C=0.1, balanced)* | CPU | — | **0.7117** | **0.8809** | 0.8818 | **0.7633** | 0.4254 | **0.9465** | 81.00 |
| **2** | Phase 06 | **`bigru`** *(Best DL Model)* | T4 CUDA | 7 / 8 | **0.7046** | 0.8707 | 0.8616 | 0.7457 | **0.4321** | 0.9360 | 840.20 |
| 3 | Phase 05 | `logistic_regression__tuned` *(C=2.0, saga)* | CPU | — | 0.6892 | 0.8759 | **0.8871** | 0.7625 | 0.3586 | 0.9465 | 38.66 |
| 4 | Phase 05 | `logistic_regression__default` *(C=1.0, saga)* | CPU | — | 0.6826 | 0.8738 | 0.8869 | 0.7598 | 0.3422 | 0.9459 | 39.02 |
| 5 | Phase 05 | `linear_svc__default` *(C=1.0)* | CPU | — | 0.6753 | 0.8708 | 0.8818 | 0.7498 | 0.3311 | 0.9450 | 136.64 |
| 6 | Phase 05 | `complement_nb__tuned` *(alpha=0.5, norm=True)* | CPU | — | 0.6653 | 0.8523 | 0.8459 | 0.7177 | 0.3532 | 0.9251 | 0.41 |
| 7 | Phase 06 | `text_cnn` *(early stopped)* | T4 CUDA | 5 / 7 | 0.6630 | 0.8402 | 0.8218 | 0.7012 | 0.3775 | 0.9103 | 215.29 |
| 8 | Phase 05 | `multinomial_nb__tuned` *(alpha=1.0, fit_prior=False)* | CPU | — | 0.6585 | 0.8417 | 0.8283 | 0.7015 | 0.3600 | 0.9140 | 0.41 |
| 9 | Phase 06 | `embedding_avg_mlp` | T4 CUDA | 7 / 8 | 0.6462 | 0.8310 | 0.8149 | 0.6820 | 0.3521 | 0.9046 | 109.42 |
| 10 | Phase 05 | `complement_nb__default` *(alpha=1.0, norm=False)* | CPU | — | 0.6297 | 0.8436 | 0.8463 | 0.6901 | 0.2720 | 0.9269 | 0.76 |
| 11 | Phase 05 | `multinomial_nb__default` *(alpha=1.0, fit_prior=True)* | CPU | — | 0.5495 | 0.8179 | 0.8526 | 0.6498 | 0.0787 | 0.9200 | 0.59 |
| 12 | Phase 05 | `dummy_most_frequent__baseline` | CPU | — | 0.2923 | 0.6845 | 0.7807 | 0.0000 | 0.0000 | 0.8768 | 0.02 |

---

## 4. Historical & Non-Equivalent Reference Runs

| Experiment | Model | Train / Val / Test Scope | Device | Val Macro-F1 | Val Accuracy | Test Macro-F1 *(reporting only)* | Test Accuracy *(reporting only)* |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Archived Phase 05 Original | `linear_svc__tuned` | `397,918` / `85,268` / `85,268` | CPU | 0.7119 (`0.711856`) | 0.8818 (`0.881820`) | — | — |
| Archived Phase 06 MPS (3 ep) | `text_cnn` | `397,918` / `85,268` / `85,268` | MPS | 0.6485 (`0.648459`) | 0.7960 (`0.795961`) | 0.6452 (`0.645241`) | 0.7922 (`0.792196`) |
| Archived Phase 06 MPS (3 ep) | `embedding_avg_mlp` | `397,918` / `85,268` / `85,268` | MPS | 0.6045 (`0.604536`) | 0.7318 (`0.731845`) | — | — |
| 30K CPU Extended (ep 7/8) | `bigru` | `30,000` / `85,268` / `85,268` | CPU | 0.6183 (`0.618316`) | 0.7896 (`0.789640`) | 0.6077 (`0.607742`) | 0.7806 (`0.780562`) |
| 30K CPU Initial (ep 5/5) | `bigru` | `30,000` / `85,268` / `85,268` | CPU | 0.5921 (`0.592068`) | 0.7564 (`0.756427`) | 0.5863 (`0.586317`) | 0.7506 (`0.750563`) |

---

## 5. Runtime Regeneration & Remaining Gaps

- **Regenerated & Present Locally (Gitignored):**
  - `DataSet/raw/` + `DataSet/processed/` (Phase 03) + `DataSet/processed/phase04/` (Phase 04)
  - `reports/models/best_traditional_ml_model.joblib` (+ metadata, config, val predictions)
  - `reports/models/phase06/best_dl_model.pt` (`bigru`, 12 MB, + vocab, metadata, config, val/test predictions & probs, IDs)
- **Unexecuted Future Phases (Untouched):** Phases 07–08 (Transformers), Phase 09 (Error Analysis), and Phase 10 (Final Selection & Manifest).
- **Note on Historical Discrepancy:** The unverified L4 TextCNN numbers (`0.6655 / 0.8174 / 0.6600 / 0.8130`) cited in an earlier prompt were never committed to this repo. On this Tesla T4 runtime, `text_cnn` achieved `Val Macro-F1 = 0.6630`, `Val Accuracy = 0.8218` (early stopped at epoch 5/7), and `bigru` surpassed it at **`Val Macro-F1 = 0.7046`**, **`Test Macro-F1 = 0.7013`**.
