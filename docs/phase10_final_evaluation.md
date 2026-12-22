# Phase 10 Documentation — Final Model Comparison, Selection & Unified Inference

- **Project:** Amazon Customer Reviews Sentiment Analysis (`NLP-Academic-Project-`)
- **Phase:** Phase 10 — Final Cross-Family Comparison, Validation-Based Selection & Held-Out Test Evaluation
- **Configuration:** [`configs/experiment_config.yaml`](../configs/experiment_config.yaml)
- **Source Modules:** [`src/pipeline/train.py`](../src/pipeline/train.py), [`src/pipeline/inference.py`](../src/pipeline/inference.py), [`src/pipeline/predict.py`](../src/pipeline/predict.py)
- **CLI Entrypoint:** [`scripts/evaluate_model.py`](../scripts/evaluate_model.py)
- **Notebook:** [`notebooks/10_final_model_comparison.ipynb`](../notebooks/10_final_model_comparison.ipynb)

---

## 1. Selection Policy & Scientific Controls

1. **Primary metric:** Validation Macro-F1 (`val_f1_macro`) strictly — **never** test metrics (`test_metrics_used_in_selection = False`).
2. **Scope separation:** With `prefer_full_dataset_scope = true`, models evaluated on the full authoritative split (`85,268` val rows) compete directly for final deployment, while `controlled_sample` Transformer runs (`50K / 10K / 10K`) are reported transparently as a separate scope without invalid cross-scope ranking.
3. **Single final held-out test evaluation:** Only after model selection froze was `linear_svc__tuned` evaluated **once** on the `85,268`-row held-out test set.

---

## 2. Final Selected Model

- **Winner:** **`Linear SVM (LinearSVC) (tuned)` (`linear_svc__tuned`)**, Phase 05 (`traditional_ml`, `full_dataset`)
- **Hyperparameters:** `C=0.1, class_weight="balanced", dual="auto", max_iter=2000, random_state=42` on `100,000` unigram+bigram CSR TF-IDF features.
- **Validation (`85,268` rows):** Macro-F1 **`0.7117`** (`0.711730`), Weighted-F1 **`0.8809`**, Accuracy **`0.8818`**
- **Final Held-Out Test (`85,268` rows, evaluated once):**
  - **Macro-F1:** **`0.7105`** (`0.710528`) | **Weighted-F1:** **`0.8786`** | **Accuracy:** **`0.8784`** (`predict_time = 0.085s`)
  - **Per-Class Test Breakdown:**
    - `Negative` (`12,305`): Precision `0.7450`, Recall `0.7705`, F1 **`0.7575`**
    - `Neutral` (`6,396`): Precision `0.4330`, Recall `0.4270`, F1 **`0.4300`**
    - `Positive` (`66,567`): Precision `0.9464`, Recall `0.9417`, F1 **`0.9441`**
  - **Confusion Matrix (rows=true, cols=pred `[Neg, Neu, Pos]`):** `[[9481, 1374, 1450], [1567, 2731, 2098], [1678, 2202, 62687]]`
- **Local Artifact SHA-256 (`reports/models/best_traditional_ml_model.joblib`):** `4c9579a45a5017c79bd6ad9a3194ad4e6c8518ddfe4fdaa6f6b91c6e3ab80344`

### Scope Leaders Summary
- **`full_dataset` leader (`85,268` val):** `linear_svc__tuned` (`Val Macro-F1 = 0.7117`, `Val Acc = 0.8818`), followed by `phase06_bigru` (`0.7046`, `Test = 0.7013`).
- **`controlled_sample` leader (`10,000` val, `50K` train):** `p07_distilbert_baseline` (`Val Macro-F1 = 0.6995`, `Val Acc = 0.8877`, `Test = 0.7148`).

---

## 3. Unified Manifest & Reloadable Inference

Both [`reports/models/final_selected/final_model_manifest.json`](../reports/models/final_selected/final_model_manifest.json) and its tracked mirror [`reports/metrics/final_model_manifest.json`](../reports/metrics/final_model_manifest.json) point to the final selected model, preprocessing contract, and metrics.

```python
from src.pipeline.inference import UnifiedSentimentPredictor

predictor = UnifiedSentimentPredictor.from_final_manifest(
    manifest_path="reports/metrics/final_model_manifest.json"
)
out = predictor.predict([
    "Delicious fresh coffee, rich flavor and fast delivery!",
    "Terrible stale taste and broken lid. Complete waste of money.",
    "It is okay, average flavor for the price, nothing special.",
])
```

**Verified smoke-test output (`scripts/evaluate_model.py`):**
- Positive → `Positive` (`class=2`, decision margin `1.847675`)
- Negative → `Negative` (`class=0`, decision margin `2.477104`)
- Neutral → `Neutral` (`class=1`, decision margin `2.434495`)

*(Note: `LinearSVC` returns uncalibrated decision margins, not probabilities.)*
