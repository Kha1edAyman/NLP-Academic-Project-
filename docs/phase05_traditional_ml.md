# Phase 05 Documentation — Traditional Machine Learning

- **Project:** Amazon Reviews Sentiment Analysis
- **Phase:** Phase 05 — Baseline & Traditional Machine Learning on Sparse TF-IDF Features
- **Configuration Source:** [`configs/model_config.yaml`](../configs/model_config.yaml)
- **Phase 04 Input Contract:** [`configs/data_config.yaml`](../configs/data_config.yaml) → `src.preprocessing.text_processor.load_phase04_tfidf_data()`
- **Source Modules:**
  - [`src/models/model_training.py`](../src/models/model_training.py)
  - [`src/models/model_selection.py`](../src/models/model_selection.py)
  - [`src/models/model_evaluation.py`](../src/models/model_evaluation.py)
  - [`src/models/traditional_ml.py`](../src/models/traditional_ml.py)
  - [`src/models/__init__.py`](../src/models/__init__.py)
  - [`src/models/traditional.py`](../src/models/traditional.py) (compatibility re-export facade)
- **CLI Entrypoint:** [`scripts/run_phase05.py`](../scripts/run_phase05.py)
- **Notebook:** [`notebooks/05_traditional_machine_learning.ipynb`](../notebooks/05_traditional_machine_learning.ipynb)
- **Automated Tests:** [`tests/test_traditional_ml.py`](../tests/test_traditional_ml.py)

---

## 1. Architecture & Anti-Leakage Design

Phase 05 consumes the persisted Phase 04 sparse CSR TF-IDF matrices (`X_train`, `X_val`, `X_test`), aligned `int64` label arrays (`y_train`, `y_val`, `y_test`), and the training-fitted `TfidfVectorizer` read-only via `load_phase04_tfidf_data()`. No raw CSV is reloaded, no Phase 03 split or Phase 04 matrix is modified (verified via pre/post SHA-256 checksums), and the Phase 04 vectorizer is never refitted.

```text
Phase 04 Persisted Artifacts (READ-ONLY, SHA-256 verified)
  X_train/X_val/X_test (CSR float32, 100,000 features) + y_* (int64) + tfidf_vectorizer.joblib
        │
        ▼
[1] Data & Label Validation (src/models/model_training.py)
        │  - Preserves CSR sparse representation (rejects dense arrays)
        │  - Verifies shapes, vocab alignment, finiteness, non-negativity, valid classes {0,1,2}
        │  - Verifies split separation (no aliasing or duplicate splits)
        ▼
[2] Reference Baseline & Default Traditional ML (src/models/model_training.py)
        │  - Fits strictly on (X_train, y_train)
        │  - Evaluates strictly on (X_val, y_val); captures & logs all ConvergenceWarnings
        │  - Models: DummyClassifier, MultinomialNB, ComplementNB, LogisticRegression, LinearSVC
        ▼
[3] Controlled Hyperparameter Tuning & Selection (src/models/model_selection.py)
        │  - Validation-based search (or train-only StratifiedKFold GridSearchCV)
        │  - Primary metric: Validation Macro-F1 (f1_macro) with deterministic tie-breakers
        │  - Releases non-winning candidate estimators immediately to minimize peak RAM
        │  - (X_test, y_test) structurally absent from all training/tuning/selection functions
        ▼
[4] Evaluation, Error Analysis & Visualization (src/models/model_evaluation.py)
        │  - Accuracy, Macro Precision/Recall/F1, Weighted F1, per-class F1, confusion matrices
        │  - Generates 4 publication-quality PNG figures under reports/figures/
        ▼
[5] Persistence & Reproducible Inference (src/models/traditional_ml.py)
           - Persists best model (joblib), metadata, config, val predictions -> reports/models/
           - Exposes TraditionalMLPredictor & load_phase05_artifacts() for Phase 06+
```

---

## 2. Algorithms & Theoretical Justification

The Phase 04 TF-IDF representation is high-dimensional (`100,000` unigrams + bigrams), extremely sparse (`~99.89%` zeros), non-negative, L2-normalized, and severely imbalanced (`78.07%` Positive, `14.43%` Negative, `7.50%` Neutral; `~10.41:1` imbalance ratio). The five evaluated classifiers were chosen specifically for these mathematical properties:

1. **Baseline — `DummyClassifier(strategy="most_frequent")`:** Always predicts the majority training class (`Positive`, label `2`). Establishes the empirical floor (`~78.07%` accuracy, `~0.2923` Macro-F1) proving that Accuracy alone cannot measure multiclass sentiment competence.
2. **Multinomial Naive Bayes (`MultinomialNB`):** Models non-negative TF-IDF feature weights via class-conditional multinomial log-likelihoods with additive smoothing (`alpha`). Training is linear in non-zero entries ($O(\text{nnz})$), providing a fast generative benchmark. Tuning `fit_prior=False` removes the `78%` Positive class-prior bias and directly tests whether uniform priors improve minority-class recall.
3. **Complement Naive Bayes (`ComplementNB`):** Specifically engineered for imbalanced text classification (Rennie et al., 2003). Instead of estimating word weights from class $c$ directly, it estimates weights from the *complement* of class $c$ (all documents not in $c$), reducing majority-class parameter skew with optional L1 weight normalization (`norm=True/False`).
4. **Logistic Regression (`LogisticRegression`):** Regularized multinomial linear model minimizing L2-penalized cross-entropy loss directly over sparse CSR matrices. Supports native calibrated probability estimates (`predict_proba`) and inverse-frequency class weighting (`class_weight="balanced"`).
5. **Linear Support Vector Machine (`LinearSVC`):** Maximum-margin L2-regularized squared-hinge linear classifier solved via LIBLINEAR. Linear SVMs are classic state-of-the-art traditional baselines for sparse high-dimensional bag-of-n-grams text classification because margin maximization naturally regularizes `100,000+` lexical features without dense kernel matrices. Note: `LinearSVC` exposes `decision_function` margins rather than `predict_proba`; our inference API preserves this distinction transparently without fabricating uncalibrated probabilities.

---

## 3. Training, Hyperparameter Tuning & Selection Strategy

- **Strict Data Partitioning:** All model fitting uses `(X_train, y_train)` (`397,918` rows) exclusively; all model comparison, hyperparameter tuning, and model selection use `(X_val, y_val)` (`85,268` rows) exclusively; `(X_test, y_test)` (`85,268` rows) is **never** used during Phase 05.
- **No Premature Refitting:** `training.refit_on_train_val` is enforced as `false` in Phase 05 so validation metrics remain unbiased and strictly comparable across phases. Refitting on `train + val` is documented as an optional separate finalization decision for Phase 08/final delivery.
- **Controlled Search & Computational Trade-offs:** On `397,918 × 100,000` sparse rows, a full multi-fold cross-validation sweep across all four model families multiplies compute by $K$ folds (`3×–5×`) and duplicates sparse matrices if parallelized (`n_jobs > 1`). Therefore, the default production strategy uses single-threaded (`n_jobs=1`) **validation-based controlled grid search** (`search_strategy: "validation"`), capped at `max_search_candidates_per_model: 12` per family, while also supporting train-only `StratifiedKFold` `GridSearchCV` (`search_strategy: "grid_cv"`) via YAML config. Non-winning candidate estimators are released immediately (`del` + `gc.collect()`) to keep peak RAM bounded.
- **Primary Selection Metric (`f1_macro`) & Tie-Breaking:**
  - **Why Macro-F1 over Accuracy & Weighted-F1:** Accuracy and Weighted-F1 weight classes by support (`78.07%` Positive), masking severe failures on the `7.50%` Neutral and `14.43%` Negative classes. **Macro-F1** averages per-class F1 equally across `Negative`, `Neutral`, and `Positive`, directly penalizing models that ignore minority sentiment classes.
  - **Deterministic Tie-Breakers:** (1) Validation `f1_macro` (desc) → (2) `f1_weighted` (desc) → (3) `accuracy` (desc) → (4) lexicographical `model_key` (asc) → (5) canonical hyperparameter JSON ordering (asc) → (6) lexicographical `run_id` (asc). Wall-clock `train_time_sec` is recorded for reporting only and never influences model selection.

---

## 4. Artifact Structure & Reproducible Usage

### Persisted Outputs
| Category | Path | Purpose |
|---|---|---|
| Selected Classifier | `reports/models/best_traditional_ml_model.joblib` | Compressed joblib-serialized winning estimator |
| Model Metadata | `reports/models/best_model_metadata.json` | Selection audit, validation metrics, error analysis, Phase 04 vectorizer SHA-256 |
| Model Configuration | `reports/models/best_model_config.json` | Selected hyperparameters + full Phase 05 config snapshot |
| Validation Predictions | `reports/models/best_model_val_predictions.npy` | `int64` validation predictions (`85,268` rows) for Phase 06 comparison |
| Comparison Table | `reports/metrics/phase05_model_comparison.csv` | Ranked validation metrics and runtimes for all runs |
| Pipeline Summary | `reports/metrics/phase05_traditional_ml_summary.json` | Machine-readable validation, tuning, selection, and memory summary |
| Tuning History | `reports/metrics/phase05_tuning_results.json` | Every attempted hyperparameter configuration and score |
| Classification Reports | `reports/metrics/phase05_classification_reports.json` | Full per-class precision/recall/F1 and confusion matrices |
| Figures | `reports/figures/05_*.png` | 4 comparison, latency, confusion-matrix, and tuning charts |

### CLI Execution
```bash
# Standard full execution
python scripts/run_phase05.py

# Dry-run without saving artifacts
python scripts/run_phase05.py --no-save

# Custom config / project root
python scripts/run_phase05.py --config configs/model_config.yaml --project-root .
```

### Phase 06 Handover & Reusable Inference API
```python
from src.models.traditional_ml import load_phase05_artifacts, TraditionalMLPredictor

# 1. Load Phase 05 comparison table, validation predictions, metadata, and best model
artifacts = load_phase05_artifacts(load_phase04_vectorizer=True)
best_model = artifacts["model"]
metadata = artifacts["metadata"]
val_predictions = artifacts["val_predictions"]
comparison_df = artifacts["comparison_df"]

# 2. Run reproducible inference on already-cleaned review texts (reuses Phase 04 vectorizer)
predictor = TraditionalMLPredictor(
    model=best_model,
    vectorizer=artifacts["vectorizer"],
    metadata=metadata,
)
result = predictor.predict([
    "great product fast shipping tastes wonderful",
    "broken package awful quality do not buy",
])
# Inspect result["predicted_labels"] and result["probabilities"] or result["decision_scores"]
```

---

## 5. Verified Full-Dataset Results (`397,918` Train / `85,268` Validation × `100,000` CSR `float32` Features)

Executed via `python scripts/run_phase05.py` (`test_set_touched = False`, peak RSS `835.7 MB`, total pipeline runtime `778.01s`):

| Rank | Run ID | Model | Stage | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Neg F1 | Neu F1 | Pos F1 | Train Time (s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `linear_svc__tuned` | Linear SVM (`C=0.1, class_weight='balanced'`) | tuned | **0.7119** | **0.8810** | 0.8818 | **0.7634** | **0.4257** | 0.9465 | 23.67 |
| 2 | `logistic_regression__tuned` | Logistic Regression (`C=2.0, solver='saga'`) | tuned | 0.6892 | 0.8759 | **0.8870** | 0.7625 | 0.3586 | **0.9465** | 8.68 |
| 3 | `logistic_regression__default` | Logistic Regression (`C=1.0, solver='saga'`) | default | 0.6826 | 0.8737 | 0.8868 | 0.7598 | 0.3421 | 0.9458 | 8.25 |
| 4 | `linear_svc__default` | Linear SVM (`C=1.0`) | default | 0.6755 | 0.8709 | 0.8820 | 0.7500 | 0.3315 | 0.9450 | 39.64 |
| 5 | `complement_nb__tuned` | Complement Naive Bayes (`alpha=0.5, norm=True`) | tuned | 0.6650 | 0.8522 | 0.8459 | 0.7173 | 0.3525 | 0.9251 | 0.12 |
| 6 | `multinomial_nb__tuned` | Multinomial Naive Bayes (`alpha=1.0, fit_prior=False`) | tuned | 0.6584 | 0.8417 | 0.8283 | 0.7014 | 0.3600 | 0.9139 | 0.12 |
| 7 | `complement_nb__default` | Complement Naive Bayes (`alpha=1.0, norm=False`) | default | 0.6296 | 0.8436 | 0.8462 | 0.6901 | 0.2719 | 0.9269 | 0.12 |
| 8 | `multinomial_nb__default` | Multinomial Naive Bayes (`alpha=1.0, fit_prior=True`) | default | 0.5495 | 0.8179 | 0.8526 | 0.6498 | 0.0787 | 0.9200 | 0.23 |
| 9 | `dummy_most_frequent__baseline` | DummyClassifier (`most_frequent`) | baseline | 0.2923 | 0.6845 | 0.7807 | 0.0000 | 0.0000 | 0.8768 | 0.04 |

**Selected Winner:** `linear_svc__tuned` (`Val Macro-F1 = 0.7119`, `Val Accuracy = 0.8818`, `+0.4196` over `DummyClassifier` baseline).

### Cross-Phase Model Status (Provisional)

- **Best Traditional ML Model:** `linear_svc__tuned` (Linear SVM / `LinearSVC`)
- **Best Deep Learning Model:** Multi-Scale `TextCNN` (`text_cnn`, Phase 06 — `Val Macro-F1 = 0.6485`, `Val Accuracy = 0.7960`)
- **Current Overall Best Model:** **`linear_svc__tuned`** (`+0.0634` Val Macro-F1 over `TextCNN`; **provisional** pending Phases 07–08 Transformer experiments)
- **Training & Test-Set Notes:** `LinearSVC` was not modified, retrained, or trained for additional epochs (LIBLINEAR convex solver fitted once per hyperparameter candidate). Selection is based strictly on Validation Macro-F1; `X_test` remained untouched (`test_set_touched = False`). See [`reports/current_model_comparison.md`](../reports/current_model_comparison.md).
