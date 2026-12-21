# Phase 05 Completion Report — Traditional Machine Learning (Full Dataset Verified)

**Project:** Amazon Reviews Sentiment Analysis (`NLP-Academic-Project-`)
**Phase:** Phase 05 — Baseline & Traditional Machine Learning on Sparse TF-IDF Features
**Data Scope:** Full Authoritative Dataset (`397,918` train / `85,268` val / `85,268` test × `100,000` unigram+bigram CSR `float32` features; `test_set_touched = False`)

---

## 1. Full-Dataset Validation Leaderboard (`85,268` Validation Reviews)

| Rank | Run ID | Model | Stage | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Neg F1 | Neu F1 | Pos F1 | Train Time (s) | Converged |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `linear_svc__tuned` | Linear SVM (`LinearSVC`, `C=0.1, class_weight='balanced'`) | tuned | **0.7119** | **0.8810** | 0.8818 | **0.7634** | **0.4257** | 0.9465 | 23.67 | True |
| 2 | `logistic_regression__tuned` | Logistic Regression (`C=2.0, solver='saga'`) | tuned | 0.6892 | 0.8759 | **0.8870** | 0.7625 | 0.3586 | **0.9465** | 8.68 | True |
| 3 | `logistic_regression__default` | Logistic Regression (`C=1.0, solver='saga'`) | default | 0.6826 | 0.8737 | 0.8868 | 0.7598 | 0.3421 | 0.9458 | 8.25 | True |
| 4 | `linear_svc__default` | Linear SVM (`LinearSVC`, `C=1.0`) | default | 0.6755 | 0.8709 | 0.8820 | 0.7500 | 0.3315 | 0.9450 | 39.64 | True |
| 5 | `complement_nb__tuned` | Complement Naive Bayes (`alpha=0.5, norm=True`) | tuned | 0.6650 | 0.8522 | 0.8459 | 0.7173 | 0.3525 | 0.9251 | 0.12 | True |
| 6 | `multinomial_nb__tuned` | Multinomial Naive Bayes (`alpha=1.0, fit_prior=False`) | tuned | 0.6584 | 0.8417 | 0.8283 | 0.7014 | 0.3600 | 0.9139 | 0.12 | True |
| 7 | `complement_nb__default` | Complement Naive Bayes (`alpha=1.0, norm=False`) | default | 0.6296 | 0.8436 | 0.8462 | 0.6901 | 0.2719 | 0.9269 | 0.12 | True |
| 8 | `multinomial_nb__default` | Multinomial Naive Bayes (`alpha=1.0, fit_prior=True`) | default | 0.5495 | 0.8179 | 0.8526 | 0.6498 | 0.0787 | 0.9200 | 0.23 | True |
| 9 | `dummy_most_frequent__baseline` | DummyClassifier (`most_frequent`) | baseline | 0.2923 | 0.6845 | 0.7807 | 0.0000 | 0.0000 | 0.8768 | 0.04 | True |

---

## 2. Key Empirical Findings

1. **Selected Best Traditional ML Model:** `linear_svc__tuned` (`C=0.1, class_weight="balanced"`) achieved **`0.7119` Validation Macro-F1** (`+0.4196` over `DummyClassifier` and `+0.0364` over default unweighted `LinearSVC`), driven by boosting `Neutral` F1 from `0.3315` to **`0.4257`**.
2. **Class-Imbalance Mitigation Verified:** Unweighted `MultinomialNB` (`fit_prior=True`) collapsed on `Neutral` (`F1 = 0.0787`) despite `85.26%` Accuracy; setting `fit_prior=False` raised `Neutral` F1 to `0.3600` and Macro-F1 from `0.5495` to `0.6584`.
3. **Convergence & Resource Footprint:** All 9 leaderboard configurations converged cleanly (`warning_count = 0`; during intermediate `LogisticRegression` grid search with `class_weight="balanced"` and `C >= 1.0`, `saga` hit `max_iter=200` and recorded `ConvergenceWarning` transparently). Total pipeline runtime was `778.01s` with peak RSS of `835.7 MB`.
4. **Zero Leakage & Immutability:** Phase 04 SHA-256 hashes were verified identical before and after execution; `X_test` (`85,268` rows) remained 100% untouched.
5. **Current Cross-Phase Status (Provisional):** Based strictly on Validation Macro-F1 across verified full-dataset runs, **`linear_svc__tuned`** is both the **Best Traditional ML Model** and the **Current Overall Best Model** (`Val Macro-F1 = 0.7119`, `Val Accuracy = 0.8818`), ahead of Phase 06's **Best Deep Learning Model** (`Multi-Scale TextCNN`, `Val Macro-F1 = 0.6485`, `Val Accuracy = 0.7960`) by `+0.0634` Macro-F1. `LinearSVC` was **not** modified, retrained, or trained for additional epochs, and final selection remains **provisional** pending Phases 07–08 (Transformer experiments). See [`reports/current_model_comparison.md`](current_model_comparison.md).
