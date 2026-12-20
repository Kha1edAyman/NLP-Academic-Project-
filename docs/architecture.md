# System Architecture — Amazon Customer Reviews Sentiment Analysis

## 1. End-to-End Modular Pipeline

The repository implements a 10-phase, leakage-safe NLP engineering lifecycle across three distinct modeling paradigms (**Traditional Machine Learning**, **Deep Learning**, and **Pretrained Transformers**), unified under a single three-class label contract (`0 = Negative`, `1 = Neutral`, `2 = Positive`):

```text
DataSet/raw/Amazon Customer Reviews.csv (568,454 rows x 10 cols; HF SHA-256 verified)
   │
   ├── Phase 01–02: Data Access, Validation & EDA (src/data/loader.py, src/data/validation.py)
   │
   ├── Phase 03: Label Engineering & Stratified Group Splitting (src/data/labeling.py, splitting.py)
   │      └── Train: 397,918 (70%) | Val: 85,268 (15%) | Test: 85,268 (15%) — 0 group leakage
   │
   ├── Phase 04: Text Cleaning, Tokenization & Train-Only 100K TF-IDF (src/preprocessing/, src/features/)
   │      ├── Cleaned Parquets: DataSet/processed/phase04/{train,val,test}_cleaned.parquet
   │      └── Sparse CSR float32 TF-IDF: DataSet/processed/phase04/X_{train,val,test}_tfidf.npz
   │
   ├── Phase 05: Traditional ML (src/models/{model_training,model_selection,model_evaluation,traditional_ml}.py)
   │      └── Dummy, MultinomialNB, ComplementNB, LogisticRegression, LinearSVC (Val Macro-F1 selection)
   │
   ├── Phase 06: Deep Learning — PyTorch (src/models/{dl_data,dl_architectures,deep_learning}.py)
   │      └── Train-only SequenceVocabulary + EmbeddingPoolingMLP, TextCNN, BiGRU (MPS/CUDA/CPU)
   │
   ├── Phase 07: Pretrained Transformer Baseline (src/models/transformers.py, scripts/run_phase07.py)
   │      └── AutoTokenizer + AutoModelForSequenceClassification (DistilBERT baseline, dynamic padding)
   │
   ├── Phase 08: Advanced Transformer Fine-Tuning (src/models/transformers.py, scripts/run_phase08.py)
   │      └── Frozen Encoder vs. Partial Top-K Discriminative LR vs. Full Cosine + Warmup + Class Weights
   │
   ├── Phase 09: Comprehensive Error Analysis (src/evaluation/{metrics,error_analysis,visualization}.py)
   │      └── ID-aligned confusion pairs, empirical class difficulty, ECE calibration, length buckets, disagreements
   │
   └── Phase 10: Final Evaluation, Selection & Unified Inference (src/pipeline/{train,inference,predict}.py)
          └── Scope-aware validation Macro-F1 winner selection, single held-out test evaluation, UnifiedSentimentPredictor
```

## 2. Package Responsibilities

| Package / Directory | Responsibility |
|---|---|
| `configs/` | Centralized YAML configurations (`data_config.yaml`, `model_config.yaml`, `deep_learning_config.yaml`, `transformer_config.yaml`, `experiment_config.yaml`). |
| `src/data/` | Pinned Hugging Face dataset loader, SHA-256 verification, schema/quality validation, 3-class label engineering, and group-aware stratified splitting. |
| `src/preprocessing/` & `src/features/` | HTML/contraction/elongation/negation-preserving cleaning, regex/whitespace tokenization, and train-only sparse CSR TF-IDF extraction. |
| `src/models/` | Traditional ML, PyTorch Deep Learning (`EmbeddingPoolingMLP`, `TextCNN`, `BiGRU`), and Hugging Face Transformer (`DistilBERT` baseline & fine-tuning strategies). |
| `src/evaluation/` | PII-free unified prediction schema, Empirical Calibration Error (`ECE`), review-length error buckets, representative error sampling, and ID-aligned cross-model disagreement analysis. |
| `src/pipeline/` | Cross-family final model consolidation, validation-only final selection, single test-split evaluation, `final_model_manifest.json` export, and `UnifiedSentimentPredictor` CLI/API. |
| `scripts/` | Reproducible CLI entrypoints (`run_phase03.py` through `run_phase09.py`, plus `evaluate_model.py`). |
| `notebooks/` | Active executed notebooks (`01` through `10`). Legacy empty `0`-byte stubs from the initial commit (`00_project_setup.ipynb`, `05_baseline_models.ipynb`, `06_traditional_ml.ipynb`, `07_deep_learning.ipynb`) are preserved unmodified for non-destructive Git history safety. |
| `tests/` | `unittest` test suite covering Phases 01–10 (`test_data.py`, `test_phase03.py`, `test_preprocessing.py`, `test_traditional_ml.py`, `test_deep_learning.py`, `test_transformers.py`, `test_error_analysis.py`, `test_pipeline.py`, `test_models.py`). |
