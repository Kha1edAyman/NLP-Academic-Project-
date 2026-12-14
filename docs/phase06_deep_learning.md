# Phase 06 Documentation — Deep Learning (PyTorch)

- **Project:** Amazon Reviews Sentiment Analysis (`NLP-Academic-Project-`)
- **Phase:** Phase 06 — Deep Learning for 3-Class Sentiment Classification (`0 = Negative`, `1 = Neutral`, `2 = Positive`)
- **Framework:** `PyTorch` (`torch 2.13.0`, already installed in the project Python 3.11 environment; TensorFlow/Keras is not installed)
- **Configuration:** [`configs/deep_learning_config.yaml`](../configs/deep_learning_config.yaml)
- **Source Modules:**
  - [`src/models/dl_data.py`](../src/models/dl_data.py) — Phase 04 cleaned-split loading, split integrity/leakage validation, train-only `SequenceVocabulary`, sequence encoding/padding/truncation, memory estimation, and `SentimentSequenceDataset`.
  - [`src/models/dl_architectures.py`](../src/models/dl_architectures.py) — `EmbeddingPoolingMLP`, `TextCNN`, `BiRNNSentimentClassifier` (`bigru`/`bilstm`), model factory, and parameter counting.
  - [`src/models/deep_learning.py`](../src/models/deep_learning.py) — Training/validation loops, class-weighted `CrossEntropyLoss`, `AdamW`, gradient clipping, early stopping, deterministic selection, single test evaluation, Phase 05 comparison, visualizations, checkpoint persistence, and `DeepLearningPredictor`.
- **CLI Entrypoint:** [`scripts/run_phase06.py`](../scripts/run_phase06.py)
- **Notebook:** [`notebooks/06_deep_learning.ipynb`](../notebooks/06_deep_learning.ipynb)
- **Automated Tests:** [`tests/test_deep_learning.py`](../tests/test_deep_learning.py)

---

## 1. Architecture & Data Leakage Prevention

1. **Input Representation:** Rather than converting Phase 04's `100,000`-dimensional sparse TF-IDF matrices into dense arrays (which would require ~150+ GB RAM on `397,918` rows), Phase 06 consumes the cleaned text column (`cleaned_text`) from `DataSet/processed/phase04/{train,val,test}_cleaned.parquet` and maps reviews into compact integer token-ID sequences (`max_seq_len=160`, `max_vocab_size=30,000`, `min_freq=2`).
2. **Train-Only Vocabulary:** `SequenceVocabulary` (`<PAD>=0`, `<UNK>=1`) is fitted strictly on `train` texts. Validation and test tokens absent from the training vocabulary map to `<UNK>`.
3. **Zero Test Leakage:** Early stopping, best-epoch checkpointing, and model selection use validation `f1_macro` exclusively. Tie-breaking is strictly deterministic (`f1_macro` desc → `f1_weighted` desc → `accuracy` desc → `num_parameters` asc → `model_key` asc) and never uses wall-clock training time. The test split is evaluated **once** strictly on the single selected model.
4. **Class Imbalance Mitigation:** `CrossEntropyLoss` uses inverse-frequency balanced class weights computed strictly from `y_train`.

---

## 2. Selected Neural Architectures

| Model Key | Architecture | Rationale |
|---|---|---|
| `embedding_avg_mlp` | `EmbeddingPoolingMLP`: `nn.Embedding` → masked mean + max pooling → `LayerNorm` → 2-layer MLP + `Dropout` | Fast $O(L)$ neural bag-of-embeddings baseline with minimal CPU cost. |
| `text_cnn` | `TextCNN` (Kim, 2014): `nn.Embedding` → parallel `Conv1d` (`k ∈ {3, 4, 5}`) → `ReLU` → global max pool → `Dropout` → `Linear` | Captures local n-gram sentiment & negation cues (`not very good`, `never buy again`) efficiently on CPU. |
| `bigru` | `BiRNNSentimentClassifier`: `nn.Embedding` → `pack_padded_sequence` → Bidirectional GRU → masked mean + max pool → `LayerNorm` → `Linear` | Captures sequential context and contrast clauses while avoiding `<PAD>` waste via packed sequences. |

---

## 3. Reproducible Usage & CLI Commands

```bash
# View CLI options
python scripts/run_phase06.py --help

# Fast synthetic smoke test (dry run)
python scripts/run_phase06.py --smoke-test --no-save

# Full-dataset run (requires DataSet/processed/phase04/ from Phases 03-04)
python scripts/run_phase06.py --config configs/deep_learning_config.yaml --project-root .

# Inference using saved checkpoint and vocabulary
python scripts/run_phase06.py --predict-text "Great coffee, fresh aroma, fast shipping!"
```

### Python Inference API
```python
from src.models.deep_learning import DeepLearningPredictor

predictor = DeepLearningPredictor.from_artifacts(
    model_path="reports/models/phase06/best_dl_model.pt",
    vocab_path="reports/models/phase06/dl_vocabulary.json",
    metadata_path="reports/models/phase06/best_dl_metadata.json",
    device="cpu",
)
out = predictor.predict(["Amazing taste!", "Broken package, waste of money."])
```

---

## 4. Actual Experimental Results (Limited Controlled Experiment — 12,000 Real Reviews)

> **Important Scope Notice:** Full-dataset Phase 04 artifacts (`DataSet/processed/phase04/`) and Phase 05 persisted artifacts (`reports/models/`, `reports/metrics/phase05_*`) are not generated in this workspace. The table below reports **actual verified results** from executing `notebooks/06_deep_learning.ipynb` on a deterministic `12,000`-review sample of `DataSet/raw/Amazon Customer Reviews.csv` (`8,399` train / `1,801` val / `1,800` test, `vocab_size = 10,045`, `max_seq_len = 128`, `5` epochs on CPU, `145.46s` total). These are **limited-experiment results**, not full-dataset (`568K`) results.

| Rank | Model | Parameters | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Neg F1 | Neu F1 | Pos F1 | Train Time (CPU) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Multi-Scale TextCNN (`text_cnn`)** | 1,038,819 | **0.5575** | 0.7564 | 0.7351 | 0.4855 | 0.3309 | 0.8562 | 54.48s |
| 2 | Bidirectional GRU (`bigru`) | 1,027,811 | 0.5502 | 0.7576 | 0.7413 | 0.4776 | 0.3116 | 0.8614 | 86.21s |
| 3 | Embedding Pooling MLP (`embedding_avg_mlp`) | 989,795 | 0.4562 | 0.6660 | 0.6313 | 0.4086 | 0.1916 | 0.7684 | 2.60s |

**Final Test Evaluation (Selected `text_cnn` Evaluated Once on `1,800` Test Reviews):**
- Test Macro-F1: **0.5653** (`Negative: 0.5168`, `Neutral: 0.3198`, `Positive: 0.8593`)
- Test Weighted-F1: **0.7626** | Test Accuracy: **0.7428** | Test Loss: `0.8509` | Inference Time: `1.42s`

**Phase 05 Traditional ML Comparison Status:** `BLOCKED_MISSING_PHASE05_ARTIFACTS` — persisted Phase 05 artifacts (`reports/models/best_traditional_ml_model.joblib`, `best_model_metadata.json`, `best_model_val_predictions.npy`) are not present on disk. Run `scripts/run_phase03.py`, `scripts/run_phase04.py`, `scripts/run_phase05.py`, and `scripts/run_phase06.py` sequentially for a verified full-dataset comparison.

---

## 5. Artifacts & Limitations

- **Metrics:** `reports/metrics/phase06_model_comparison.csv`, `reports/metrics/phase06_deep_learning_summary.json`, `reports/metrics/phase06_vs_phase05_comparison.json`
- **Figures:** `reports/figures/06_training_validation_loss.png`, `06_training_validation_metrics.png`, `06_model_performance_comparison.png`, `06_best_model_confusion_matrix.png`, `06_training_time_comparison.png`
- **Model Checkpoints (local runtime output):** `reports/models/phase06/best_dl_model.pt`, `dl_vocabulary.json`, `best_dl_metadata.json`, `best_dl_config.json`, `best_dl_val_predictions.npy`, `best_dl_test_predictions.npy`
- **Limitations:** Full `568K`-row training on CPU was not executed due to missing `DataSet/processed/phase04/` artifacts and CPU-only sandbox runtime; GPU/MPS acceleration is supported automatically via `device: "auto"` when available.
