# Phase 06 Documentation — Deep Learning (PyTorch)

- **Project:** Amazon Reviews Sentiment Analysis (`NLP-Academic-Project-`)
- **Phase:** Phase 06 — Deep Learning for 3-Class Sentiment Classification (`0 = Negative`, `1 = Neutral`, `2 = Positive`)
- **Framework:** `PyTorch` (`device: "auto"` supports `cuda -> mps -> cpu`; full-dataset benchmark executed on Apple Silicon `mps`)
- **Configuration:** [`configs/deep_learning_config.yaml`](../configs/deep_learning_config.yaml)
- **Source Modules:**
  - [`src/models/dl_data.py`](../src/models/dl_data.py) — Phase 04 cleaned-split loading, split integrity/leakage validation, train-only `SequenceVocabulary`, sequence encoding/padding/truncation, memory estimation, and `SentimentSequenceDataset`.
  - [`src/models/dl_architectures.py`](../src/models/dl_architectures.py) — `EmbeddingPoolingMLP`, `TextCNN`, `BiRNNSentimentClassifier` (`bigru`/`bilstm`), model factory, and parameter counting.
  - [`src/models/deep_learning.py`](../src/models/deep_learning.py) — Training/validation loops, class-weighted `CrossEntropyLoss`, `AdamW`, gradient clipping, early stopping, deterministic selection, single test evaluation, Phase 05 comparison, visualizations, checkpoint persistence, and `DeepLearningPredictor`.
- **CLI Entrypoint:** [`scripts/run_phase06.py`](../scripts/run_phase06.py)
- **Notebook:** [`notebooks/06_deep_learning.ipynb`](../notebooks/06_deep_learning.ipynb)
- **Automated Tests:** [`tests/test_deep_learning.py`](../tests/test_deep_learning.py) (`11/11` passing)

---

## 1. Architecture & Data Leakage Prevention

1. **Input Representation:** Rather than converting Phase 04's `100,000`-dimensional sparse TF-IDF matrices into dense arrays (which would require ~150+ GB RAM on `397,918` rows), Phase 06 consumes the cleaned text column (`cleaned_text`) from `DataSet/processed/phase04/{train,val,test}_cleaned.parquet` and maps reviews into compact integer token-ID sequences (`max_seq_len=160`, `max_vocab_size=30,000`, `min_freq=2`).
2. **Train-Only Vocabulary:** `SequenceVocabulary` (`<PAD>=0`, `<UNK>=1`) is fitted strictly on `train` texts (`397,918` reviews; `32,537,207` total train tokens; `93,741` unique tokens; capped at `30,000`). Validation and test tokens absent from the training vocabulary map to `<UNK>` (observed OOV rate: `0.4975%` val, `0.5004%` test).
3. **Zero Test Leakage:** Early stopping, best-epoch checkpointing, and model selection use validation `f1_macro` exclusively. Tie-breaking is strictly deterministic (`f1_macro` desc → `f1_weighted` desc → `accuracy` desc → `num_parameters` asc → `model_key` asc) and never uses wall-clock training time. The test split (`85,268` reviews) is evaluated **once** strictly on the single selected model (`test_used_for_tuning_or_selection = False`).
4. **Class Imbalance Mitigation:** `CrossEntropyLoss` uses inverse-frequency balanced class weights computed strictly from `y_train`.

---

## 2. Implemented Neural Architectures

| Model Key | Architecture | Full-Dataset Status (`configs/deep_learning_config.yaml`) | Rationale |
|---|---|---|---|
| `embedding_avg_mlp` | `EmbeddingPoolingMLP`: `nn.Embedding` → masked mean + max pooling → `LayerNorm` → 2-layer MLP + `Dropout` | **Enabled & Benchmarked** (`568,454` rows) | Fast $O(L)$ neural bag-of-embeddings baseline with minimal training overhead. |
| `text_cnn` | `TextCNN` (Kim, 2014): `nn.Embedding` → parallel `Conv1d` (`k ∈ {3, 4, 5}`) → `ReLU` → global max pool → `Dropout` → `Linear` | **Enabled & Benchmarked** (`568,454` rows; **Winner**) | Captures local n-gram sentiment & negation cues (`not very good`, `never buy again`) efficiently. |
| `bigru` | `BiRNNSentimentClassifier`: `nn.Embedding` → `pack_padded_sequence` → Bidirectional GRU → masked mean + max pool → `LayerNorm` → `Linear` | **Disabled for full `568K` MPS run (`enabled: false`)** | Captures sequential context and contrast clauses; validated in unit tests and the `12,000`-review controlled CPU experiment, but disabled in the full-dataset MPS run because `pack_padded_sequence` exceeded 32 minutes on Apple Silicon MPS. |
| `bilstm` | `BiRNNSentimentClassifier` (`rnn_type="lstm"`) | **Implemented & unit-tested** (not enabled in default YAML) | Supported in `SUPPORTED_DL_ARCHITECTURES` for parity and extensibility. |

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

## 4. Verified Full-Dataset Experimental Results (Apple Silicon MPS — `568,454` Reviews)

Authoritative results recorded in [`reports/metrics/phase06_deep_learning_summary.json`](../reports/metrics/phase06_deep_learning_summary.json), [`reports/metrics/phase06_model_comparison.csv`](../reports/metrics/phase06_model_comparison.csv), and [`reports/metrics/phase06_vs_phase05_comparison.json`](../reports/metrics/phase06_vs_phase05_comparison.json) (`generated_at_utc: 2026-12-20T19:20:30+00:00`):

- **Execution Scope:** `execution_mode = "standard"`, `data_source = "phase04_cleaned_parquets"`, `is_subsampled = False` (`397,918` train / `85,268` val / `85,268` test; `0` ID overlaps, `0` group overlaps).
- **Training Settings:** `device = "mps"`, `vocab_size = 30,000`, `max_seq_len = 160`, `batch_size = 512`, `epochs = 3`, `learning_rate = 0.001`, `weight_decay = 0.0001`, `use_class_weights = True`, `early_stopping_patience = 2`, `random_seed = 42`. Total pipeline runtime: `531.18s` (`~8.85 min`); estimated tensor/embedding footprint: `767.86 MB`.

### 4.1 Full-Dataset Validation Leaderboard (`85,268` Validation Reviews)

| Rank | Model | Parameters | Best Epoch | Early Stopped | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Val Loss | Neg F1 | Neu F1 | Pos F1 | Train Time (MPS) |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Multi-Scale TextCNN (`text_cnn`)** | 2,954,499 | 3 / 3 | False | **0.6485** | 0.8237 | 0.7960 | 0.6449 | 0.6858 | 0.3664 | 0.8932 | 312.19s |
| 2 | Embedding Pooling MLP (`embedding_avg_mlp`) | 2,905,475 | 3 / 3 | False | 0.6045 | 0.7772 | 0.7318 | 0.6853 | 0.6596 | 0.3102 | 0.8438 | 180.66s |
| — | Bidirectional GRU (`bigru`) | — | — | — | *Disabled* | — | — | — | — | — | — | *Exceeded 32 min on MPS* |

### 4.2 Final Held-Out Test Evaluation (Selected `text_cnn` Evaluated Once on `85,268` Test Reviews)

- **Test Macro-F1:** **0.6452** (`0.645241`) | **Test Weighted-F1:** `0.8206` | **Test Accuracy:** `0.7922` | **Test Loss:** `0.6410` | **Inference Time:** `7.08s`
- **Per-Class Test Breakdown:**
  - **Negative** (`12,305` reviews): Precision `0.6541`, Recall `0.7068`, F1 **`0.6794`**
  - **Neutral** (`6,396` reviews): Precision `0.2599`, Recall `0.6185`, F1 **`0.3660`**
  - **Positive** (`66,567` reviews): Precision `0.9673`, Recall `0.8247`, F1 **`0.8903`**
- **Validation Error Pattern (`17,398` errors / `20.40%` overall error rate):** Neutral is the hardest class (`38.57%` error rate), followed by Negative (`29.05%`) and Positive (`17.06%`). The single largest confusion pair is `Positive -> Neutral` (`8,317` errors, `47.80%` of all errors), driven by aggressive inverse-frequency class weighting on the minority `Neutral` class (`7.50%`).

### 4.3 Verified Comparison Against Phase 05 Traditional ML (`85,268` Identical Validation Reviews)

- **Comparison Status:** **`VERIFIED`** (`fair_comparison_verified = True`, `alignment_issues = []`)
- **Phase 05 Winner (`linear_svc__tuned`):** Val Macro-F1 **`0.7119`**, Val Weighted-F1 `0.8810`, Val Accuracy `0.8818`, Train Time `23.67s`
- **Phase 06 Winner (`text_cnn`):** Val Macro-F1 **`0.6485`**, Val Weighted-F1 `0.8237`, Val Accuracy `0.7960`, Train Time `312.19s`
- **Delta (`Phase 06 - Phase 05`):** **`-0.0634`** Val Macro-F1 (`-0.0859` Val Accuracy)
- **Prediction Agreement:** `71,212 / 85,268` (`83.52%` agreement; `14,056` disagreements)

**Current Cross-Phase Designations (Provisional Pending Phases 07–08):**
- **Best Traditional ML Model:** `LinearSVC` (`linear_svc__tuned`, Phase 05 — regenerated full-dataset CPU: `Val Macro-F1 = 0.7117`, `Val Accuracy = 0.8818`; archived original: `0.7119`; test set untouched)
- **Best Deep Learning Model:** **Bidirectional GRU (`bigru`)**, Phase 06 full-dataset **Tesla T4 CUDA** run (`Val Macro-F1 = 0.7046`, `Val Accuracy = 0.8616`, best epoch `7/8`; held-out test reporting only: `Test Macro-F1 = 0.7013`, `Test Accuracy = 0.8564`, `Neutral F1 = 0.4317`). Followed by `text_cnn` (`Val Macro-F1 = 0.6630`, best epoch `5/7`, early stopped) and `embedding_avg_mlp` (`Val Macro-F1 = 0.6462`, best epoch `7/8`). Original 3-epoch Apple Silicon MPS baseline (`text_cnn` `Val Macro-F1 = 0.6485`) is archived in [`reports/experiments/phase06_mps_baseline/`](../reports/experiments/phase06_mps_baseline/).
- **Current Overall Best Model:** **`LinearSVC` (`linear_svc__tuned`)**, leading `BiGRU` by `+0.0071` Val Macro-F1 (`+0.0202` Val Accuracy; `89.70%` prediction agreement), provisional until Phases 07–08 complete. See [`reports/current_model_comparison.md`](../reports/current_model_comparison.md).

---

## 5. Historical Experiment Record (Earlier `12,000`-Review Controlled CPU Run)

Preserved for audit traceability: prior to regenerating local Phase 04/05 full-dataset artifacts, an initial controlled CPU experiment (`execution_mode = "limited_controlled_experiment"`, `8,399` train / `1,801` val / `1,800` test, `vocab_size = 10,045`, `max_seq_len = 128`, `5` epochs on CPU, `145.46s` total) benchmarked all three architectures including `bigru`:

| Rank | Model (12K CPU Controlled Run) | Parameters | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Neg F1 | Neu F1 | Pos F1 | Train Time (CPU) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Multi-Scale TextCNN (`text_cnn`) | 1,038,819 | 0.5575 | 0.7564 | 0.7351 | 0.4855 | 0.3309 | 0.8562 | 54.48s |
| 2 | Bidirectional GRU (`bigru`) | 1,027,811 | 0.5502 | 0.7576 | 0.7413 | 0.4776 | 0.3116 | 0.8614 | 86.21s |
| 3 | Embedding Pooling MLP (`embedding_avg_mlp`) | 989,795 | 0.4562 | 0.6660 | 0.6313 | 0.4086 | 0.1916 | 0.7684 | 2.60s |

*Selected `text_cnn` test result on that `1,800`-row sample: Test Macro-F1 = `0.5653`, Test Accuracy = `0.7428`. Phase 05 comparison was `BLOCKED_MISSING_PHASE05_ARTIFACTS` at that time.*

---

## 6. Artifacts & Current Benchmark Limitations

- **Tracked Metrics:** `reports/metrics/phase06_model_comparison.csv`, `reports/metrics/phase06_deep_learning_summary.json`, `reports/metrics/phase06_vs_phase05_comparison.json`
- **Tracked Figures:** `reports/figures/06_training_validation_loss.png`, `06_training_validation_metrics.png`, `06_model_performance_comparison.png`, `06_best_model_confusion_matrix.png`, `06_training_time_comparison.png`
- **Local Runtime Model Artifacts (Gitignored under `reports/models/phase06/`):** `best_dl_model.pt`, `dl_vocabulary.json`, `best_dl_metadata.json`, `best_dl_config.json`, `best_dl_{val,test}_{predictions,probabilities}.npy`, `{val,test}_ids.npy`
- **Documented Benchmark Limitations:**
  1. **`BiGRU` Disabled on Full Dataset:** `bigru` is set to `enabled: false` in `configs/deep_learning_config.yaml` because `pack_padded_sequence` exceeded 32 minutes on Apple Silicon MPS. As a result, the full `568K` benchmark compares only `text_cnn` and `embedding_avg_mlp` (`bigru` is validated only via unit tests and the `12K` CPU run).
  2. **Limited Epoch Budget (`epochs = 3`):** Both `text_cnn` and `embedding_avg_mlp` were still improving at epoch 3 (`best_epoch = 3/3`, `early_stopped = False`, `text_cnn` Val Macro-F1 rising `0.6173 -> 0.6272 -> 0.6485`), indicating potential under-training relative to an 8-epoch schedule with a CUDA GPU.
  3. **Randomly Initialized Embeddings & Sequence Truncation:** Embeddings (`embedding_dim = 96`, `vocab_size = 30,000`) are trained from scratch without pretrained word vectors (GloVe/FastText), and `max_seq_len = 160` truncates `~10.1%–10.4%` of reviews across splits.
  4. **Lower Performance Than Sparse LinearSVM (`-0.0634` Val Macro-F1):** From-scratch shallow neural models (`TextCNN`, `EmbeddingPoolingMLP`) underperformed Phase 05's `100K` unigram+bigram TF-IDF `LinearSVC` (`0.7119`), motivating pretrained contextual Transformer models in Phases 07–08.
  5. **Gitignored Binary Checkpoints:** Binary checkpoints (`reports/models/phase06/best_dl_model.pt`) are excluded from Git by `.gitignore` and must be regenerated locally via `scripts/run_phase06.py` before running live `DeepLearningPredictor` inference.
