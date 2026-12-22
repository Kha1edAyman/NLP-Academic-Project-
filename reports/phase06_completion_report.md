# Phase 06 Completion Report — Deep Learning (Full Dataset Verified on MPS)

**Project:** Amazon Reviews Sentiment Analysis (`NLP-Academic-Project-`)
**Phase:** Phase 06 — Deep Learning for 3-Class Sentiment Classification (`0 = Negative`, `1 = Neutral`, `2 = Positive`)
**Framework & Device:** PyTorch (`auto` supports `cuda -> mps -> cpu`; full-dataset benchmark executed on Apple Silicon `mps`)
**Authoritative Metrics Source:** `reports/metrics/phase06_deep_learning_summary.json` (`2026-12-20T19:20:30+00:00`)

---

## 1. Implemented Components & Verification Status

| Category | File | Status |
|---|---|---|
| Configuration | `configs/deep_learning_config.yaml` | Verified (`epochs=3`, `batch_size=512`, `bigru` disabled for full MPS run) |
| Data Pipeline | `src/models/dl_data.py` | Verified (train-only `SequenceVocabulary`, leakage checks, memory estimator) |
| Architectures | `src/models/dl_architectures.py` | Verified (`EmbeddingPoolingMLP`, `TextCNN`, `BiRNNSentimentClassifier` `bigru`/`bilstm`) |
| Training / Eval / Inference | `src/models/deep_learning.py` | Verified (class-weighted CE, early stopping, deterministic selection, Phase 05 comparison, `DeepLearningPredictor`) |
| CLI | `scripts/run_phase06.py` | Verified (`--smoke-test`, `--predict-text`, `--device`, `--no-save`) |
| Notebook | `notebooks/06_deep_learning.ipynb` | Synchronized & executed against verified full-dataset MPS artifacts |
| Tests | `tests/test_deep_learning.py` | `11/11` passed (including all `compare_with_phase05` branches) |
| Documentation | `docs/phase06_deep_learning.md` | Synchronized with full-dataset MPS results and limitations |
| Dependencies | `requirements.txt` | Updated (`torch`) |
| Tracked Metrics | `reports/metrics/phase06_model_comparison.csv`, `phase06_deep_learning_summary.json`, `phase06_vs_phase05_comparison.json` | Verified full-dataset (`568,454`-row) MPS outputs |
| Tracked Figures | `reports/figures/06_*.png` (5 figures) | Verified full-dataset (`568,454`-row) MPS figures |

---

## 2. Verified Full-Dataset Experiment Results (`execution_mode = "standard"`)

- **Dataset & Leakage Verification:** Full authoritative Phase 04 cleaned splits (`DataSet/processed/phase04/{train,val,test}_cleaned.parquet`, `is_subsampled = False`): `397,918` train / `85,268` val / `85,268` test (`568,454` total; `0` ID overlaps, `0` group overlaps, `0` empty sequences).
- **Vocabulary & Runtime:** Train-only `SequenceVocabulary` (`vocab_size = 30,000` from `32,537,207` train tokens / `93,741` unique tokens, `min_freq = 2`, `max_seq_len = 160`; val OOV `0.4975%`, test OOV `0.5004%`). Total pipeline time: `531.18s` on Apple Silicon `mps`; estimated tensor/embedding footprint: `767.86 MB`.

### Validation Leaderboard (`85,268` Validation Reviews)

| Rank | Model | Parameters | Best Epoch | Val Macro-F1 | Val Weighted-F1 | Val Accuracy | Val Loss | Neg F1 | Neu F1 | Pos F1 | Train Time (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Multi-Scale TextCNN (`text_cnn`)** | 2,954,499 | 3 / 3 | **0.6485** | 0.8237 | 0.7960 | 0.6449 | 0.6858 | 0.3664 | 0.8932 | 312.19 |
| 2 | Embedding Pooling MLP (`embedding_avg_mlp`) | 2,905,475 | 3 / 3 | 0.6045 | 0.7772 | 0.7318 | 0.6853 | 0.6596 | 0.3102 | 0.8438 | 180.66 |
| — | Bidirectional GRU (`bigru`) | — | — | *Disabled* | — | — | — | — | — | — | *Disabled on MPS* |

### Final Held-Out Test Evaluation (Selected `text_cnn` Evaluated Once on `85,268` Test Reviews)

- **Test Macro-F1:** **0.6452** (`0.645241`) | **Test Weighted-F1:** `0.8206` | **Test Accuracy:** `0.7922` | **Test Loss:** `0.6410` | **Predict Time:** `7.08s`
- **Per-Class Test F1:** `Negative = 0.6794` (`12,305` rows), `Neutral = 0.3660` (`6,396` rows), `Positive = 0.8903` (`66,567` rows)
- **Validation Error Analysis (`17,398` errors / `20.40%` error rate):** Highest per-class error rate is `Neutral` (`38.57%`), followed by `Negative` (`29.05%`) and `Positive` (`17.06%`). Top confusion pair is `Positive -> Neutral` (`8,317` cases, `47.80%` of all errors), reflecting class-weighted recall amplification on the `7.50%` `Neutral` class.

---

## 3. Verified Phase 05 Integration & Cross-Family Comparison

- **Status:** **`VERIFIED`** (`fair_comparison_verified = True`, `alignment_issues = []`) on `85,268` identical validation rows.
- **Phase 05 Winner (`linear_svc__tuned`):** Val Macro-F1 = **`0.7119`**, Val Weighted-F1 = `0.8810`, Val Accuracy = `0.8818`, Train Time = `23.67s`.
- **Phase 06 Winner (`text_cnn`):** Val Macro-F1 = **`0.6485`**, Val Weighted-F1 = `0.8237`, Val Accuracy = `0.7960`, Train Time = `312.19s`.
- **Delta (`Phase 06 - Phase 05`):** **`-0.0634`** Val Macro-F1 (`-0.0859` Val Accuracy).
- **Prediction Agreement:** `71,212 / 85,268` (`83.52%` agreement; `14,056` disagreements).

> **Cross-Phase Selection Status (Provisional — Updated with Tesla T4 CUDA Full-Dataset Run):**
> - **Best Traditional ML Model:** `LinearSVC` (`linear_svc__tuned`, Phase 05 — `Val Macro-F1 = 0.7117`, `Val Accuracy = 0.8818`; archived original: `0.7119`; test set untouched)
> - **Best Deep Learning Model:** **Bidirectional GRU (`bigru`)**, Phase 06 full-dataset **Tesla T4 CUDA** run (`Val Macro-F1 = 0.7046`, `Val Accuracy = 0.8616`, best epoch `7/8`; held-out test reporting only: `Test Macro-F1 = 0.7013`, `Test Accuracy = 0.8564`, `Neg 0.7393 / Neu 0.4317 / Pos 0.9329`). T4 `text_cnn` scored `0.6630` (epoch `5/7`, early stopped); `embedding_avg_mlp` scored `0.6462` (epoch `7/8`). Original 3-epoch MPS run (`text_cnn` `0.6485`) is archived in [`reports/experiments/phase06_mps_baseline/`](experiments/phase06_mps_baseline/).
> - **Current Overall Best Model:** **`LinearSVC` (`linear_svc__tuned`)**, leading `BiGRU` by `+0.0071` Val Macro-F1 (`89.70%` agreement; **provisional** pending Phases 07–08 Transformer experiments). See [`reports/current_model_comparison.md`](current_model_comparison.md).

---

## 4. Historical Experiment Record (Earlier `12,000`-Review Controlled CPU Run)

Preserved for completeness from the initial sandbox run prior to full Phase 04/05 artifact generation (`execution_mode = "limited_controlled_experiment"`, `8,399` train / `1,801` val / `1,800` test, `vocab_size = 10,045`, `max_seq_len = 128`, `5` epochs on CPU, `145.46s` total):

- `text_cnn` (`1,038,819` params): Val Macro-F1 = `0.5575`, Test Macro-F1 = `0.5653`, Test Acc = `0.7428` (`54.48s`)
- `bigru` (`1,027,811` params): Val Macro-F1 = `0.5502`, Val Weighted-F1 = `0.7576`, Val Acc = `0.7413` (`86.21s`)
- `embedding_avg_mlp` (`989,795` params): Val Macro-F1 = `0.4562`, Val Weighted-F1 = `0.6660`, Val Acc = `0.6313` (`2.60s`)
- Phase 05 comparison at that stage was `BLOCKED_MISSING_PHASE05_ARTIFACTS`.

---

## 5. Disabled `BiGRU` Experiment & Remaining Limitations

1. **`BiGRU` Disabled in Full-Dataset Config:** `bigru` is set to `enabled: false` in `configs/deep_learning_config.yaml` because `pack_padded_sequence` exceeded 32 minutes on Apple Silicon MPS. Only `text_cnn` and `embedding_avg_mlp` were benchmarked on all `568,454` reviews (`bigru` remains implemented and verified in unit tests and the historical `12K` CPU run).
2. **Short Epoch Budget (`epochs = 3`):** Neither `text_cnn` nor `embedding_avg_mlp` triggered early stopping (`best_epoch = 3/3`), and validation Macro-F1 was still rising on epoch 3 (`text_cnn`: `0.6173 -> 0.6272 -> 0.6485`), suggesting additional epochs on a CUDA GPU could improve performance.
3. **From-Scratch Embeddings & Truncation:** Word embeddings (`embedding_dim = 96`) are randomly initialized (no pretrained GloVe/FastText), and `max_seq_len = 160` truncates `10.10%–10.42%` of reviews.
4. **Gap vs. Phase 05 LinearSVC (`-0.0634` Macro-F1):** Shallow neural architectures trained from scratch did not surpass `100K` bigram TF-IDF `LinearSVC`, motivating pretrained Transformer fine-tuning in Phases 07–08.
5. **Gitignored Local Binary Artifacts:** Trained checkpoints (`reports/models/phase06/best_dl_model.pt`) are gitignored and must be regenerated locally via `python scripts/run_phase06.py` (after `run_phase03.py` and `run_phase04.py`) for standalone inference or Phase 09–10 cross-family evaluation.
6. **No Independent Review Report Yet:** Unlike Phases 01–05, no formal independent review report has been added under `reports/reviews/` for Phase 06.
