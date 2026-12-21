# Phase 06 BiGRU Extended Controlled Experiment Report (Epochs 6–8, 30K CPU)

**Experiment Scope Label:** `30K_CPU_CONTROLLED_EXPERIMENT_NOT_FULL_DATASET_BENCHMARK`
**Resumed From:** `reports/models/phase06_bigru_30k_cpu/latest_checkpoint.pt` (Epoch `5`, `best_val_f1_macro = 0.592068`)
**Hardware:** Google Colab `Linux x86_64`, `2` vCPUs (`torch_num_threads = 2`), PyTorch `2.14.1+cpu` (`device = "cpu"`)
**Dataset Scope:** Deterministic stratified `30,000`-review training subset (`7.54%` of `397,918` train, `seed = 42`, `vocab_size = 19,593`), evaluated on the **unchanged** `85,268`-row validation and `85,268`-row held-out test splits (`0` ID overlaps, `0` group overlaps).
**Authoritative Metrics Source:** [`phase06_bigru_30k_summary.json`](phase06_bigru_30k_summary.json) (`2026-12-21T20:23:39+00:00`)

> **Scientific Scope Notice:** This extended experiment remains a **30K CPU controlled experiment**, NOT a full-dataset (`568,454`-row) benchmark, and is NOT directly apple-to-apple comparable to the full-dataset `TextCNN`, `EmbeddingPoolingMLP`, or Phase 05 `LinearSVC` benchmarks.

---

## 1. Original 5-Epoch Controlled Experiment Results (Preserved Untouched)

All original 5-epoch artifacts under `reports/models/phase06_bigru_30k_cpu/` and `reports/experiments/phase06_bigru_30k_cpu/` were verified unchanged by SHA-256 checksums before and after the extended run, and backed up under `reports/models/phase06_bigru_30k_cpu_backup_ep5/`.

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Val Macro-F1 | Val Weighted-F1 | Neg F1 | Neu F1 | Pos F1 | Epoch Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0724 | 0.4588 | 0.9570 | 0.6555 | 0.4560 | 0.6864 | 0.4275 | 0.1553 | 0.7852 | 504.2 |
| 2 | 0.9506 | 0.5968 | 0.8756 | 0.6449 | 0.5016 | 0.7005 | 0.4700 | 0.2481 | 0.7866 | 508.0 |
| 3 | 0.8643 | 0.6522 | 0.8415 | 0.7291 | 0.5564 | 0.7640 | 0.5318 | 0.2844 | 0.8531 | 487.2 |
| 4 | 0.8005 | 0.6922 | 0.7996 | 0.7172 | 0.5658 | 0.7609 | 0.5756 | 0.2806 | 0.8413 | 502.1 |
| **5** | **0.7403** | **0.7238** | **0.7999** | **0.7564** | **0.5921** | **0.7880** | **0.5974** | **0.3096** | **0.8692** | **516.2** |

- **Original Best Epoch:** `5 / 5` (`Val Macro-F1 = 0.5921`, `Val Weighted-F1 = 0.7880`, `Val Accuracy = 0.7564`)
- **Original Held-Out Test (`85,268` rows):** `Test Macro-F1 = 0.5863`, `Test Weighted-F1 = 0.7834`, `Test Accuracy = 0.7506` (`Neg F1 = 0.5852`, `Neu F1 = 0.3081`, `Pos F1 = 0.8657`)

---

## 2. Additional Epoch 6–8 Results (Resumed from Epoch 5 Checkpoint)

Training resumed cleanly at Epoch 6 (`resumed_from_checkpoint = True`) with restored model weights, `AdamW` optimizer state (`13` parameter states), and Python/NumPy/PyTorch RNG states, preserving the exact 30K subset, `vocab_size = 19,593`, `max_seq_len = 160`, `batch_size = 256`, class weights, and `early_stopping_patience = 2` (`min_delta = 0.0005`).

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Val Macro-F1 | Delta vs. Ep 5 (`0.5921`) | Val Weighted-F1 | Neg F1 | Neu F1 | Pos F1 | Epoch Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 0.7005 | 0.7361 | 0.9101 | 0.7845 | 0.5913 | `-0.0008` | 0.8048 | 0.5426 | 0.3326 | 0.8986 | 519.3 |
| **7** | **0.6579** | **0.7544** | **0.8184** | **0.7896** | **0.6183** | **`+0.0262`** | **0.8119** | **0.6377** | **0.3265** | **0.8908** | **518.9** |
| 8 | 0.6118 | 0.7705 | 0.8077 | 0.7823 | 0.6187 | `+0.0266` (`+0.0004` vs Ep 7) | 0.8100 | 0.6364 | 0.3316 | 0.8881 | 505.0 |

---

## 3. Best Epoch Selection & Validation Summary

- **Selected Best Checkpoint:** **Epoch 7** (`reports/models/phase06_bigru_30k_cpu_extended/best_bigru_model.pt`, SHA-256 `d69e3b986858d88c...`)
- **Selected Validation Metrics (`85,268` unchanged reviews):**
  - **Validation Macro-F1:** **`0.6183`** (`0.618316`) — **`+0.0262` improvement** over Epoch 5 (`0.5921`)
  - **Validation Weighted-F1:** `0.8119` (`0.811908`)
  - **Validation Accuracy:** `0.7896` (`0.789640`)
  - **Per-Class Validation F1:** `Negative = 0.6377`, `Neutral = 0.3265`, `Positive = 0.8908`
  - **Validation Loss:** `0.8184` | **Overall Validation Error Rate:** `21.04%` (`17,937 / 85,268` errors)
- **Epoch 7 vs. Epoch 8 Selection Note:** Epoch 8 reached `Val Macro-F1 = 0.6187` (`+0.0004` above Epoch 7's `0.6183`), which is strictly below `early_stopping_min_delta = 0.0005`, while `Val Accuracy` dropped from `0.7896` to `0.7823` and `Val Weighted-F1` dropped from `0.8119` to `0.8100` as the train–val loss gap widened (`0.6118` train vs. `0.8077` val). Under the configured selection rule, **Epoch 7** was retained as `best_bigru_model.pt` (`checkpoint_epoch_08.pt` is preserved separately).

---

## 4. Final Held-Out Test Metrics (Best Epoch 7 — Evaluated Once)

Evaluated strictly once on the unchanged `85,268`-row held-out test set after epoch selection (`test_used_for_tuning_or_selection = False`):

- **Test Macro-F1:** **`0.6077`** (`0.607742`)
- **Test Weighted-F1:** `0.8048` (`0.804760`)
- **Test Accuracy:** `0.7806` (`0.780562`)
- **Test Loss:** `0.8230` (`0.822974`) | **Inference Time:** `87.55s`
- **Per-Class Test Breakdown:**
  - **Negative** (`12,305`): Precision `0.6039`, Recall `0.6352`, F1 **`0.6191`**
  - **Neutral** (`6,396`): Precision `0.2353`, Recall `0.4917`, F1 **`0.3183`**
  - **Positive** (`66,567`): Precision `0.9430`, Recall `0.8352`, F1 **`0.8858`**
- **Test Error Breakdown:** `18,711 / 85,268` errors (`21.94%` error rate); top confusion pair `Positive -> Neutral` (`7,447` errors, `39.80%` of all test errors).
- **Reloaded Inference Verification (`DeepLearningPredictor.from_artifacts`):** All 3 sanity reviews predicted cleanly (`Positive` `0.9998`, `Negative` `0.9967`, `Neutral` `0.9791`).

---

## 5. Comparison: Original 5-Epoch vs. Extended 8-Epoch Experiment

| Metric (`85,268` Val / `85,268` Test) | Original 5-Epoch (`best_epoch=5`) | Extended 8-Epoch (`best_epoch=7`) | Delta (Extended − Original) |
|---|---:|---:|---:|
| **Validation Macro-F1 (Primary)** | 0.5921 | **0.6183** | **`+0.0262`** |
| Validation Weighted-F1 | 0.7880 | **0.8119** | `+0.0239` |
| Validation Accuracy | 0.7564 | **0.7896** | `+0.0332` |
| Validation Neg / Neu / Pos F1 | 0.5974 / 0.3096 / 0.8692 | **0.6377 / 0.3265 / 0.8908** | `+0.0403 / +0.0169 / +0.0216` |
| **Held-Out Test Macro-F1** | 0.5863 | **0.6077** | **`+0.0214`** |
| Held-Out Test Weighted-F1 | 0.7834 | **0.8048** | `+0.0214` |
| Held-Out Test Accuracy | 0.7506 | **0.7806** | `+0.0300` |
| Held-Out Test Neg / Neu / Pos F1 | 0.5852 / 0.3081 / 0.8657 | **0.6191 / 0.3183 / 0.8858** | `+0.0339 / +0.0102 / +0.0201` |

*Context only (non-equivalent training scopes):* On `7.54%` of the training split (`30,000` rows), extended `BiGRU` (`Val Macro-F1 = 0.6183`) exceeded full-dataset `EmbeddingPoolingMLP` (`0.6045`) while remaining below full-dataset `TextCNN` (`0.6485`) and Phase 05 `LinearSVC` (`0.7119`). Direct ranking across `30K` vs. `398K` training sets is invalid.

---

## 6. Training Duration

- **Epochs 1–5 (Session 1):** `2,518.16s` (`41.97 min`)
- **Epochs 6–8 (Session 2, resumed):** `1,543.64s` (`25.73 min`: Ep 6 `519.3s`, Ep 7 `518.9s`, Ep 8 `505.0s`)
- **Cumulative 8-Epoch Training Time:** `4,061.80s` (`67.70 min`) on CPU (`2` threads)
- **Session 2 Total Pipeline Time (including data load, test eval, plots):** `1,653.92s` (`27.57 min`)

---

## 7. Checkpoint & Artifact Paths

- **Original 5-Epoch Checkpoints (untouched, SHA-256 verified):** `reports/models/phase06_bigru_30k_cpu/` (`best_bigru_model.pt`, `latest_checkpoint.pt`)
- **Verified Epoch 5 Backup:** `reports/models/phase06_bigru_30k_cpu_backup_ep5/` (`best_bigru_model.pt`, `latest_checkpoint.pt`, `dl_vocabulary.json`, `training_log.jsonl`, `original_ep5_sha256_manifest.json`)
- **Extended 8-Epoch Checkpoints (gitignored):** `reports/models/phase06_bigru_30k_cpu_extended/`
  - Best selected model (Epoch 7): `reports/models/phase06_bigru_30k_cpu_extended/best_bigru_model.pt`
  - Per-epoch recoverable snapshots: `checkpoint_epoch_06.pt`, `checkpoint_epoch_07.pt`, `checkpoint_epoch_08.pt`, `latest_checkpoint.pt`
  - Vocabulary & predictions: `dl_vocabulary.json`, `training_log.jsonl`, `best_bigru_{val,test}_{predictions,probabilities}.npy`, `{train_subset,val,test}_ids.npy`
- **Extended Reports & Figures:** `reports/experiments/phase06_bigru_30k_cpu_extended/`
  - `phase06_bigru_30k_summary.json`, `phase06_bigru_30k_epoch_history.csv`, `phase06_bigru_30k_context_comparison.csv`, `06_bigru_30k_learning_curves.png`, `06_bigru_30k_confusion_matrices.png`, `phase06_bigru_30k_extended_report.md`

---

## 8. Errors, Limitations & Stopping Recommendation

- **Errors:** None (`exit code 0`, zero NaNs, zero leakage, zero mutations to original 5-epoch artifacts).
- **Limitations:**
  1. Trained on `30,000` reviews (`7.54%` of training data, `vocab_size = 19,593`, val OOV `0.97%`); cannot be treated as a full-dataset benchmark.
  2. Validation loss (`0.8184` at Ep 7, `0.8077` at Ep 8) plateaued above Epoch 4–5's minimum (`0.7996`), while training loss fell to `0.6118` — clear onset of overfitting on the 30K subset.
  3. Validation Macro-F1 flattened between Epoch 7 (`0.6183`) and Epoch 8 (`0.6187`, `+0.0004 < min_delta`) while Validation Accuracy declined (`0.7896 -> 0.7823`).
- **Recommendation:** **STOP** further CPU epochs on the 30K subset — Epoch 7 represents the peak generalization point before overfitting dominates. Any further BiGRU gain requires training on the full `397,918`-row split on a CUDA GPU rather than additional epochs on 30K rows.
