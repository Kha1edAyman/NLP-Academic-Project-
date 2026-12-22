# Phase 08 Documentation — Advanced Transformer Fine-Tuning

- **Project:** Amazon Customer Reviews Sentiment Analysis (`NLP-Academic-Project-`)
- **Phase:** Phase 08 — Multi-Strategy Transformer Fine-Tuning (`distilbert-base-uncased`)
- **Configuration:** [`configs/transformer_config.yaml`](../configs/transformer_config.yaml) (`phase08`)
- **Source Module:** [`src/models/transformers.py`](../src/models/transformers.py)
- **CLI Entrypoint:** [`scripts/run_phase08.py`](../scripts/run_phase08.py)
- **Notebook:** [`notebooks/08_transformers.ipynb`](../notebooks/08_transformers.ipynb)

---

## 1. Controlled Fine-Tuning Strategies (`50K / 10K / 10K`, `fp16` AMP)

Using the **exact same deterministic stratified split** as Phase 07 (`50,000` train / `10,000` val / `10,000` test, `max_seq_len = 128`, `batch_size = 64`, `eval_batch_size = 256`, Tesla T4 CUDA, `use_amp = true`), Phase 08 evaluated three class-weighted, cosine-scheduled strategies:

1. **`p08_exp1_frozen_encoder` (`frozen_encoder`):** Freeze entire encoder (`0.89%` trainable params, `592,899 / 66,955,779`), train classification head only (`lr = 1e-3`, 3 ep).
2. **`p08_exp2_partial_top2_weighted` (`partial_last_k`):** Unfreeze top-2 encoder layers + head (`22.06%` trainable params, `14,768,643`), discriminative LR (`encoder = 3e-5`, `head = 5x`), 10% warmup + cosine decay, 3 ep.
3. **`p08_exp3_full_cosine_weighted` (`full_finetune`):** End-to-end fine-tuning (`100%` trainable), discriminative LR (`encoder = 2.5e-5`, `head = 2x`), `grad_accumulation_steps = 2`, 10% warmup + cosine decay, 2 ep.

All three applied inverse-frequency balanced class weights computed strictly from `y_train`.

---

## 2. Unified Phase 07–08 Validation Leaderboard (`10,000` Rows)

Source: [`reports/metrics/phase08_finetuning_experiments.csv`](../reports/metrics/phase08_finetuning_experiments.csv) and [`reports/metrics/phase08_transformer_finetuning_summary.json`](../reports/metrics/phase08_transformer_finetuning_summary.json).

| Rank | Experiment ID | Strategy | Trainable % | Best Ep | Val Macro-F1 | Val Weighted-F1 | Val Acc | Neg F1 | Neu F1 | Pos F1 | Train Time |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `p07_distilbert_baseline` | `full_finetune` (unweighted, linear) | 100.00% | 2 / 2 | **0.6995** | **0.8810** | **0.8877** | **0.7579** | 0.3895 | **0.9510** | `374.79s` |
| **2** | **`p08_exp3_full_cosine_weighted`** *(P08 Winner)* | `full_finetune` (weighted, cosine) | 100.00% | 2 / 2 | **0.6892** | 0.8566 | 0.8350 | 0.7383 | **0.4079** | 0.9216 | `375.92s` |
| 3 | `p08_exp2_partial_top2_weighted` | `partial_last_k` (weighted, cosine) | 22.06% | 3 / 3 | 0.6779 | 0.8479 | 0.8249 | 0.7246 | 0.3949 | 0.9142 | `381.32s` |
| 4 | `p08_exp1_frozen_encoder` | `frozen_encoder` (weighted, cosine) | 0.89% | 2 / 3 | 0.6169 | 0.8100 | 0.7874 | 0.6410 | 0.3214 | 0.8882 | `318.77s` |

### Phase 08 Winner Held-Out Test (`10,000` Rows, Evaluated Once)
- **`p08_exp3_full_cosine_weighted`:** Test Macro-F1 **`0.6971`** (`0.697076`), Test Weighted-F1 **`0.8590`**, Test Accuracy **`0.8381`** (`Neg 0.7562` / **`Neu 0.4143`** / `Pos 0.9207`).

---

## 3. Empirical Insights

1. **Unfreezing Depth Matters:** `frozen_encoder` (`0.6169`) trailed `partial_last_k` (`0.6779`, `+0.0610`) and `full_finetune` (`0.6892`, `+0.0724`), confirming task-specific domain adaptation inside DistilBERT's encoder is essential.
2. **Class-Weighting Trade-Off:** Inverse-frequency weighting boosted **Neutral F1** from `0.3895` (`p07`) to **`0.4079`** (`p08_exp3`, `+0.0184`) and dropped Neutral error rate from `67.3%` to `36.3%`, but inflated `Positive -> Neutral` false positives, reducing Accuracy (`0.8877 -> 0.8350`) and slightly lowering Macro-F1 (`0.6995 -> 0.6892`).

---

## 4. Artifacts & Reproduction

- **Tracked Metrics:** `reports/metrics/phase08_finetuning_experiments.csv`, `reports/metrics/phase08_transformer_finetuning_summary.json`, `reports/metrics/phase08_epoch_history.csv`
- **Tracked Figures:** `reports/figures/08_finetuning_strategy_comparison.png`, `reports/figures/08_best_finetuned_confusion_matrix.png`
- **Local Checkpoint (gitignored under `reports/models/phase08/`):** `checkpoint/`, `transformer_metadata.json`, `{val,test}_{ids,predictions,probabilities}.npy`.
- **Reproduce / Inference:**
  ```bash
  python3 scripts/run_phase08.py --local-files-only
  python3 scripts/run_phase08.py --predict-text "It is okay, average quality for the price, nothing special." --device cpu
  ```
