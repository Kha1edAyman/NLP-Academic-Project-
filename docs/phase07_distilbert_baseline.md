# Phase 07 Documentation — DistilBERT Baseline

- **Project:** Amazon Customer Reviews Sentiment Analysis (`NLP-Academic-Project-`)
- **Phase:** Phase 07 — Pretrained Transformer Baseline (`distilbert-base-uncased`)
- **Configuration:** [`configs/transformer_config.yaml`](../configs/transformer_config.yaml) (`phase07`)
- **Source Module:** [`src/models/transformers.py`](../src/models/transformers.py)
- **CLI Entrypoint:** [`scripts/run_phase07.py`](../scripts/run_phase07.py)
- **Notebook:** [`notebooks/07_transformer_baseline.ipynb`](../notebooks/07_transformer_baseline.ipynb)
- **Automated Tests:** [`tests/test_transformers.py`](../tests/test_transformers.py)

---

## 1. Design & Configuration (Tesla T4 CUDA)

Per the documented repository specification (`configs/transformer_config.yaml`), Phase 07 implements the unweighted full fine-tuning baseline of `distilbert-base-uncased` (`num_labels = 3`: `0 = Negative`, `1 = Neutral`, `2 = Positive`):

- **Input Column:** Raw `Text` with HTML stripping and whitespace normalization (`prepare_transformer_text`).
- **Tokenization:** Native `AutoTokenizer` (WordPiece), `max_seq_len = 128`, dynamic mini-batch padding.
- **Optimization:** `AdamW` (`lr = 3e-5`, `weight_decay = 0.01`), linear warmup (`warmup_ratio = 0.06`) + linear decay, `grad_clip_norm = 1.0`, `use_class_weights = false`, **`fp16` AMP (`use_amp = true`)**.
- **Data Scope (`controlled_sample`, deterministic stratified cap matched with Phase 08):** `50,000` train / `10,000` val / `10,000` test (`0` ID/group overlap; `test_used_for_tuning_or_selection = False`).
  - *Runtime note:* On the Tesla T4, worst-case full `397,918`-row training (`L=128`, `bs=64`, `fp16` AMP) takes ~`15.3 min/epoch` (~`2.5+ hr` across Phases 07 & 08). Using matched `50K / 10K / 10K` splits enables clean apple-to-apple comparison between Phases 07 and 08 within a Colab session while clearly flagging the scope as `controlled_sample` relative to full-dataset Phases 05–06.

---

## 2. Verified Experiment Results (`reports/metrics/phase07_transformer_baseline_summary.json`)

- **Device:** Tesla T4 CUDA (`fp16` AMP), total pipeline runtime `421.74s` (`train_time_sec = 374.79s`).
- **Epoch History (`reports/metrics/phase07_epoch_history.csv`):**
  - Epoch 1/2: `train_loss = 0.3780`, `val_loss = 0.3014`, `val_f1_macro = 0.6745`, `val_accuracy = 0.8849` (`180.7s`)
  - **Epoch 2/2 (Best):** `train_loss = 0.2283`, `val_loss = 0.3082`, **`val_f1_macro = 0.6995`**, **`val_accuracy = 0.8877`** (`193.5s`)
- **Validation Metrics (`10,000` rows):** Macro-F1 **`0.6995`** (`0.699485`), Weighted-F1 **`0.8810`** (`0.881041`), Accuracy **`0.8877`**, Macro Precision `0.7247`, Macro Recall `0.6844`, Loss `0.3082`.
  - Per-Class Validation F1: Negative **`0.7579`**, Neutral **`0.3895`**, Positive **`0.9510`**.
- **Held-Out Test Metrics (`10,000` rows, evaluated once):** Macro-F1 **`0.7148`** (`0.714766`), Weighted-F1 **`0.8889`** (`0.888851`), Accuracy **`0.8944`**, Macro Precision `0.7340`, Macro Recall `0.7028`, Loss `0.3027`.
  - Per-Class Test F1: Negative **`0.7923`**, Neutral **`0.3981`**, Positive **`0.9538`**.

### Key Takeaway
Even unweighted on just `12.6%` of the training data, `DistilBERT` achieves strong polarity discrimination (`0.9510` Pos / `0.7579` Neg val; `0.8877` acc), with the minority **Neutral** class (`0.3895` val F1) driving the gap to Macro-F1 — directly motivating Phase 08's train-only class weighting and fine-tuning strategy sweep.

---

## 3. Artifacts

- **Tracked Metrics:** `reports/metrics/phase07_transformer_baseline_summary.json`, `reports/metrics/phase07_epoch_history.csv`
- **Tracked Figures:** `reports/figures/07_transformer_baseline_learning_curves.png`, `reports/figures/07_transformer_baseline_confusion_matrix.png`
- **Local Checkpoint (gitignored under `reports/models/phase07/`):** `checkpoint/{config.json,model.safetensors,tokenizer.json,tokenizer_config.json}` (`257 MB`), `transformer_metadata.json`, `{val,test}_{ids,predictions,probabilities}.npy`.
- **Reproduce / Inference:**
  ```bash
  python3 scripts/run_phase07.py --local-files-only
  python3 scripts/run_phase07.py --predict-text "Great coffee, fresh aroma, fast delivery!" --device cpu
  ```
