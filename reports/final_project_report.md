# Final Project Report — Amazon Customer Reviews 3-Class Sentiment Analysis

**Repository:** `NLP-Academic-Project-` | **Dataset:** `nadammdouh/amazon-reviews-dataset` (pinned revision `21a29ac81a1accede2625f4fd773a51e5df9d2d1`)  
**Task:** 3-class sentiment classification (`0 = Negative`, `1 = Neutral`, `2 = Positive`)  
**Final Selected Model:** **`LinearSVC` (`linear_svc__tuned`, Phase 05)** — `Val Macro-F1 = 0.7117`, **`Final Test Macro-F1 = 0.7105`**, `Test Acc = 0.8784` (`n = 85,268`)

---

## 1. Abstract

This project builds, audits, and compares an end-to-end, leakage-safe 3-class sentiment classification pipeline on `568,454` Amazon Customer Reviews across three modeling paradigms: **Traditional Machine Learning** (Phase 05: Naive Bayes, Logistic Regression, LinearSVC on `100K` sparse TF-IDF n-grams), **Deep Learning** (Phase 06: PyTorch `EmbeddingPoolingMLP`, `Multi-Scale TextCNN`, and `Bidirectional GRU` trained from scratch on a Tesla T4 GPU), and **Pretrained Transformers** (Phases 07–08: `distilbert-base-uncased` baseline and 3 fine-tuning strategies). Using deterministic stratified group splitting (`397,918` train / `85,268` val / `85,268` test; zero ID/group leakage) and **Validation Macro-F1** strictly for model selection, **`linear_svc__tuned`** achieved the strongest full-dataset validation score (`0.7117` Macro-F1, `0.8818` Accuracy) and generalized reliably to the held-out test split (`0.7105` Macro-F1, `0.8784` Accuracy). Full-dataset `BiGRU` achieved a close second (`0.7046` val / `0.7013` test Macro-F1) with the highest minority **Neutral** F1 (`0.4321` val / `0.4317` test), while `distilbert-base-uncased` trained on just `12.6%` of the training split (`50K` rows) already reached `0.6995` val / `0.7148` test Macro-F1 (`0.8877` / `0.8944` Accuracy).

---

## 2. Introduction & Problem Definition

Online product reviews exhibit severe class imbalance and nuanced sentiment polarity—especially in 3-star reviews that mix praise and criticism. The objective is to classify each review into:
- **`0 = Negative`** (`Score ∈ {1, 2}`: `82,037` rows, **`14.43%`**)
- **`1 = Neutral`** (`Score = 3`: `42,640` rows, **`7.50%`**)
- **`2 = Positive`** (`Score ∈ {4, 5}`: `443,777` rows, **`78.07%`**)

Because a majority-class dummy classifier achieves `78.07%` accuracy while scoring `0.00` F1 on Negative and Neutral (`0.2923` Macro-F1), **Macro-F1** is used as the primary evaluation and selection metric throughout.

---

## 3. Dataset, EDA, Labeling & Splitting (Phases 01–03)

- **Source:** Hugging Face `nadammdouh/amazon-reviews-dataset`, file `Amazon Customer Reviews.csv` (`301,472,546` bytes, SHA-256 `414428bdb3418c3d7d0acbf8aa9bccd808616938fa3e36e1fda218cc2d47af8a`).
- **Dimensions:** `568,454 × 10` rows (0 excluded during labeling).
- **Splitting (`stratified_group_proportional`):** Groups normalized texts (`text_group_id`) strictly within a single split so duplicate/near-duplicate reviews never leak across train/val/test.
  - Train: `397,918` (`70.00%`, `275,221` groups) — Neg `14.43%` / Neu `7.50%` / Pos `78.07%`
  - Val: `85,268` (`15.00%`, `58,976` groups) — Neg `14.43%` / Neu `7.50%` / Pos `78.07%`
  - Test: `85,268` (`15.00%`, `58,976` groups) — Neg `14.43%` / Neu `7.50%` / Pos `78.07%`
- **Integrity:** `0` ID overlaps, `0` group overlaps; `46` conflicting-label normalized groups (`167` rows) kept intact inside single splits (`PASSED_WITH_WARNINGS`).

---

## 4. Preprocessing & Feature Engineering (Phase 04)

- **Cleaning:** Deterministic HTML stripping, contraction expansion, elongation handling, and negation preservation (`cleaned_text`), while preserving raw `Text` for Transformer tokenization.
- **TF-IDF (Train-Only Fit):** `100,000` unigram+bigram CSR `float32` features (`0` leaked terms):
  - `X_train`: `(397,918, 100,000)`, `nnz = 45,482,562` (`99.8857%` sparse)
  - `X_val`: `(85,268, 100,000)`, `nnz = 9,603,096` (`99.8874%` sparse)
  - `X_test`: `(85,268, 100,000)`, `nnz = 9,620,592` (`99.8872%` sparse)

---

## 5. Modeling Methodologies (Phases 05–08)

1. **Phase 05 — Traditional ML (CPU, Full `397,918 × 100K` CSR):** `DummyClassifier` floor, `MultinomialNB`, `ComplementNB`, `LogisticRegression` (`saga`), and `LinearSVC` (LIBLINEAR squared-hinge margin solver). Validation-only selection (`test_set_touched = False`). Winner: `linear_svc__tuned` (`C=0.1, class_weight="balanced"`). Note: on Colab's 2 vCPUs, `"balanced"` was omitted from `logistic_regression.param_grid` (previously non-converging and outperformed by unweighted `C=2.0`); original full-grid metrics are archived in `reports/experiments/phase05_original_reference/`.
2. **Phase 06 — Deep Learning (PyTorch, Tesla T4 CUDA, Full `397,918` Train):** Train-only `SequenceVocabulary` (`30,000` tokens, `min_freq = 2`, `max_seq_len = 160`), inverse-frequency class-weighted `CrossEntropyLoss`, `AdamW`, gradient clipping (`1.0`), `epochs = 8`, `early_stopping_patience = 2`. Evaluated `EmbeddingPoolingMLP`, `Multi-Scale TextCNN` (`k ∈ {3,4,5}`), and **`Bidirectional GRU`**. Original 3-epoch Apple Silicon MPS baseline (`text_cnn` `0.6485`) is archived in `reports/experiments/phase06_mps_baseline/`.
3. **Phase 07 — DistilBERT Baseline (`distilbert-base-uncased`, Tesla T4 `fp16` AMP):** Unweighted full fine-tuning (`lr = 3e-5`, linear warmup+decay, 2 epochs, `max_seq_len = 128`, dynamic padding) on a deterministic `50,000 / 10,000 / 10,000` stratified split (`controlled_sample`).
4. **Phase 08 — Advanced Transformer Fine-Tuning (`50K / 10K / 10K`, Tesla T4 `fp16` AMP):** Compared three class-weighted, cosine-scheduled strategies on the exact Phase 07 split: `frozen_encoder` (`0.89%` trainable), `partial_last_k` top-2 layers (`22.06%` trainable, `5×` head LR), and `full_finetune` (`100%` trainable, `2×` head LR, `grad_accum = 2`).

---

## 6. Hardware & Software Environment

- **Hardware:** Google Colab Linux, **NVIDIA Tesla T4 (`15,360 MiB` VRAM)**, `2` vCPUs, `12 GiB` RAM, `113 GiB` disk.
- **Software:** Python `3.13.18`, PyTorch `2.14.1+cu130` (`CUDA 13.0`), `transformers 5.24.1`, `safetensors 0.8.0`, `scikit-learn 1.6.1`, `pandas 2.2.3`, `numpy 2.4.6`, `scipy 1.16.3`, `pyarrow 23.0.1`.

---

## 7. Experimental Results & Consolidated Comparison

### A. Full-Dataset Scope (`397,918` Train / `85,268` Val / `85,268` Test)

| Phase | Model / Run ID | Device | Best Ep | Val Macro-F1 | Val Accuracy | Val Neu F1 | Test Macro-F1 | Test Accuracy | Train Time |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **05** | **`linear_svc__tuned`** *(Selected Final)* | CPU | — | **0.7117** | **0.8818** | 0.4254 | **0.7105** | **0.8784** | `81.00s` |
| **06** | **`bigru`** *(Best DL)* | T4 CUDA | 7 / 8 | 0.7046 | 0.8616 | **0.4321** | 0.7013 | 0.8564 | `840.20s` |
| 05 | `logistic_regression__tuned` | CPU | — | 0.6892 | **0.8871** | 0.3586 | — | — | `38.66s` |
| 05 | `complement_nb__tuned` | CPU | — | 0.6653 | 0.8459 | 0.3532 | — | — | `0.41s` |
| 06 | `text_cnn` *(early stopped)* | T4 CUDA | 5 / 7 | 0.6630 | 0.8218 | 0.3775 | — | — | `215.29s` |
| 05 | `multinomial_nb__tuned` | CPU | — | 0.6585 | 0.8283 | 0.3600 | — | — | `0.41s` |
| 06 | `embedding_avg_mlp` | T4 CUDA | 7 / 8 | 0.6462 | 0.8149 | 0.3521 | — | — | `109.42s` |
| 05 | `dummy_most_frequent__baseline` | CPU | — | 0.2923 | 0.7807 | 0.0000 | — | — | `0.02s` |

### B. Controlled-Sample Transformer Scope (`50,000` Train / `10,000` Val / `10,000` Test — *Non-Equivalent to 398K*)

| Phase | Experiment ID | Strategy | Trainable % | Best Ep | Val Macro-F1 | Val Accuracy | Val Neu F1 | Test Macro-F1 | Test Accuracy | Train Time |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **07** | **`p07_distilbert_baseline`** *(Scope Winner)* | `full_finetune` (unweighted) | 100.00% | 2 / 2 | **0.6995** | **0.8877** | 0.3895 | **0.7148** | **0.8944** | `374.79s` |
| **08** | **`p08_exp3_full_cosine_weighted`** *(P08 Winner)* | `full_finetune` (weighted, cosine) | 100.00% | 2 / 2 | 0.6892 | 0.8350 | **0.4079** | 0.6971 | 0.8381 | `375.92s` |
| 08 | `p08_exp2_partial_top2_weighted` | `partial_last_k` (top-2, weighted) | 22.06% | 3 / 3 | 0.6779 | 0.8249 | 0.3949 | — | — | `381.32s` |
| 08 | `p08_exp1_frozen_encoder` | `frozen_encoder` (weighted) | 0.89% | 2 / 3 | 0.6169 | 0.7874 | 0.3214 | — | — | `318.77s` |

---

## 8. Comprehensive Error Analysis (Phase 09)

- **Hardest class across every model:** **`Neutral`** (`36.27%–67.33%` error rate).
- **Precision/recall trade-off under class weighting:** Unweighted `p07_distilbert_baseline` achieves the lowest overall error rate (`11.23%`) and Positive error (`3.51%`), with `Neutral -> Positive` as its top confusion (`25.47%` of errors). Adding inverse-frequency class weights (`bigru`, `p08_exp3`) drops Neutral error sharply (to `36.27%` in `p08_exp3`) but flips the dominant error to `Positive -> Neutral` (`47.94%` of errors).
- **Calibration (softmax models only):** `ECE = 0.0272` (`BiGRU`), `0.0339` (`p07_distilbert`), `0.0434` (`p08_exp3`). `LinearSVC` returns uncalibrated decision margins (reported honestly, never as probabilities).
- **Cross-family agreement (`10,000` aligned validation IDs):** Unanimous **`78.03%`**, all 4 correct **`75.14%`**, all 4 wrong **`4.30%`**.

---

## 9. Final Model Selection & Test Verification (Phase 10)

Selected strictly by **`val_f1_macro`** within `full_dataset` scope (`prefer_full_dataset_scope = true`, zero test-set leakage):
- **Winner:** **`linear_svc__tuned`** (`C=0.1, class_weight="balanced"`, `100K` TF-IDF)
- **Final Held-Out Test (`85,268` rows, evaluated once):** Macro-F1 **`0.7105`**, Weighted-F1 **`0.8786`**, Accuracy **`0.8784`**.
  - Per-class test F1: Negative **`0.7575`** (`12,305`), Neutral **`0.4300`** (`6,396`), Positive **`0.9441`** (`66,567`).
  - Inference latency: `0.085s` for all `85,268` test reviews (`~1M reviews/sec` matrix batch).
  - Reloaded `UnifiedSentimentPredictor.from_final_manifest()` smoke test passed on Positive, Negative, and Neutral examples.

---

## 10. Discussion, Limitations & Conclusion

- **Why `LinearSVC` wins today:** High-dimensional unigram+bigram lexical features with exact `class_weight="balanced"` margin optimization match `85K`-scale generalization (`0.7105` test Macro-F1) in just `81s` CPU training and sub-second batch inference.
- **Why Transformers remain promising:** `DistilBERT` trained on only `12.6%` of the data (`50K` rows) already reached `0.7148` test Macro-F1 on its `10K` test split; **full-dataset `398K` DistilBERT/RoBERTa fine-tuning** (with moderated class weights or threshold tuning rather than raw inverse-frequency weights) is the clearest path past `0.75+` Macro-F1.
- **Key Limitations:**
  1. Transformer phases used a `50K / 10K / 10K` controlled sample due to T4 runtime (~`15.3 min/epoch` worst-case on full `398K`), so they cannot directly supersede full-dataset `LinearSVC` in Phase 10's strict scope policy.
  2. `LinearSVC` produces uncalibrated decision margins rather than probabilities.
  3. All dataset binaries and model checkpoints (`.joblib`, `.pt`, `.safetensors`) are gitignored and reside locally on this Colab runtime (Google Drive not mounted).
  4. `Neutral` (`7.50%`) remains difficult due to inherent rating ambiguity (3-star mixed reviews).

---

## 11. Reproducibility Instructions

```bash
pip install -r requirements.txt -r requirements-dev.txt
python3 scripts/run_phase03.py          # Download pinned HF CSV & build splits
python3 scripts/run_phase04.py          # Clean text & build 100K TF-IDF matrices
python3 scripts/run_phase05.py          # Train & persist LinearSVC
python3 scripts/run_phase06.py          # Train & persist BiGRU/TextCNN/MLP (CUDA)
python3 scripts/run_phase07.py          # Train & persist DistilBERT baseline
python3 scripts/run_phase08.py          # Train & persist Phase 08 winner
python3 scripts/run_phase09.py          # Run cross-family error analysis
python3 scripts/evaluate_model.py       # Final comparison, test eval & manifest
python3 -m unittest discover -s tests -v
```
