# Phase 09 Documentation — Comprehensive Error Analysis

- **Project:** Amazon Customer Reviews Sentiment Analysis (`NLP-Academic-Project-`)
- **Phase:** Phase 09 — Cross-Family Error Analysis & Calibration Diagnostics
- **Source Modules:** [`src/evaluation/error_analysis.py`](../src/evaluation/error_analysis.py), [`src/evaluation/metrics.py`](../src/evaluation/metrics.py), [`src/evaluation/visualization.py`](../src/evaluation/visualization.py)
- **CLI Entrypoint:** [`scripts/run_phase09.py`](../scripts/run_phase09.py)
- **Notebook:** [`notebooks/09_error_analysis.ipynb`](../notebooks/09_error_analysis.ipynb)

---

## 1. Per-Model Error Profile & Calibration (`reports/metrics/phase09_error_analysis_summary.json`)

| Model | Val `n` | Macro-F1 | Overall Err Rate | Neg Err % | Neu Err % | Pos Err % | Hardest Class | Top Confusion Pair (% of errors) | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `Phase05_linear_svc` | 85,268 | **0.7117** | 11.82% | **22.37%** | 58.83% | 5.36% | Neutral | `Neutral -> Positive` (`2,141`, 21.24%) | *N/A (decision margins)* |
| `Phase06_bigru` (T4) | 85,268 | 0.7046 | 13.84% | 24.59% | 46.70% | 8.70% | Neutral | `Positive -> Neutral` (`3,940`, 33.38%) | **0.0272** |
| `Phase07_p07_distilbert_baseline` | 10,000 | 0.6995 | **11.23%** | 23.84% | 67.33% | **3.51%** | Neutral | `Neutral -> Positive` (`286`, 25.47%) | 0.0339 |
| `Phase08_p08_exp3_full_cosine_weighted` | 10,000 | 0.6892 | 16.50% | 26.40% | **36.27%** | 12.77% | Neutral | `Positive -> Neutral` (`791`, 47.94%) | 0.0434 |

*Note: `LinearSVC` exposes uncalibrated decision margins (`probability_available = False`); probabilities and ECE are reported strictly for softmax-output models (`BiGRU`, `DistilBERT`).*

---

## 2. Key Diagnostic Findings

1. **Neutral Is Universally the Hardest Class:** Every model exhibits its highest error rate on `Neutral` (`36.27%–67.33%`), reflecting the `7.50%` minority share and inherent lexical overlap of 3-star reviews with mild positive/negative language.
2. **Class-Weighting Shifts the Confusion Axis:** Unweighted models (`p07_distilbert_baseline`) favor precision on the `78.07%` Positive class (`3.51%` Pos error, `Neutral -> Positive` #1 error), whereas inverse-frequency weighted models (`bigru`, `p08_exp3`) aggressively boost Neutral recall (`Neutral` error drops to `36.27%` in `p08_exp3`), flipping the top error to `Positive -> Neutral`.
3. **Strong Probability Calibration:** All three neural models achieve `ECE < 0.05` (`0.0272` BiGRU, `0.0339` P07, `0.0434` P08), with mean confidence substantially higher on correct predictions (`0.91–0.95`) than errors (`0.69–0.71`).
4. **Cross-Model Agreement (`10,000` ID-Aligned Reviews):**
   - **Unanimous prediction:** `78.03%`
   - **All 4 models correct:** `75.14%`
   - **All 4 models wrong:** `4.30%`

---

## 3. Artifacts

- **Tracked Metrics:** `reports/metrics/phase09_error_analysis_summary.json`, `reports/metrics/phase09_representative_errors.csv` (PII-free: no `UserId` or `ProfileName`)
- **Tracked Figures (5):** `09_confusion_matrices_grid.png`, `09_per_class_error_and_f1.png`, `09_confidence_and_calibration.png`, `09_error_rate_by_review_length.png`, `09_model_agreement_matrix.png`
