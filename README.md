# Amazon Reviews Sentiment Analysis — NLP Academic Project

Collaborative academic NLP project for analyzing Amazon customer reviews and building sentiment classification models across Traditional ML, Deep Learning, and Transformer architectures.

## Team & Phase Ownership

| Member                         | Role / Scope                                                                                      |
| ------------------------------ | ------------------------------------------------------------------------------------------------- |
| **Khaled** (Team Leader) | Project architecture, code review, evaluation, final ML engineering & delivery                    |
| **Nada**                 | **Phase 01** (Data Access & Understanding) & **Phase 02** (Exploratory Data Analysis) |
| **Ahmed**                | Phase 03 — Label Engineering & Data Splitting                                                    |
| **Yasmin**               | Phase 04 — Text Preprocessing & Feature Engineering                                              |
| **Fatma**                | Phase 05–06 — Baseline & Traditional Machine Learning                                           |
| **Mazhar**               | Phase 07–08 — Deep Learning & Transformers                                                      |

## Dataset Source & Reproducibility

The project uses the public Amazon Customer Reviews dataset hosted on Hugging Face Hub and loaded centrally through [`src/data/loader.py`](src/data/loader.py) using configuration in [`configs/data_config.yaml`](configs/data_config.yaml):

- **Hugging Face Repository:** `nadammdouh/amazon-reviews-dataset` (`repo_type: dataset`)
- **Source File:** `Amazon Customer Reviews.csv` (301,472,546 bytes / ~287.51 MB)
- **Pinned Revision (Immutable Commit SHA):** `21a29ac81a1accede2625f4fd773a51e5df9d2d1`
- **Verified SHA-256:** `414428bdb3418c3d7d0acbf8aa9bccd808616938fa3e36e1fda218cc2d47af8a`
- **Verified Dimensions:** `568,454` rows × `10` columns
- **Caching:** Files are stored in the local Hugging Face cache (never committed to Git). No API token is required for public access.

Full schema, data quality findings, and EDA documentation are maintained in [`docs/dataset_documentation.md`](docs/dataset_documentation.md).

## Final Selected Model & Cross-Family Results

> **Status: FINALIZED (Phases 01–10 Executed).** Selection is based strictly on **Validation Macro-F1** within `full_dataset` scope (`85,268` val reviews); held-out test metrics were evaluated once after selection froze (`test_metrics_used_in_selection = False`).

| Scope / Designation | Model | Phase | Val Macro-F1 | Val Accuracy | Final Test Macro-F1 | Final Test Accuracy |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Final Selected / Best Traditional ML** | **Linear SVM (`linear_svc__tuned`)** | Phase 05 | **0.7117** | **0.8818** | **0.7105** (`n=85,268`) | **0.8784** |
| **Best Deep Learning** (`full_dataset`) | **Bidirectional GRU (`bigru`)** | Phase 06 | **0.7046** | **0.8616** | `0.7013` (`n=85,268`) | `0.8564` |
| **Best Transformer** (`controlled_sample` `50K/10K/10K`) | **DistilBERT Baseline (`p07_distilbert_baseline`)** | Phase 07 | **0.6995** | **0.8877** | `0.7148` (`n=10,000`) | `0.8944` |
| **Best Fine-Tuned Transformer** (`50K/10K/10K`) | **DistilBERT Full Cosine Weighted (`p08_exp3`)** | Phase 08 | `0.6892` | `0.8350` | `0.6971` (`n=10,000`) | `0.8381` |

- **Final Academic Report:** [`reports/final_project_report.md`](reports/final_project_report.md)
- **Final Model Manifest:** [`reports/metrics/final_model_manifest.json`](reports/metrics/final_model_manifest.json)
- **Unified Master Showcase Notebook:** [`notebooks/master_project_showcase.ipynb`](notebooks/master_project_showcase.ipynb)
- **Cross-Phase Docs:** [`docs/phase05_traditional_ml.md`](docs/phase05_traditional_ml.md) · [`docs/phase06_deep_learning.md`](docs/phase06_deep_learning.md) · [`docs/phase07_distilbert_baseline.md`](docs/phase07_distilbert_baseline.md) · [`docs/phase08_transformer_finetuning.md`](docs/phase08_transformer_finetuning.md) · [`docs/phase09_error_analysis.md`](docs/phase09_error_analysis.md) · [`docs/phase10_final_evaluation.md`](docs/phase10_final_evaluation.md)

### Load Final Selected Model for Inference

```python
from src.pipeline.inference import UnifiedSentimentPredictor

predictor = UnifiedSentimentPredictor.from_final_manifest(
    manifest_path="reports/metrics/final_model_manifest.json"
)
result = predictor.predict([
    "Delicious fresh coffee, rich flavor and fast delivery!",
    "Terrible stale taste and broken lid. Complete waste of money.",
    "It is okay, average flavor for the price, nothing special.",
])
print(result["records"])  # LinearSVC outputs decision margins (not probabilities)
```

### Restore Pre-Trained Checkpoints (GitHub Release)

All trained checkpoints (`Phase 05 LinearSVC`, `Phase 06 BiGRU`, `Phase 07 DistilBERT baseline`, `Phase 08 DistilBERT fine-tuned`, `Phase 10 final_selected`) are published at [**`v1.0-checkpoints`**](https://github.com/Kha1edAyman/NLP-Academic-Project-/releases/tag/v1.0-checkpoints) (`487 MB`, SHA-256 `450126e9a6d95e367b3898c8f44dad1c8b94cd993bef01502696245ec416c677`):

```bash
gh release download v1.0-checkpoints -p 'nlp_checkpoints_v1.0.tar.gz*'
sha256sum -c nlp_checkpoints_v1.0.tar.gz.sha256
tar -xzf nlp_checkpoints_v1.0.tar.gz
```

*(Note: `DataSet/` regenerates in ~5 min via `python3 scripts/run_phase03.py && python3 scripts/run_phase04.py`.)*

## Quickstart

### 1. Create a Virtual Environment & Install Dependencies

Runtime dependencies (data access, validation, EDA, labeling, and splitting):

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Development & testing dependencies (adds `pytest` and Jupyter notebook execution tools without polluting production requirements):

```bash
pip install -r requirements-dev.txt
```

### 2. Load & Validate the Dataset

```python
from src.data.loader import load_dataset
from src.data.validation import validate_dataset

df = load_dataset(verify_checksum=True)
result = validate_dataset(df)
print(result.summary())
```

### 3. Run Phase 03 (Label Engineering & Data Splitting)

```bash
python scripts/run_phase03.py
```

### 4. Run Automated Tests

Tests use small synthetic DataFrames and do not download the full Hugging Face dataset:

```bash
# With pytest (installed via requirements-dev.txt)
pytest -v

# Or using Python's built-in unittest runner
python -m unittest discover -s tests -v
```

### 5. Completed Deliverables (Phases 01–06; Provisional Selection Recorded)

- **Data Loader & Checksum Utilities:** `src/data/loader.py`
- **Reusable Data Validation Module:** `src/data/validation.py`
- **Phase 03 Labeling, Splitting & Pipeline:** `src/data/labeling.py`, `src/data/splitting.py`, `src/data/phase03_pipeline.py`, `scripts/run_phase03.py`
- **Phase 04 Preprocessing & Feature Engineering:** `src/preprocessing/`, `src/features/vectorizer.py`, `scripts/run_phase04.py`
- **Phase 05 Traditional ML:** `src/models/{model_training,model_selection,model_evaluation,traditional_ml}.py`, `scripts/run_phase05.py`, `configs/model_config.yaml`, `docs/phase05_traditional_ml.md`
- **Phase 06 Deep Learning (PyTorch):** `src/models/{dl_data,dl_architectures,deep_learning}.py`, `scripts/run_phase06.py`, `scripts/run_phase06_bigru_controlled.py`, `configs/deep_learning_config.yaml`, `docs/phase06_deep_learning.md`
- **Data Configuration (Pinned Revision, Schema, Labeling & Splitting):** `configs/data_config.yaml`
- **Notebooks:** `notebooks/01_data_understanding.ipynb`–`06_deep_learning.ipynb` (executed); `07_transformer_baseline.ipynb`–`10_final_model_comparison.ipynb` (pending execution)
- **Documentation:** `docs/dataset_documentation.md`, `docs/phase03_label_engineering_and_splitting.md`, `docs/phase04_preprocessing_and_feature_engineering.md`, `docs/phase05_traditional_ml.md`, `docs/phase06_deep_learning.md`, `docs/architecture.md`
- **Unit & Integration Tests:** `tests/test_data.py`, `tests/test_phase03.py`, `tests/test_preprocessing.py`, `tests/test_traditional_ml.py`, `tests/test_deep_learning.py`, `tests/test_transformers.py`, `tests/test_error_analysis.py`, `tests/test_pipeline.py`, `tests/test_models.py`
- **Generated Figures, Reports & Summary Metrics:** `reports/figures/`, `reports/metrics/`, `reports/current_model_comparison.md`, and `reports/metrics/current_best_model_summary.json`
