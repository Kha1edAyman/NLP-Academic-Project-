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

### 5. Completed Deliverables (Phases 01–03)

- **Data Loader & Checksum Utilities:** `src/data/loader.py`
- **Reusable Data Validation Module:** `src/data/validation.py`
- **Phase 03 Labeling, Splitting & Pipeline:** `src/data/labeling.py`, `src/data/splitting.py`, `src/data/phase03_pipeline.py`, `scripts/run_phase03.py`
- **Data Configuration (Pinned Revision, Schema, Labeling & Splitting):** `configs/data_config.yaml`
- **Notebooks:** `notebooks/01_data_understanding.ipynb`, `notebooks/02_eda.ipynb`, `notebooks/03_label_analysis.ipynb`
- **Documentation:** `docs/dataset_documentation.md`, `docs/phase03_label_engineering_and_splitting.md`
- **Unit & Integration Tests:** `tests/test_data.py`, `tests/test_phase03.py`
- **Generated Figures & Summary Metrics:** `reports/figures/` and `reports/metrics/`
