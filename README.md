# Crop Recommendation System

A machine learning project for multi-class classification of 22 crops based on 7 numeric features (soil and environmental parameters).

## Project Overview

This project implements and compares multiple machine learning models for crop recommendation based on soil composition and environmental conditions. The models include K-Nearest Neighbors (with distance-weighted voting), Random Forest, and Multi-Layer Perceptron.

## Team

| Name | Roll number | Role |
|------|-------------|------|
| Hassan Shehzad | 242370098 | Solo project, all phases |

## Dataset

Dataset: Crop Recommendation Dataset by Atharva Ingle (Kaggle)
URL: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
License: Apache License 2.0 (as shown on the Kaggle dataset page)

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/hassanshehzad1/crop-recommendation.git
   cd crop-recommendation
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Download the dataset:
   - Visit the Kaggle dataset page: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
   - Download the dataset file
   - Save it as `data/Crop_recommendation.csv`

4. Install pre-commit hooks (optional):
   ```bash
   pre-commit install
   ```

## Project Structure

```
crop-recommendation/
├── .github/
│   └── workflows/
│       └── ci.yml          # CI/CD configuration
├── .githubworkflows/       # CI/CD configuration (backup)
├── app/
│   └── app.py              # Streamlit web application
├── data/
│   ├── README.md           # Dataset instructions
│   └── Crop_recommendation.csv  # Dataset (gitignored)
├── models/                 # Saved model files
├── notebooks/
│   ├── 01_eda.ipynb        # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb  # Data Preprocessing
│   ├── 03_models.ipynb     # Model Training
│   ├── 04_evaluation.ipynb # Model Evaluation
│   └── 05_error_analysis.ipynb  # Error Analysis
├── reports/
│   └── figures/            # Generated plots and figures
├── scripts/                # Utility scripts
├── src/
│   ├── __init__.py
│   ├── baselines.py        # Baseline models
│   ├── cv.py               # Cross-validation utilities
│   ├── knn.py              # K-Nearest Neighbors
│   ├── metrics.py          # Evaluation metrics
│   ├── mlp.py              # Multi-Layer Perceptron
│   ├── preprocess.py      # Data preprocessing
│   └── random_forest.py    # Random Forest
├── tests/
│   └── test_imports.py     # Import tests
├── .gitignore
├── .pre-commit-config.yaml
├── AI_USAGE_LOG.md         # AI tool usage log
├── CONTRIBUTING.md
├── Makefile
├── pyproject.toml
├── README.md
└── requirements.txt
```

## How to Run

### Running Jupyter Notebooks

```bash
jupyter notebook
```

Then navigate to the `notebooks/` directory and run the notebooks in order.

### Running Tests

```bash
pytest
```

Or using the Makefile:
```bash
make test
```

### Linting

```bash
ruff check .
```

Or using the Makefile:
```bash
make lint
```

### Running the Web Application

```bash
streamlit run app/app.py
```

Or using the Makefile:
```bash
make app
```

## Results

To be filled after model training and evaluation.

## AI Usage Disclosure

See AI_USAGE_LOG.md for every AI tool used in this project.

## References

- Dataset: [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) on Kaggle
