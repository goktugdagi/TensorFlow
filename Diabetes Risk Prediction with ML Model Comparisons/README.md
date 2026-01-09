# Diabetes Prediction – ML Model with FastAPI & Streamlit

## Overview
This project implements a leakage‑free machine learning pipeline for diabetes prediction, including exploratory analysis, preprocessing, model comparison, hyperparameter tuning, model serving with FastAPI, and an interactive demo using Streamlit.

## Project Structure
- **01‑load_and_explore.py** – Data loading and exploratory analysis
- **02‑preprocessing.py** – Train/test split and IQR‑based outlier handling (automated)
- **03‑train_and_test.py** – Baseline model comparison using K‑Fold cross‑validation
- **04‑hyperparameter.py** – GridSearchCV hyperparameter tuning across all models
- **05‑test.py** – Evaluation on the held‑out test set and single‑sample inference
- **06‑api.py** – FastAPI service exposing `/predict` and `//health` endpoints
- **07‑streamlit_app.py** – Streamlit UI for real‑time feature input and prediction
- **artifacts/** – Stores model (`best_model.joblib`), IQR bounds, and feature order JSON for auditing and consistent inference

## Key Features
- Leakage‑free preprocessing (split first, fit IQR bounds on train only)
- Automated numeric feature inference
- Model comparison with KFold and cross_val_score
- Hyperparameter tuning for LR, DT, KNN, SVM, AdaBoost, GBM, and RandomForest
- Model serving using FastAPI
- Interactive demo using Streamlit
- Reproducible pipeline with fixed seeds and strict artifact versioning

## Installation

### Create Virtual Environment (Windows)
```bash
python -m venv diabetes‑venv
diabetes‑venv\Scripts\activate
```

### Install Dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit‑learn imbalanced‑learn joblib fastapi uvicorn streamlit requests pypandoc
```

### Run ML Pipeline
```bash
python 01‑load_and_explore.py
python 02‑preprocessing.py
python 03‑train_and_test.py
python 04‑hyperparameter.py
python 05‑test.py
```

### Start FastAPI Server
```bash
python -m uvicorn 06‑api:app --reload
```

### Run Streamlit App (New Terminal)
```bash
streamlit run 07‑streamlit_app.py
```

## Usage
1. Run preprocessing and tuning to generate model artifacts.
2. Use the FastAPI `/predict` endpoint for inference.
3. Optionally use the Streamlit UI for interactive single‑sample predictions.

## Evaluation
Test set performance includes:
- Accuracy score
- Confusion matrix
- Precision, Recall, F1‑Score (classification report)

## Deployment Notes
- API accepts either:
  - `features` (dictionary keyed by column name), or
  - `values` (list matching `feature_cols.json` order)
- Feature order is enforced using `feature_cols.json` for safe inference.

## Future Enhancements
- Batch inference support
- Docker containerization for remote deployment
- Model versioning and API logging

## License
MIT License
